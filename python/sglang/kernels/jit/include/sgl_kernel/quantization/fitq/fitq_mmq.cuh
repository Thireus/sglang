// SPDX-License-Identifier: Apache-2.0
//
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 /
// CC-BY-4.0, Copyright 2026 Morrowmake (the 2-bit code and its integer product).
//
// The tensor-core projection (prompts) of cold experts in FITQ's 2-bit code (fitq.cuh). Eight warps
// own 128 output rows (one output rotation block) and up to kWide routes of one expert; a block of
// threads is one or two such halves, which share the activations. The packed words and the 8-bit activations of the
// next 256 columns travel to shared memory by asynchronous copies while the current ones are multiplied. A lane decodes
// the four values of a step straight into the register the product wants (a step is four neighbouring columns of a row,
// which is one register of the A operand of an m16n8k32 product), so no unpacked tile is stored. The sums stay exact
// int32 over the whole row; the rows are then centred, scaled, rotated back and written as bf16.
#pragma once

#include <sgl_kernel/quantization/fitq/fitq.cuh>

#include <cstdint>

namespace sglang {
namespace fitq {

constexpr int kMmqWarps = 8;  // of a half
constexpr int kMmqThreads = 32 * kMmqWarps;
constexpr int kMmqStageWords = 2048;  // the words of 128 rows x 256 columns

// The thread's place: its half, and its warp and number in it.
struct MmqPlace {
  int half, warp, lane, tid;
  __device__ __forceinline__ MmqPlace()
      : half(threadIdx.y / kMmqWarps), warp(threadIdx.y % kMmqWarps), lane(threadIdx.x), tid(warp * 32 + threadIdx.x) {}
};

struct MmqArgs {
  const char* __restrict__ weight;     // [experts, matrices, a matrix]
  const uint8_t* __restrict__ values;  // [tokens, k], + 128
  const float* __restrict__ scale;     // [tokens]
  const int32_t* __restrict__ sum;     // [tokens]
  const int32_t* __restrict__ sorted_ids;
  const int32_t* __restrict__ sorted_rows;  // null: a route's row is its id
  const int32_t* __restrict__ expert_ids;
  const int32_t* __restrict__ num_post_padded;
  uint16_t* __restrict__ out;  // bf16 [rows, matrices * n]
  int lo, end, n, k, matrices, top_k, numel;
};

// The shared memory of a block: the routes' output rows, activation rows, sums and scales, two staged
// steps of words a half and of activations. The rotation at the end reuses the staged steps.
template <int kWide, int kHalves>
constexpr __host__ __device__ int mmq_shared_bytes() {
  return 4 * kWide * 4 + 2 * (kHalves * kMmqStageWords * 4 + kWide * kStep);
}

static __device__ __forceinline__ void copy_async(void* __restrict__ shared, const void* __restrict__ from) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :
               : "r"((unsigned)__cvta_generic_to_shared(shared)), "l"(from)
               : "memory");
}

static __device__ __forceinline__ void copy_commit() {
  asm volatile("cp.async.commit_group;\n" : : : "memory");
}

static __device__ __forceinline__ void copy_wait() {
  asm volatile("cp.async.wait_group 0;\n" : : : "memory");
}

static __device__ __forceinline__ void load_matrix(uint32_t* r, const void* shared) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"((unsigned)__cvta_generic_to_shared(shared)));
}

// c[4] += A (16 rows x 32 columns, unsigned bytes) x B (32 x 8, unsigned bytes)
static __device__ __forceinline__ void multiply(int* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// The words of step g of the 8 tile rows at `words` (uint4 [8, steps, 64]): two copies a thread.
static __device__ __forceinline__ void stage_words(
    const uint4* __restrict__ words, uint32_t* __restrict__ stage, const int steps, const int g, const int tid) {
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    const int v = tid + kMmqThreads * m;
    copy_async(stage + 4 * v, words + (size_t)((v / kStepVecs) * steps + g) * kStepVecs + v % kStepVecs);
  }
}

// The activations of step g of the first kGroups * 8 routes, by all threads of the block.
template <int kGroups, int kHalves>
static __device__ __forceinline__ void stage_values(
    const uint8_t* __restrict__ values,
    const int* __restrict__ from,
    char* __restrict__ stage,
    const int k,
    const int g) {
  constexpr int kVecs = kGroups * 8 * (kStep / 16);
  constexpr int kThreads = kHalves * kMmqThreads;
#pragma unroll
  for (int m = 0; m < (kVecs + kThreads - 1) / kThreads; ++m) {
    const int v = threadIdx.y * 32 + threadIdx.x + kThreads * m;
    if (v < kVecs) {
      copy_async(stage + 16 * v, values + (size_t)from[v / 16] * k + g * kStep + 16 * (v % 16));
    }
  }
}

// The integer sums of the block: c[4 * group ..] as an m16n8k32 product leaves them for the warp's tile row.
template <int kWide, int kGroups, int kHalves>
static __device__ __forceinline__ void mmq_sums(
    const MmqArgs& p,
    const MmqPlace& at,
    const uint4* __restrict__ words,
    const int* __restrict__ from,
    uint32_t* __restrict__ stage_x,
    char* __restrict__ stage_y,
    const int steps,
    int* c) {
  constexpr int kValueBytes = kWide * kStep;
  const int lane = at.lane;
  const int row = lane / 4;  // the thread holds the tile's rows row and row + 8
  const StepCode code = step_code(lane & 3);
  // word r of a tile inside the staged words of its tile row (the row's first tile)
  const auto word_at = [&](const int r) { return at.warp * kStep + (r / 4) * 64 + r % 4; };
  const int now0 = word_at(row), before0 = word_at((row + 15) & 15);
  const int now1 = word_at(row + 8), before1 = word_at(row + 7);

  stage_words(words, stage_x, steps, 0, at.tid);
  stage_values<kGroups, kHalves>(p.values, from, stage_y, p.k, 0);
  copy_commit();
  copy_wait();
  __syncthreads();
  for (int g = 0; g < steps; ++g) {
    const uint32_t* x = stage_x + (g & 1) * kMmqStageWords;
    const char* y = stage_y + (g & 1) * kValueBytes;
    const bool more = g + 1 < steps;
    if (more) {
      const int other = (g + 1) & 1;
      stage_words(words, stage_x + other * kMmqStageWords, steps, g + 1, at.tid);
      stage_values<kGroups, kHalves>(p.values, from, stage_y + other * kValueBytes, p.k, g + 1);
      copy_commit();
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {  // 64 columns: four tiles, two products a route group
      uint32_t a[2][4];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int z = 0; z < 2; ++z) {
          const int tile = 4 * (4 * q + 2 * h + z);
          a[h][2 * z] = values(code, x[now0 + tile], x[before0 + tile]);
          a[h][2 * z + 1] = values(code, x[now1 + tile], x[before1 + tile]);
        }
      }
#pragma unroll
      for (int i = 0; i < kGroups; ++i) {
        uint32_t b[4];
        load_matrix(b, y + i * 8 * kStep + (lane & 7) * kStep + q * 64 + (lane / 8) * 16);
        multiply(c + 4 * i, a[0], b);
        multiply(c + 4 * i, a[1], b + 2);
      }
    }
    if (more) {
      copy_wait();
    }
    __syncthreads();  // this step's stage has been read, the next step's has landed
  }
}

// The sums as rows: centred and scaled, the 128 rows of each route rotated back, bf16. x: the matrix,
// row0: the block's first row of it, out_row0: of the output. scratch: kGroups * 8 * 128 floats.
template <int kGroups>
static __device__ __forceinline__ void mmq_finish(
    const MmqArgs& p,
    const MmqPlace& at,
    const char* __restrict__ x,
    const int row0,
    const int out_row0,
    const int* __restrict__ to,
    const int* __restrict__ sum_a,
    const float* __restrict__ act_scale,
    float* __restrict__ scratch,
    const int* c) {
  const Layout parts(p.n, p.k);
  const int lane = at.lane;
  const int row = 16 * at.warp + lane / 4;  // of the 128: this one and the one 8 further
  const int pair = 2 * (lane & 3);          // the group's routes: this one and the next
  const float unit = ((const float*)(x + parts.header))[1];
  const __half* scales = (const __half*)(x + parts.scales) + row0 + row;
  const int32_t* sums = (const int32_t*)(x + parts.sums) + row0 + row;
  const float row_scale[2] = {__fmul_rn(__half2float(scales[0]), unit), __fmul_rn(__half2float(scales[8]), unit)};
  const int offset[2] = {128 * sums[0], 128 * sums[8]};
#pragma unroll
  for (int g = 0; g < kGroups; ++g) {
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {  // bit 0: the route, bit 1: the row
      const int j = 8 * g + pair + (i & 1);
      v[i] = finish_sum(c[4 * g + i] - offset[i >> 1], sum_a[j], act_scale[j], row_scale[i >> 1]);
    }
    // the bits of the row's index in ascending order: 0 to 2 are the lane's, 3 is the pair of rows
#pragma unroll
    for (int h = 4; h < 32; h <<= 1) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float o = __shfl_xor_sync(0xffffffffu, v[i], h);
        v[i] = (lane & h) ? o - v[i] : v[i] + o;
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int j = 8 * g + pair + i;
      scratch[j * kRowBlock + row] = v[i] + v[i + 2];
      scratch[j * kRowBlock + row + 8] = v[i] - v[i + 2];
    }
  }
  const uint4 signs = ((const uint4*)(x + parts.out_signs))[row0 / kRowBlock];
  const uint32_t word[4] = {signs.x, signs.y, signs.z, signs.w};
  __syncthreads();
  // bits 4 to 6: a thread takes the 8 values 16 apart of two neighbouring rows of a route
#pragma unroll
  for (int m = 0; m < (kGroups * 64 + kMmqThreads - 1) / kMmqThreads; ++m) {
    const int u = at.tid + kMmqThreads * m;
    if (u >= kGroups * 64) {
      continue;
    }
    const int j = u / 8;
    const int first = 2 * (u & 7);
    if (to[j] < 0) {
      continue;
    }
    float v0[8], v1[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float2 z = *(const float2*)(scratch + j * kRowBlock + 16 * i + first);
      v0[i] = z.x;
      v1[i] = z.y;
    }
    rotate_own<8>(v0);
    rotate_own<8>(v1);
    uint32_t* out = (uint32_t*)(p.out + (size_t)to[j] * (p.matrices * p.n) + out_row0 + first);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int bit = (i & 1) * 16 + first;
      const uint32_t a = bf16_bits(flip_sign(__fmul_rn(v0[i], kOutNorm), word[i / 2], bit));
      const uint32_t b = bf16_bits(flip_sign(__fmul_rn(v1[i], kOutNorm), word[i / 2], bit + 1));
      out[8 * i] = a | (b << 16);
    }
  }
}

// The work of a block of threads for the routes from col0 on of `expert`: rows 128 * kHalves * it on.
template <int kWide, int kHalves>
static __device__ __forceinline__ void
mmq_block(const MmqArgs& p, char* __restrict__ shared, const int expert, const int col0, const int it) {
  static_assert(kWide == 16 || kWide == 32 || kWide == 64, "16, 32 or 64 routes a block");
  static_assert(
      kHalves * kWide * kRowBlock * 4 <= 2 * (kHalves * kMmqStageWords * 4 + kWide * kStep),
      "the rotation's scratch fits the staged steps");
  int* to = (int*)shared;
  int* from = to + kWide;
  int* sum_a = from + kWide;
  float* act_scale = (float*)(sum_a + kWide);
  uint32_t* stage_x = (uint32_t*)(act_scale + kWide);
  char* stage_y = (char*)(stage_x + 2 * kHalves * kMmqStageWords);

  const MmqPlace at;
  const int j0 = threadIdx.y * 32 + threadIdx.x;
  if (j0 < kWide) {
    const int id = p.sorted_ids[col0 + j0];
    const bool ok = id >= 0 && id < p.numel;
    const int row = ok ? id / p.top_k : 0;
    from[j0] = row;
    to[j0] = ok ? (p.sorted_rows != nullptr ? p.sorted_rows[col0 + j0] : id) : -1;
    sum_a[j0] = p.sum[row];
    act_scale[j0] = p.scale[row];
  }
  __syncthreads();
  // groups of 8 routes in use: up to the last column that holds a route
  int groups = 0;
#pragma unroll
  for (int g = 0; g < kWide / 8; ++g) {
    bool any = false;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      any = any || to[8 * g + j] >= 0;
    }
    if (any) {
      groups = g + 1;
    }
  }

  const int out_row0 = (kHalves * it + at.half) * kRowBlock;
  const int matrix = out_row0 / p.n;
  const int row0 = out_row0 - matrix * p.n;
  const int steps = p.k / kStep;
  const char* x = p.weight + ((int64_t)(expert - p.lo) * p.matrices + matrix) * Layout(p.n, p.k).bytes;
  const uint4* words = (const uint4*)x + (size_t)(row0 / 16) * steps * kStepVecs;
  uint32_t* my_stage = stage_x + at.half * 2 * kMmqStageWords;
  float* scratch = (float*)stage_x + at.half * kWide * kRowBlock;
// One straight-line body per group count; the count is the same for every thread of the block.
#define SGLANG_FITQ_MMQ_CASE(G)                                                     \
  case G:                                                                           \
    if constexpr (G <= kWide / 8) {                                                 \
      int c[4 * G];                                                                 \
      for (int i = 0; i < 4 * G; ++i) {                                             \
        c[i] = 0;                                                                   \
      }                                                                             \
      mmq_sums<kWide, G, kHalves>(p, at, words, from, my_stage, stage_y, steps, c); \
      mmq_finish<G>(p, at, x, row0, out_row0, to, sum_a, act_scale, scratch, c);    \
    }                                                                               \
    break;
  switch (groups) {
    SGLANG_FITQ_MMQ_CASE(1)
    SGLANG_FITQ_MMQ_CASE(2)
    SGLANG_FITQ_MMQ_CASE(3)
    SGLANG_FITQ_MMQ_CASE(4)
    SGLANG_FITQ_MMQ_CASE(5)
    SGLANG_FITQ_MMQ_CASE(6)
    SGLANG_FITQ_MMQ_CASE(7)
    SGLANG_FITQ_MMQ_CASE(8)
    default:
      break;  // no route in the block
  }
#undef SGLANG_FITQ_MMQ_CASE
}

// grid (blocks of routes, matrices * n / 128), block (32, 8).
template <int kWide>
__global__ void __launch_bounds__(kMmqThreads, 2) fitq_mmq_kernel(const MmqArgs p) {
  extern __shared__ __align__(16) char shared[];
  const int col0 = blockIdx.x * kWide;
  if (col0 >= p.num_post_padded[0]) {
    return;
  }
  const int expert = p.expert_ids[blockIdx.x];
  if (expert >= p.lo && expert < p.end) {
    mmq_block<kWide, 1>(p, shared, expert, col0, blockIdx.y);
  }
}

}  // namespace fitq
}  // namespace sglang
