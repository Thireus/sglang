// SPDX-License-Identifier: MIT
//
// The single-route GGUF MoE vector kernel of the four types on IQ1_S's codebook: IQ1_S (19), IQ1_M
// (29) and the row-group types IQ1_S_R4 (219) and IQ1_M_R4 (229) as the rows the loader makes of
// them. A warp takes kRows consecutive rows of an expert, where moe_vec_q and moe_vec_iqk take one.
//
// These types are bound by their unpacking, not by the memory: 32 values are 5 to 7 packed bytes and
// four look-ups in a table of 2048 entries. So the kernel
//   - reads the 32 activation values of a block and forms the sums of its groups of 8 once for the
//     kRows rows (ik_llama.cpp's kernels of the two row-group types do that for the four interleaved
//     rows of a group; the rows here need not be interleaved);
//   - keeps the codebook in shared memory, copied once a CTA;
//   - reads the 7 bytes of an IQ1_M_R4 block as the two or three aligned words that hold them, and
//     the fields of the other types as the widest words their alignment allows;
//   - lets a CTA walk several jobs (a job: one route and the rows of one CTA; moe_vec_grid.cuh).
//
// A row's sum is the one of the type's dot product in vecdotq.cuh / moe_vec_iqk.cuh: the same
// thread takes the same values, its integer sum is the same number, it enters the same float
// expression and the sums are added in the same order. The output bits are gguf_moe_a8_vec's.
// JIT-only.
#pragma once

#include "moe_vec_types.cuh"
#include <cstdint>

namespace sglang {
namespace gguf {

constexpr int kIq1GridEntries = 2048;

// The 32 activation values of a Q8_1 block, the sum of each group of 8 and the block's (d, sum).
struct Iq1Activations {
  int u[8];
  int sum[4];
  half2 ds;
};

static __device__ __forceinline__ void iq1_load_activations(const block_q8_1* __restrict__ y, Iq1Activations* a) {
  const int32_t* q8 = (const int32_t*)y->qs;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    a->u[k] = q8[k];
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    a->sum[k] = __dp4a(a->u[2 * k], 0x01010101, __dp4a(a->u[2 * k + 1], 0x01010101, 0));
  }
  a->ds = y->ds;
}

// The sum over group k of (g + 1) y, g in -1, 0, 1 the 8 values of codebook entry `index` (a nibble
// g + 1 each: the low nibbles of the entry's bytes are the values 0...3, the high ones 4...7).
static __device__ __forceinline__ int
iq1_group_dot(const uint32_t* __restrict__ grid, const uint32_t index, const Iq1Activations& a, const int k) {
  const uint32_t g = grid[index];
  return __dp4a((int)(g & 0x0f0f0f0f), a.u[2 * k], __dp4a((int)((g >> 4) & 0x0f0f0f0f), a.u[2 * k + 1], 0));
}

// `header`: what a row's blocks share (the row scale of the row-group types). `add`: the 32 values of
// block kbx that thread ib32 (0...7) of its eight takes, against the activations of the same 32.
template <int kQuantType>
struct Iq1Row;

// IQ1_S_R4. Its dot product takes the values in eighths, 8 g + 1 or 8 g - 1: 8 (g + 1) - 7 or - 9.
template <>
struct Iq1Row<219> {
  static __device__ __forceinline__ float header(const char* __restrict__ row) {
    return __half2float(*(const half*)row);
  }
  static __device__ __forceinline__ void
  add(const char* __restrict__ row,
      const float d,
      const int kbx,
      const int ib32,
      const Iq1Activations& a,
      const uint32_t* __restrict__ grid,
      float* result) {
    const uint16_t* b = (const uint16_t*)(row + IQ1_S_R4_ROW_META + kbx * sizeof(block_iq1_s_r4_x8)) + 3 * ib32;
    const uint32_t qs = b[0] | (uint32_t(b[1]) << 16);
    const uint32_t qh = b[2];
    int dot = 0;
    int sumy = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      dot += iq1_group_dot(grid, ((qs >> 8 * k) & 0xff) | (((qh >> 3 * k) & 7) << 8), a, k);
      sumy += a.sum[k];
    }
    const int sumi = 8 * dot - ((qh & 0x8000) ? 9 : 7) * sumy;
    *result += iqk_iq1_s_r4_scale(d, qh) * __low2float(a.ds) * sumi;
  }
};

// The two runs of 16 values of an IQ1_M or IQ1_M_R4 block, in eighths: qs the four low index bytes, qh
// the two bytes of the high index bits and shift signs.
static __device__ __forceinline__ void iq1_m_runs(
    const uint32_t qs, const uint32_t qh, const Iq1Activations& a, const uint32_t* __restrict__ grid, int* sumi) {
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const uint32_t h = qh >> 8 * r;
    const uint32_t q = qs >> 16 * r;
    const int dot = iq1_group_dot(grid, (q & 0xff) | ((h & 0x07) << 8), a, 2 * r) +
                    iq1_group_dot(grid, ((q >> 8) & 0xff) | ((h & 0x70) << 4), a, 2 * r + 1);
    sumi[r] = 8 * dot - ((h & 0x08) ? 9 : 7) * a.sum[2 * r] - ((h & 0x80) ? 9 : 7) * a.sum[2 * r + 1];
  }
}

template <>
struct Iq1Row<229> {
  static __device__ __forceinline__ float header(const char* __restrict__ row) {
    return __half2float(*(const half*)row);
  }
  static __device__ __forceinline__ void
  add(const char* __restrict__ row,
      const float d,
      const int kbx,
      const int ib32,
      const Iq1Activations& a,
      const uint32_t* __restrict__ grid,
      float* result) {
    // the aligned words that hold the block's 7 bytes: the third is the second again when two do
    const uintptr_t at =
        (uintptr_t)row + IQ1_M_R4_ROW_META + kbx * sizeof(block_iq1_m_r4_x8) + ib32 * sizeof(block_iq1_m_r4_row);
    const uint32_t* w = (const uint32_t*)(at & ~uintptr_t(3));
    const uint32_t w0 = w[0];
    const uint32_t w1 = w[1];
    const uint32_t w2 = *(const uint32_t*)((at + sizeof(block_iq1_m_r4_row) - 1) & ~uintptr_t(3));
    const uint32_t shift = 8 * (uint32_t)(at & 3);
    const uint32_t hi = __funnelshift_r(w1, w2, shift);  // qh[0], qh[1], scales
    int sumi[2];
    iq1_m_runs(__funnelshift_r(w0, w1, shift), hi, a, grid, sumi);
    const int ls = (int)((hi >> 16) & 0xf) * sumi[0] + (int)((hi >> 20) & 0xf) * sumi[1];
    *result += 0.125f * d * __low2float(a.ds) * ls;
  }
};

template <>
struct Iq1Row<19> {
  static __device__ __forceinline__ float header(const char* __restrict__) {
    return 0.0f;
  }
  static __device__ __forceinline__ void
  add(const char* __restrict__ row,
      const float,
      const int kbx,
      const int ib32,
      const Iq1Activations& a,
      const uint32_t* __restrict__ grid,
      float* result) {
    const block_iq1_s* b = (const block_iq1_s*)row + kbx;
    const uint32_t qs = get_int_b2(b->qs, ib32);
    const int qh = b->qh[ib32];
    int sumi = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      sumi += iq1_group_dot(grid, ((qs >> 8 * k) & 0xff) | (((qh >> 3 * k) & 7) << 8), a, k);
    }
    const float d1q = __half2float(b->d) * (((qh >> 11) & 0x0E) + 1);
    const float delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f * IQ1S_DELTA / 0x8000);
    const float2 ds = __half22float2(a.ds);
    *result += d1q * (ds.x * sumi + ds.y * delta);
  }
};

template <>
struct Iq1Row<29> {
  static __device__ __forceinline__ float header(const char* __restrict__) {
    return 0.0f;
  }
  static __device__ __forceinline__ void
  add(const char* __restrict__ row,
      const float,
      const int kbx,
      const int ib32,
      const Iq1Activations& a,
      const uint32_t* __restrict__ grid,
      float* result) {
    const block_iq1_m* b = (const block_iq1_m*)row + kbx;
    const uint32_t* sw = (const uint32_t*)b->scales;  // the four 16-bit scale words
    const uint32_t s0 = sw[0];
    const uint32_t s1 = sw[1];
    int sumi[2];
    iq1_m_runs(get_int_b4(b->qs, ib32), ((const uint16_t*)b->qh)[ib32], a, grid, sumi);
    iq1m_scale_t scale;
    scale.u16 = ((s0 >> 12) & 0x000F) | ((s0 >> 24) & 0x00F0) | ((s1 >> 4) & 0x0F00) | ((s1 >> 16) & 0xF000);
    const float d = __half2float(scale.f16) * __low2float(a.ds);
    const uint32_t sc = ((ib32 & 4) ? s1 : s0) >> (16 * ((ib32 / 2) & 1) + 6 * (ib32 & 1));
    const int ls = (int)(2 * (sc & 7) + 1) * sumi[0] + (int)(2 * ((sc >> 3) & 7) + 1) * sumi[1];
    *result += d * (0.125f * ls);  // an integer below 2^24 in eighths: exact, as vecdotq.cuh's float sums
  }
};

// The codebook into `grid`, by the threads of the CTA; the caller waits for them.
static __device__ __forceinline__ void iq1_copy_grid(uint32_t* grid) {
  const int threads = blockDim.x * blockDim.y;
  for (int i = threadIdx.y * blockDim.x + threadIdx.x; i < kIq1GridEntries; i += threads) {
    grid[i] = static_cast<uint32_t>(iq1s_grid_gpu[i]);
  }
}

// kN rows of an IQ1 type (rows[r], k values each) with one row of activations, by the threads of a
// warp: sums[r] is what the single-route kernel has for the row in front of its rounding.
template <int kQuantType, int kN>
static __device__ __forceinline__ void iq1_rows_dot(
    const char* const (&rows)[kN],
    const block_q8_1* __restrict__ y,
    const int k,
    const uint32_t* __restrict__ grid,
    float (&sums)[kN]) {
  using Row = Iq1Row<kQuantType>;
  const int blocks_per_row = k / QK_K;
  const int ib32 = threadIdx.x % 8;
  float header[kN];
#pragma unroll
  for (int r = 0; r < kN; ++r) {
    sums[r] = 0.0f;
    header[r] = Row::header(rows[r]);
  }
  for (int i = threadIdx.x / 8; i < blocks_per_row; i += WARP_SIZE / 8) {
    Iq1Activations a;
    iq1_load_activations(y + 8 * i + ib32, &a);
#pragma unroll
    for (int r = 0; r < kN; ++r) {
      Row::add(rows[r], header[r], i, ib32, a, grid, &sums[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < kN; ++r) {
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
      sums[r] += SGLANG_SHFL_XOR_SYNC(uint32_t(-1), sums[r], mask);
    }
  }
}

// grid (at most groups x routes CTAs), block (32, warps). A job is one route and one group of
// kRows x warps rows of its expert; a CTA takes the jobs blockIdx.x, blockIdx.x + gridDim.x, ...
// nrows % kRows == 0 (the host entry checks it). The other arguments are moe_vec_iqk's.
template <typename scalar_t, int kQuantType, int kRows>
static __global__ void moe_vec_iq1(
    const void* __restrict__ vx,
    const void* __restrict__ vy,
    scalar_t* __restrict__ dst,
    const int* __restrict__ topk_ids,
    const int topk,
    const int ncols,
    const int nrows,
    const int token_stride,
    const int expert_lo,
    const int expert_hi,
    const int groups,
    const int jobs) {
  using Format = MoeVecFormat<kQuantType>;
  __shared__ uint32_t grid[kIq1GridEntries];
  iq1_copy_grid(grid);
  __syncthreads();

  const int64_t row_size = Format::kRowMeta + (int64_t)(ncols / QK_K) * Format::kBlockBytes;

  for (int job = blockIdx.x; job < jobs; job += gridDim.x) {
    const int route = job / groups;
    const int row = ((job - route * groups) * blockDim.y + threadIdx.y) * kRows;
    if (row >= nrows) {
      continue;
    }
    const int expert = topk_ids[route];
    scalar_t* out = dst + (int64_t)route * nrows + row;
    if (expert < 0) {
      if (threadIdx.x == 0) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          out[r] = scalar_t(0.0f);
        }
      }
      continue;
    }
    // a route of another group of experts (outside [expert_lo, expert_hi)) is left as it is
    if (expert < expert_lo || expert >= expert_hi) {
      continue;
    }

    const char* x = (const char*)vx + ((int64_t)(expert - expert_lo) * nrows + row) * row_size;
    const block_q8_1* y = (const block_q8_1*)((const int*)vy + (int64_t)(route / topk) * token_stride);
    const char* rows[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      rows[r] = x + r * row_size;
    }
    float sum[kRows];
    iq1_rows_dot<kQuantType>(rows, y, ncols, grid, sum);
    if (threadIdx.x == 0) {
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        out[r] = sum[r];
      }
    }
  }
}

}  // namespace gguf
}  // namespace sglang
