// SPDX-License-Identifier: Apache-2.0
//
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 /
// CC-BY-4.0, Copyright 2026 Morrowmake (the codes of fitq_codes.cuh and their integer product).
//
// The vector projections (decode batches) of cold experts in FITQ 2.0's codes (fitq_codes.cuh), 0.5 to
// 6 bits a value, and in FITQ 1.0's 2-bit code (fitq.cuh): any list of codes, a tensor a code, and the
// layer's experts of ggml types beside them, in ONE launch. The walk is fitq_vec.cuh's, which serves a
// layer whose only FITQ code is the 2-bit one: the first blocks of a grid line are the ggml types', the others these
// codes'; a block of the latter owns 32 rows a pair of tile rows, `split` warps a pair, each taking every split-th step
// of 256 columns. All codes share the grid, the activations and the output, so another code in the list is another
// branch of a block and nothing else. The rows leave rotated, as floats (fitq_vec.cuh says why).
#pragma once

#include <sgl_kernel/quantization/fitq/fitq_codes.cuh>
#include <sgl_kernel/quantization/fitq/fitq_vec.cuh>

#include <cstdint>

namespace sglang {
namespace fitq {

// Type numbers as one template argument: a kernel takes two lists.
template <int... kTypes>
struct TypeList {
  static constexpr int kCount = sizeof...(kTypes);
};

// What the kernels ask of a code: here one of FITQ 2.0's.
template <int kType>
struct VecCode {
  static constexpr int kWords = Code<kType>::kWords;

  static __host__ __device__ __forceinline__ CodeLayout layout(const int n, const int k) {
    return CodeLayout(kWords, n, k);
  }
  // The values 4 * quad .. + 3 of row `row` of the tile whose words are w (both known to the compiler).
  static __device__ __forceinline__ uint32_t values(const uint32_t* w, const int row, const int quad) {
    const CodePlace at = code_place<kType>(row, quad);
    return code_values<kType>(at, w[at.now], w[at.before], w[at.plain], w[at.plain_b]);
  }
  static __device__ __forceinline__ float row_scale(const char* scales, const int row) {
    return ((const float*)scales)[row];
  }
  static __device__ __forceinline__ float
  finish(const int acc, const int sum_a, const float act_scale, const float row_scale) {
    return code_finish<kType>(acc, sum_a, act_scale, row_scale);
  }
};

constexpr int kFirstTwoBits = 1020;  // FITQ 1.0's 2-bit code

template <>
struct VecCode<kFirstTwoBits> {
  static constexpr int kWords = 16;

  static __host__ __device__ __forceinline__ Layout layout(const int n, const int k) {
    return Layout(n, k);
  }
  static __device__ __forceinline__ uint32_t values(const uint32_t* w, const int row, const int quad) {
    return fitq::values(step_code(quad), w[row], w[(row + 15) & 15]);
  }
  static __device__ __forceinline__ float row_scale(const char* scales, const int row) {
    return __half2float(((const __half*)scales)[row]);
  }
  static __device__ __forceinline__ float
  finish(const int acc, const int sum_a, const float act_scale, const float row_scale) {
    return finish_sum(acc, sum_a, act_scale, row_scale);
  }
};

// What the codes of a launch share: the rotated 8-bit activations, the output, the matrices' shape.
struct CodesVecCall {
  const uint8_t* __restrict__ values;  // [tokens, k], + 128
  const float* __restrict__ scale;     // [tokens]
  const int32_t* __restrict__ sum;     // [tokens]
  float* __restrict__ rotated;         // [routes, rows]
  int rows;                            // of an expert: matrices * n
  int n, k;                            // a matrix's rows and columns
  int split;                           // warps a pair of tile rows
  int top_k;
};

// Tensor g holds the experts [lo[g], end[g]) in code g of the launch's list.
template <int kCount>
struct CodesVecTensors {
  const char* weight[kCount];  // [experts, matrices, a matrix]
  int lo[kCount], end[kCount];

  __device__ __forceinline__ bool has(const int expert) const {
    bool in = false;
#pragma unroll
    for (int g = 0; g < kCount; ++g) {
      in |= expert >= lo[g] && expert < end[g];
    }
    return in;
  }
};

// What a thread reads of a step: the words of its tile, and the tile's 16 activations of kN routes.
template <int kWords, int kN>
struct CodeStep {
  uint32_t w[kWords];
  uint32_t a[kN][4];

  __device__ __forceinline__ void load(const uint32_t* step, const uint4* const* y, const int at, const int tile) {
#pragma unroll
    for (int i = 0; i + 4 <= kWords; i += 4) {
      const uint4 v = *(const uint4*)(step + code_word_at(kWords, tile, i));
      w[i] = v.x;
      w[i + 1] = v.y;
      w[i + 2] = v.z;
      w[i + 3] = v.w;
    }
    if constexpr (kWords % 4 != 0) {  // the last group has two words a tile
      static_assert(kWords % 4 == 2);
      const uint2 v = *(const uint2*)(step + code_word_at(kWords, tile, kWords - 2));
      w[kWords - 2] = v.x;
      w[kWords - 1] = v.y;
    }
#pragma unroll
    for (int r = 0; r < kN; ++r) {
      const uint4 v = y[r][at];
      a[r][0] = v.x;
      a[r][1] = v.y;
      a[r][2] = v.z;
      a[r][3] = v.w;
    }
  }
};

// The sums over the thread's steps (part, part + split, ...) of the tile rows at `words`, for kN routes
// whose activations are at y: sums[r] = the row of the pair that the thread's lane stands for.
template <int kType, int kN>
static __device__ __forceinline__ void codes_vec_sums(
    const uint32_t* __restrict__ words,
    const uint4* const* y,
    const int steps,
    const int part,
    const int split,
    int* sums) {
  constexpr int kWords = VecCode<kType>::kWords;
  constexpr int kStepWords = 16 * kWords;
  const int tile = threadIdx.x & 15;
  const uint32_t* mine = words + (size_t)(threadIdx.x >> 4) * steps * kStepWords;
  uint32_t s[kN][16];
#pragma unroll
  for (int r = 0; r < kN; ++r) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      s[r][i] = 0;
    }
  }
  for (int g = part; g < steps; g += split) {
    CodeStep<kWords, kN> now;
    now.load(mine + g * kStepWords, y, 16 * g + tile, tile);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint32_t q = VecCode<kType>::values(now.w, i, c);
#pragma unroll
        for (int r = 0; r < kN; ++r) {
          s[r][i] = __dp4a(q, now.a[r][c], s[r][i]);
        }
      }
    }
  }
  // 16 sums a lane over 16 lanes: halved and exchanged, a lane ends with the whole sum of row `tile`
#pragma unroll
  for (int r = 0; r < kN; ++r) {
#pragma unroll
    for (int h = 8; h > 0; h >>= 1) {
      const bool upper = tile & h;
#pragma unroll
      for (int i = 0; i < h; ++i) {
        const uint32_t send = upper ? s[r][i] : s[r][i + h];
        const uint32_t keep = upper ? s[r][i + h] : s[r][i];
        s[r][i] = keep + __shfl_xor_sync(0xffffffffu, send, h);
      }
    }
    sums[r] = (int)s[r][0];
  }
}

// The routes sids[0 .. kN) of the expert at `expert_weight` through the block's rows, from out_row on.
// partial: kN * warps * 32 words of shared memory. Every thread of the block calls it.
template <int kType, int kN>
static __device__ __forceinline__ void codes_vec_routes(
    const CodesVecCall& f,
    const char* __restrict__ expert_weight,
    const int out_row,
    const int32_t* __restrict__ sids,
    int* __restrict__ partial) {
  using Vec = VecCode<kType>;
  const auto at = Vec::layout(f.n, f.k);
  const int matrix = out_row / f.n;
  const char* x = expert_weight + matrix * at.bytes;
  const int steps = f.k / kStep;
  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int part = warp % f.split;
  const int row = out_row - matrix * f.n + 32 * (warp / f.split) + lane;  // the thread's row of the matrix

  int64_t route[kN];
  const uint4* y[kN];
  int sum_a[kN];
  float act_scale[kN];
#pragma unroll
  for (int r = 0; r < kN; ++r) {
    route[r] = sids[r];
    const int64_t token = sids[r] / f.top_k;
    y[r] = (const uint4*)(f.values + token * f.k);
    sum_a[r] = f.sum[token];
    act_scale[r] = f.scale[token];
  }
  const float row_scale = __fmul_rn(Vec::row_scale(x + at.scales, row), ((const float*)(x + at.header))[1]);
  const uint32_t offset = 128u * (uint32_t)((const int32_t*)(x + at.sums))[row];

  int sums[kN];
  codes_vec_sums<kType, kN>(
      (const uint32_t*)x + (size_t)(row / 32) * 2 * steps * 16 * Vec::kWords, y, steps, part, f.split, sums);
#pragma unroll
  for (int r = 0; r < kN; ++r) {
    partial[(r * blockDim.y + warp) * 32 + lane] = sums[r];
  }
  __syncthreads();
  if (part == 0) {
#pragma unroll
    for (int r = 0; r < kN; ++r) {
      uint32_t total = 0;
      for (int p = 0; p < f.split; ++p) {
        total += (uint32_t)partial[(r * blockDim.y + warp + p) * 32 + lane];
      }
      f.rotated[route[r] * f.rows + matrix * f.n + row] =
          Vec::finish((int)(total - offset), sum_a[r], act_scale[r], row_scale);
    }
  }
  __syncthreads();
}

// The kRoutes routes at sids of `expert`, whose tensor is looked up from kIndex on: one a block of
// threads (kRoutes = 1: the caller knows it is one), or two at a time (fitq_vec.cuh says why).
template <int kRoutes, int kCount, int kIndex, int kType, int... kRest>
static __device__ __forceinline__ void codes_vec_block(
    const CodesVecCall& f,
    const CodesVecTensors<kCount>& tensors,
    const int expert,
    const int out_row,
    const int32_t* __restrict__ sids,
    const int numel,
    int* __restrict__ partial) {
  if (expert >= tensors.lo[kIndex] && expert < tensors.end[kIndex]) {
    const int64_t expert_bytes = f.rows / f.n * VecCode<kType>::layout(f.n, f.k).bytes;
    const char* weight = tensors.weight[kIndex] + (expert - tensors.lo[kIndex]) * expert_bytes;
    if constexpr (kRoutes == 1) {
      codes_vec_routes<kType, 1>(f, weight, out_row, sids, partial);
    } else {
#pragma unroll 1
      for (int r = 0; r < kRoutes; r += 2) {
        const bool first = sids[r] >= 0 && sids[r] < numel;
        const bool second = sids[r + 1] >= 0 && sids[r + 1] < numel;
        if (first && second) {
          codes_vec_routes<kType, 2>(f, weight, out_row, sids + r, partial);
        } else if (first || second) {
          codes_vec_routes<kType, 1>(f, weight, out_row, first ? sids + r : sids + r + 1, partial);
        }
      }
    }
    return;
  }
  if constexpr (sizeof...(kRest) > 0) {
    codes_vec_block<kRoutes, kCount, kIndex + 1, kRest...>(f, tensors, expert, out_row, sids, numel, partial);
  }
}

template <int kRoutes, int... kCodeTypes>
static __device__ __forceinline__ void codes_vec_rows(
    TypeList<kCodeTypes...>,
    const CodesVecCall& f,
    const CodesVecTensors<sizeof...(kCodeTypes)>& tensors,
    const int expert,
    const int out_row,
    const int32_t* __restrict__ sids,
    const int numel,
    int* __restrict__ partial) {
  codes_vec_block<kRoutes, sizeof...(kCodeTypes), 0, kCodeTypes...>(f, tensors, expert, out_row, sids, numel, partial);
}

// The rows of the ggml types beside the codes: moe_vec_nt_fused.cuh's work for its row of `expert`,
// which is in one of its tensors.
template <int kRoutes, int... kTypes>
static __device__ __forceinline__ void codes_vec_other_rows(
    TypeList<kTypes...>,
    const CodesVecCall& f,
    const OtherWeights<sizeof...(kTypes)>& others,
    const int expert,
    const int32_t* __restrict__ sids,
    const int numel,
    const int row) {
  constexpr int kCount = sizeof...(kTypes);
  if constexpr (kRoutes == 1) {
    gguf::moe_vec_nt_route<bf16_t, kCount, 0, kTypes...>(
        others.tensors, expert, others.quantized, (bf16_t*)others.out, sids, f.k, f.rows, others.stride, f.top_k, row);
  } else {
    gguf::moe_vec_nt_multi_block<bf16_t, kRoutes, kCount, 0, kTypes...>(
        others.tensors,
        expert,
        others.quantized,
        (bf16_t*)others.out,
        sids,
        f.k,
        f.rows,
        others.stride,
        f.top_k,
        numel,
        row);
  }
}

// The words a tile of the widest code of a list has.
template <int... kTypes>
constexpr int widest_words(TypeList<kTypes...>) {
  int most = 0;
  ((most = VecCode<kTypes>::kWords > most ? VecCode<kTypes>::kWords : most), ...);
  return most;
}

// The registers a thread of the two kernels may have. One route a block: few blocks run at a time, and at
// 56, fitq_vec.cuh's cap, the codes' loads come in smaller lots: 80 takes a fifth off fq1p5's projections
// of one row. A list with a code of 3.5 bits or more, whose step is seven loads and more, wants 112 (3 to
// 11 % off a cold call of one row), the narrow ones gain nothing by it and fq3 loses 3 %. Several routes:
// 128 is the fastest of 80, 96 and 128 for the codes alone. The ggml types' blocks beside them are many
// and want 80 in both.
template <typename Codes, typename Others>
constexpr int codes_vec_registers(const bool several) {
  return Others::kCount > 0 ? 80 : several ? 128 : widest_words(Codes{}) >= 28 ? 112 : 80;
}

// Several routes of one expert a block (fitq_vec_multi_kernel's walk). grid (blocks of the ggml types +
// of the codes, lanes), block (32, warps): a block of the ggml types owns `warps` rows, one of a code
// 32 * warps / split.
template <int kRoutes, typename Codes, typename Others>
__global__ void __maxnreg__((codes_vec_registers<Codes, Others>(true))) fitq_codes_vec_multi_kernel(
    const CodesVecCall f,
    const CodesVecTensors<Codes::kCount> tensors,
    const OtherWeights<Others::kCount> others,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_post_padded,
    const int numel,
    const int max_blocks) {
  static_assert(kRoutes == 2 || kRoutes == 4 || kRoutes == 8, "2, 4 or 8 routes a block");
  constexpr bool kOthers = Others::kCount > 0;
  const int num_blocks = min(num_post_padded[0] / kRoutes, max_blocks);
  const int other_blocks = kOthers ? (f.rows + blockDim.y - 1) / blockDim.y : 0;
  if constexpr (kOthers) {
    if (blockIdx.x < other_blocks) {
      const int row = blockIdx.x * blockDim.y + threadIdx.y;
      if (row >= f.rows) {
        return;
      }
      for (int jb = blockIdx.y; jb < num_blocks; jb += gridDim.y) {
        const int expert = expert_ids[jb];
        if (expert < others.tensors.lo[0] || expert >= others.tensors.end || tensors.has(expert)) {
          continue;
        }
        codes_vec_other_rows<kRoutes>(Others{}, f, others, expert, sorted_ids + jb * kRoutes, numel, row);
      }
      return;
    }
  }
  extern __shared__ int partial[];
  const int out_row = (blockIdx.x - other_blocks) * 32 * (blockDim.y / f.split);
  for (int jb = blockIdx.y; jb < num_blocks; jb += gridDim.y) {
    codes_vec_rows<kRoutes>(Codes{}, f, tensors, expert_ids[jb], out_row, sorted_ids + jb * kRoutes, numel, partial);
  }
}

// One route a block (fitq_vec_kernel's walk): grid (as above, 1, routes). A route that is not cold and
// one of an expert in no tensor are not written.
template <typename Codes, typename Others>
__global__ void __maxnreg__((codes_vec_registers<Codes, Others>(false))) fitq_codes_vec_kernel(
    const CodesVecCall f,
    const CodesVecTensors<Codes::kCount> tensors,
    const OtherWeights<Others::kCount> others,
    const int32_t* __restrict__ ids) {
  constexpr bool kOthers = Others::kCount > 0;
  const int32_t route = blockIdx.z;
  const int expert = ids[route];
  if (expert < 0) {
    return;
  }
  const int other_blocks = kOthers ? (f.rows + blockDim.y - 1) / blockDim.y : 0;
  if constexpr (kOthers) {
    if (blockIdx.x < other_blocks) {
      const int row = blockIdx.x * blockDim.y + threadIdx.y;
      if (row < f.rows && expert >= others.tensors.lo[0] && expert < others.tensors.end && !tensors.has(expert)) {
        codes_vec_other_rows<1>(Others{}, f, others, expert, &route, 0, row);
      }
      return;
    }
  }
  extern __shared__ int partial[];
  const int out_row = (blockIdx.x - other_blocks) * 32 * (blockDim.y / f.split);
  codes_vec_rows<1>(Codes{}, f, tensors, expert, out_row, &route, 0, partial);
}

}  // namespace fitq
}  // namespace sglang
