// SPDX-License-Identifier: MIT
//
// The down projection of a GGUF MoE layer's vector path with the route weights and the sum over
// top-k in the same launch. A warp takes one route of a token and kRows consecutive rows of its
// expert, the kTopK warps of a CTA take the token's routes side by side, and one of them writes the
// weighted sum: no [routes, hidden] output is stored and read back.
//
// Every value is the one of the separate launches: a projection is its type's dot product
// (moe_vec_types.cuh) called for the same words by the same threads in the same order as in
// moe_vec_q / moe_vec_iqk, rounded to the layer's dtype where those store it, and the terms are
// rounded and added as in gguf_moe_cold_sum.cuh. JIT-only.
#pragma once

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include "moe_vec_iq1.cuh"
#include "moe_vec_types.cuh"
#include <cstdint>

namespace sglang {
namespace gguf {

// The types of moe_vec_iq1.cuh.
constexpr bool is_iq1_vector_type(const int type) {
  return type == 19 || type == 29 || type == 219 || type == 229;
}

// kN rows of weights with one row of activations, by the threads of one warp. An IQ1 type looks its
// codebook up in the shared memory of the CTA, `table` (moe_vec_iq1.cuh); the others have none.
template <int kQuantType>
struct MoeVecRows {
  using Format = MoeVecFormat<kQuantType>;
  static constexpr bool kIq1 = is_iq1_vector_type(kQuantType);
  static constexpr int kTableWords = kIq1 ? kIq1GridEntries : 1;

  static __device__ __forceinline__ void prepare(uint32_t* table) {
    if constexpr (kIq1) {
      iq1_copy_grid(table);
      __syncthreads();
    }
  }

  // Bytes of a packed row of k values.
  static __device__ __forceinline__ int64_t row_bytes(const int k) {
    return Format::kRowMeta + (int64_t)(k / Format::kBlockSize) * Format::kBlockBytes;
  }

  // sums[r]: what the single-route kernel has for the row at rows[r] of k values in front of the
  // rounding to the output dtype; y: the Q8_1 row. Every thread of the warp has the sums.
  template <int kN>
  static __device__ __forceinline__ void
  dot(const char* const (&rows)[kN],
      const block_q8_1* __restrict__ y,
      const int k,
      const uint32_t* __restrict__ table,
      float (&sums)[kN]) {
    if constexpr (kIq1) {
      iq1_rows_dot<kQuantType>(rows, y, k, table, sums);
      return;  // the rest is the other types'
    }
    constexpr int kThreadsPerBlock = Format::kWords / Format::kVdr;
    constexpr int kBlocksPerWarp = Format::kVdr * WARP_SIZE / Format::kWords;
    const int blocks = k / Format::kBlockSize;
    const int iqs = Format::kVdr * (threadIdx.x % kThreadsPerBlock);
#pragma unroll
    for (int r = 0; r < kN; ++r) {
      sums[r] = 0.0f;
    }
    for (int i = threadIdx.x / kThreadsPerBlock; i < blocks; i += kBlocksPerWarp) {
      const block_q8_1* yi = y + i * (Format::kBlockSize / QK8_1);
#pragma unroll
      for (int r = 0; r < kN; ++r) {
        Format::add(rows[r], yi, i, iqs, &sums[r]);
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
};

// w: [E, k, row] packed rows of m values; q: a Q8_1 row a route, q_blocks blocks each; out: [tokens,
// k], the sum over the kTopK routes of a token of weight x projection as gguf_moe_cold_sum.cuh has
// it: a term is rounded to the dtype, slot s goes into the fp32 accumulator s % 4, an inactive route
// adds nothing. A job is one token and kRows of its outputs; a CTA takes the jobs blockIdx.x,
// blockIdx.x + gridDim.x, ... block (32, kTopK).
template <typename scalar_t, int kQuantType, int kRows, int kTopK>
static __global__ void moe_vec_down_sum(
    const char* __restrict__ w,
    const block_q8_1* __restrict__ q,
    scalar_t* __restrict__ out,
    const int32_t* __restrict__ ids,
    const float* __restrict__ weights,
    const int m,
    const int k,
    const int q_blocks,
    const int jobs) {
  using Rows = MoeVecRows<kQuantType>;
  using device::cast;
  __shared__ float s_term[kTopK][kRows];
  __shared__ uint32_t s_table[Rows::kTableWords];
  Rows::prepare(s_table);
  const int groups = k / kRows;
  const int64_t row_bytes = Rows::row_bytes(m);
  const int slot = threadIdx.y;

  for (int job = blockIdx.x; job < jobs; job += gridDim.x) {
    const int token = job / groups;
    const int row = (job - token * groups) * kRows;
    const int route = token * kTopK + slot;
    const int expert = ids[route];
    float sums[kRows];
    if (expert >= 0) {
      const char* rows[kRows];
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        rows[r] = w + ((int64_t)expert * k + row + r) * row_bytes;
      }
      Rows::template dot<kRows>(rows, q + (int64_t)route * q_blocks, m, s_table, sums);
    }
    if (threadIdx.x == 0) {
      const float weight = expert >= 0 ? weights[route] : 0.0f;
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        float term = 0.0f;
        if (expert >= 0) {
          const scalar_t y = sums[r];
          term = cast<fp32_t>(cast<scalar_t>(cast<fp32_t>(y) * weight));
        }
        s_term[slot][r] = term;
      }
    }
    __syncthreads();
    if (threadIdx.y == 0 && threadIdx.x < kRows) {
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int s = 0; s < kTopK; ++s) {
        acc[s & 3] += s_term[s][threadIdx.x];
      }
      out[(int64_t)token * k + row + threadIdx.x] = cast<scalar_t>(((acc[0] + acc[1]) + acc[2]) + acc[3]);
    }
    __syncthreads();  // the next job writes s_term
  }
}

}  // namespace gguf
}  // namespace sglang
