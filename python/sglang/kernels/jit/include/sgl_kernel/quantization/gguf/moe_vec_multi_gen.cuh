// SPDX-License-Identifier: MIT
//
// GGUF MoE vector projection for several routes of one expert per CTA, for every type of the
// vector kernels: ggml's (moe_vec_q, moe_vec.cuh) and ik_llama.cpp's (moe_vec_iqk,
// moe_vec_iqk.cuh). The grid, the walk over the blocks of routes and the code built per route
// count are those of the IQ2_S kernel (moe_vec_multi.cuh). A thread takes the weight blocks and
// the values the type's single-route kernel gives it and calls that kernel's dot product once
// per route on the same weight row: the first call brings the weight words in, the others find
// them in registers, so the weights of an expert are read once per block of routes instead of
// once per route. A route's result is the value the single-route kernel writes for it: the same
// function with the same arguments, the same order of the additions, the same warp reduction.
// The dot product and the thread layout of a type are its row of moe_vec_types.cuh, the table
// the single-route kernel is launched from.
// JIT-only: the AOT build does not include this file.
#pragma once

#include "moe_vec_types.cuh"
#include "vec_row_layout.cuh"
#include <cstdint>

namespace sglang {
namespace gguf {

// The routes route[0..kN) of one expert through the weight row at `x` (its header first). kN is
// a compile-time count: no test inside the loops.
template <typename scalar_t, int kQuantType, int kN>
static __device__ __forceinline__ void moe_vec_multi_gen_routes(
    const void* __restrict__ x,
    const void* __restrict__ vy,
    scalar_t* __restrict__ dst,
    const int32_t* __restrict__ sids,
    const int blocks_per_row,
    const int nrows,
    const int token_stride,
    const int top_k,
    const int row) {
  using Dot = MoeVecFormat<kQuantType>;
  constexpr int kThreads = Dot::kWords / Dot::kVdr;                    // threads of the warp per block
  constexpr int kBlocksPerWarp = Dot::kVdr * WARP_SIZE / Dot::kWords;  // as moe_vec_q and moe_vec_iqk
  const int iqs = Dot::kVdr * (threadIdx.x % kThreads);
  const block_q8_1* y[kN];
  float tmp[kN];
#pragma unroll
  for (int r = 0; r < kN; ++r) {
    y[r] = (const block_q8_1*)(((const int*)vy) + (int64_t)(sids[r] / top_k) * token_stride);
    tmp[r] = 0.0f;
  }

  const int ncols = blocks_per_row * Dot::kBlockSize;
  for (int i = threadIdx.x / kThreads; i < blocks_per_row; i += kBlocksPerWarp) {
#pragma unroll
    for (int r = 0; r < kN; ++r) {
      vec_row_add<Dot>(x, ncols, y[r] + i * (Dot::kBlockSize / QK8_1), i, iqs, &tmp[r]);
    }
  }

#pragma unroll
  for (int r = 0; r < kN; ++r) {
    vec_row_finish<Dot>(x, ncols, y[r], &tmp[r]);
    float t = tmp[r];
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
      t += SGLANG_SHFL_XOR_SYNC(uint32_t(-1), t, mask);
    }
    if (threadIdx.x == 0) {
      dst[(int64_t)sids[r] * nrows + row] = t;
    }
  }
}

// grid (ceil(nrows / blockDim.y), lanes), block (32, rows per CTA): the launch of
// moe_vec_multi_iq2_s, whose comment describes the blocks of routes, the lanes and kPrefix.
// vx: packed experts [expert_hi - expert_lo][nrows][row bytes], a row being kRowMeta bytes of
// header and ncols / kBlockSize blocks; vy: q8_1 rows of token_stride ints; dst: [numel, nrows].
// A block whose expert is outside [expert_lo, expert_hi) is skipped (the experts of another
// weight tensor of the layer); inside it the weights are those of expert - expert_lo.
template <typename scalar_t, int kQuantType, int kRoutes, bool kPrefix>
static __global__ void moe_vec_multi_gen(
    const void* __restrict__ vx,
    const void* __restrict__ vy,
    scalar_t* __restrict__ dst,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_post_padded,
    const int ncols,
    const int nrows,
    const int token_stride,
    const int top_k,
    const int numel,
    const int expert_lo,
    const int expert_hi,
    const int max_blocks) {
  static_assert(kRoutes == 2 || kRoutes == 4 || kRoutes == 8, "2, 4 or 8 routes a block");
  using Dot = MoeVecFormat<kQuantType>;
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= nrows) {
    return;
  }
  const int num_blocks = min(num_post_padded[0] / kRoutes, max_blocks);
  const int blocks_per_row = ncols / Dot::kBlockSize;
  const int64_t row_size = vec_row_bytes<Dot>(ncols);

  for (int jb = blockIdx.y; jb < num_blocks; jb += gridDim.y) {
    const int expert = expert_ids[jb];
    if (expert < expert_lo || expert >= expert_hi) {
      continue;
    }
    const int32_t* sids = sorted_ids + jb * kRoutes;
    const void* x = (const char*)vx + ((int64_t)(expert - expert_lo) * nrows + row) * row_size;

    int valid = 0;   // routes of the block
    int prefix = 0;  // leading routes of the block
#pragma unroll
    for (int r = 0; r < kRoutes; ++r) {
      const bool ok = sids[r] >= 0 && sids[r] < numel;
      valid += ok;
      prefix += ok && prefix == r;
    }

    if (kPrefix && prefix == valid) {
// One straight-line body per route count; the count is the same for every thread of the warp.
#define SGLANG_VEC_MULTI_CASE(N)                                              \
  case N:                                                                     \
    if constexpr (N <= kRoutes) {                                             \
      moe_vec_multi_gen_routes<scalar_t, kQuantType, N>(                      \
          x, vy, dst, sids, blocks_per_row, nrows, token_stride, top_k, row); \
    }                                                                         \
    break;
      switch (valid) {
        SGLANG_VEC_MULTI_CASE(1)
        SGLANG_VEC_MULTI_CASE(2)
        SGLANG_VEC_MULTI_CASE(3)
        SGLANG_VEC_MULTI_CASE(4)
        SGLANG_VEC_MULTI_CASE(5)
        SGLANG_VEC_MULTI_CASE(6)
        SGLANG_VEC_MULTI_CASE(7)
        SGLANG_VEC_MULTI_CASE(8)
        default:
          break;  // no route in the block
      }
#undef SGLANG_VEC_MULTI_CASE
      continue;
    }

    // A block with a hole, or a build without the per-count code: each route is tested.
    constexpr int kThreads = Dot::kWords / Dot::kVdr;
    constexpr int kBlocksPerWarp = Dot::kVdr * WARP_SIZE / Dot::kWords;
    const int iqs = Dot::kVdr * (threadIdx.x % kThreads);
    int route[kRoutes];
    const block_q8_1* y[kRoutes];
    float tmp[kRoutes];
#pragma unroll
    for (int r = 0; r < kRoutes; ++r) {
      const int sid = sids[r];
      const bool ok = sid >= 0 && sid < numel;
      route[r] = ok ? sid : -1;
      y[r] = (const block_q8_1*)(((const int*)vy) + (int64_t)(ok ? sid / top_k : 0) * token_stride);
      tmp[r] = 0.0f;
    }

    for (int i = threadIdx.x / kThreads; i < blocks_per_row; i += kBlocksPerWarp) {
#pragma unroll
      for (int r = 0; r < kRoutes; ++r) {
        if (route[r] < 0) {
          continue;
        }
        vec_row_add<Dot>(x, ncols, y[r] + i * (Dot::kBlockSize / QK8_1), i, iqs, &tmp[r]);
      }
    }

#pragma unroll
    for (int r = 0; r < kRoutes; ++r) {
      if (route[r] >= 0) {
        vec_row_finish<Dot>(x, ncols, y[r], &tmp[r]);
      }
      float t = tmp[r];
#pragma unroll
      for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        t += SGLANG_SHFL_XOR_SYNC(uint32_t(-1), t, mask);
      }
      if (threadIdx.x == 0 && route[r] >= 0) {
        dst[(int64_t)route[r] * nrows + row] = t;
      }
    }
  }
}

}  // namespace gguf
}  // namespace sglang
