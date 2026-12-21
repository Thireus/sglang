// SPDX-License-Identifier: MIT
//
// GGUF MoE vector projections for experts that sit in several weight tensors, each of a type of
// its own: one launch for all of them. The grids, the walks and the dot products are those of the
// kernels that serve one tensor (moe_vec_multi_iq2_s and moe_vec_multi_gen for several routes of
// an expert per CTA, moe_vec_q and moe_vec_iqk for one route per CTA). The tensors hold
// consecutive ranges of experts; the tensor of a block of routes (or of a route) is found by
// comparing its expert with the ranges' ends, and each tensor has the code of its type: the
// types are the kernel's template arguments, one a tensor, in the tensors' order. A route's
// result is the value the one-tensor kernel of its type writes for it: the same function with
// the same arguments.
// JIT-only: the AOT build does not include this file.
#pragma once

#include "moe_vec_multi.cuh"
#include "moe_vec_multi_gen.cuh"
#include <cstdint>

namespace sglang {
namespace gguf {

// The weight tensors of a launch, passed by value: tensor g holds the experts
// [lo[g], lo[g + 1]), the last one [lo[kCount - 1], end).
template <int kCount>
struct MoeVecFusedTensors {
  const void* weight[kCount];
  int lo[kCount];
  int end;
};

// The routes sids[0..kN) of expert `expert` of the tensor vx of type kQuantType through row
// `row`. kOwnBody: for IQ2_S the body of its own kernel (moe_vec_multi_iq2_s_routes: the weight
// sub-block unpacked once for the routes) in place of the template's.
template <typename scalar_t, int kQuantType, int kN, bool kOwnBody>
static __device__ __forceinline__ void moe_vec_fused_type_routes(
    const void* __restrict__ vx,
    const int expert,
    const void* __restrict__ vy,
    scalar_t* __restrict__ dst,
    const int32_t* __restrict__ sids,
    const int ncols,
    const int nrows,
    const int token_stride,
    const int top_k,
    const int row) {
  if constexpr (kOwnBody && kQuantType == 22) {
    const int blocks_per_row = ncols / QK_K;
    const block_iq2_s* x =
        ((const block_iq2_s*)vx) + (int64_t)expert * nrows * blocks_per_row + (int64_t)row * blocks_per_row;
    moe_vec_multi_iq2_s_routes<scalar_t, kN>(x, vy, dst, sids, blocks_per_row, nrows, token_stride, top_k, row);
  } else {
    using Dot = MoeVecMultiDot<kQuantType>;
    const int blocks_per_row = ncols / Dot::kBlockSize;
    const int64_t row_size = Dot::kRowMeta + (int64_t)blocks_per_row * Dot::kBlockBytes;
    const void* x = (const char*)vx + ((int64_t)expert * nrows + row) * row_size;
    moe_vec_multi_gen_routes<scalar_t, kQuantType, kN>(
        x, vy, dst, sids, blocks_per_row, nrows, token_stride, top_k, row);
  }
}

// One block of routes of `expert` (inside the tensors' experts), looked up from tensor kIndex
// on, whose type is kType: `valid` routes, first in the block when `whole` (the code built for
// the count runs, as in the one-tensor kernels); a block with a hole goes route by route.
template <typename scalar_t, int kRoutes, int kCount, int kIndex, int kType, int... kRest>
static __device__ __forceinline__ void moe_vec_multi_fused_block(
    const MoeVecFusedTensors<kCount>& tensors,
    const int expert,
    const void* __restrict__ vy,
    scalar_t* __restrict__ dst,
    const int32_t* __restrict__ sids,
    const int valid,
    const bool whole,
    const int ncols,
    const int nrows,
    const int token_stride,
    const int top_k,
    const int numel,
    const int row) {
  if constexpr (sizeof...(kRest) > 0) {
    if (expert >= tensors.lo[kIndex + 1]) {
      moe_vec_multi_fused_block<scalar_t, kRoutes, kCount, kIndex + 1, kRest...>(
          tensors, expert, vy, dst, sids, valid, whole, ncols, nrows, token_stride, top_k, numel, row);
      return;
    }
  }
  const void* vx = tensors.weight[kIndex];
  const int local = expert - tensors.lo[kIndex];
  if (whole) {
#define SGLANG_VEC_FUSED_CASE(N)                                             \
  case N:                                                                    \
    if constexpr (N <= kRoutes) {                                            \
      moe_vec_fused_type_routes<scalar_t, kType, N, true>(                   \
          vx, local, vy, dst, sids, ncols, nrows, token_stride, top_k, row); \
    }                                                                        \
    break;
    switch (valid) {
      SGLANG_VEC_FUSED_CASE(1)
      SGLANG_VEC_FUSED_CASE(2)
      SGLANG_VEC_FUSED_CASE(3)
      SGLANG_VEC_FUSED_CASE(4)
      SGLANG_VEC_FUSED_CASE(5)
      SGLANG_VEC_FUSED_CASE(6)
      SGLANG_VEC_FUSED_CASE(7)
      SGLANG_VEC_FUSED_CASE(8)
      default:
        break;  // no route in the block
    }
#undef SGLANG_VEC_FUSED_CASE
    return;
  }
#pragma unroll 1
  for (int r = 0; r < kRoutes; ++r) {
    if (sids[r] >= 0 && sids[r] < numel) {
      moe_vec_fused_type_routes<scalar_t, kType, 1, true>(
          vx, local, vy, dst, sids + r, ncols, nrows, token_stride, top_k, row);
    }
  }
}

// grid (ceil(nrows / blockDim.y), lanes), block (32, rows per CTA): the launch of
// moe_vec_multi_iq2_s (its comment describes the blocks of routes and the lanes), for the
// tensors of `tensors`, of the types kTypes. vy: q8_1 rows of token_stride ints; dst:
// [numel, nrows]. A block whose expert no tensor holds is skipped (a negative expert among them).
template <typename scalar_t, int kRoutes, int... kTypes>
static __global__ void moe_vec_multi_fused(
    const MoeVecFusedTensors<sizeof...(kTypes)> tensors,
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
    const int max_blocks) {
  static_assert(kRoutes == 2 || kRoutes == 4 || kRoutes == 8, "2, 4 or 8 routes a block");
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= nrows) {
    return;
  }
  const int num_blocks = min(num_post_padded[0] / kRoutes, max_blocks);

  for (int jb = blockIdx.y; jb < num_blocks; jb += gridDim.y) {
    const int expert = expert_ids[jb];
    if (expert < tensors.lo[0] || expert >= tensors.end) {
      continue;
    }
    const int32_t* sids = sorted_ids + jb * kRoutes;

    int valid = 0;   // routes of the block
    int prefix = 0;  // leading routes of the block
#pragma unroll
    for (int r = 0; r < kRoutes; ++r) {
      const bool ok = sids[r] >= 0 && sids[r] < numel;
      valid += ok;
      prefix += ok && prefix == r;
    }
    moe_vec_multi_fused_block<scalar_t, kRoutes, sizeof...(kTypes), 0, kTypes...>(
        tensors, expert, vy, dst, sids, valid, prefix == valid, ncols, nrows, token_stride, top_k, numel, row);
  }
}

// One route of `expert` (inside the tensors' experts), looked up from tensor kIndex on, whose
// type is kType: the loop of the type's one-route kernel (moe_vec_q or moe_vec_iqk).
template <typename scalar_t, int kCount, int kIndex, int kType, int... kRest>
static __device__ __forceinline__ void moe_vec_fused_route(
    const MoeVecFusedTensors<kCount>& tensors,
    const int expert,
    const void* __restrict__ vy,
    scalar_t* __restrict__ dst,
    const int32_t* __restrict__ route,
    const int ncols,
    const int nrows,
    const int token_stride,
    const int top_k,
    const int row) {
  if constexpr (sizeof...(kRest) > 0) {
    if (expert >= tensors.lo[kIndex + 1]) {
      moe_vec_fused_route<scalar_t, kCount, kIndex + 1, kRest...>(
          tensors, expert, vy, dst, route, ncols, nrows, token_stride, top_k, row);
      return;
    }
  }
  moe_vec_fused_type_routes<scalar_t, kType, 1, false>(
      tensors.weight[kIndex], expert - tensors.lo[kIndex], vy, dst, route, ncols, nrows, token_stride, top_k, row);
}

// grid (ceil(nrows / blockDim.y), 1, routes), block (32, rows per CTA): the launch of moe_vec_q
// and moe_vec_iqk, for the tensors of `tensors`, of the types kTypes. Route z reads the
// activation row z / top_k and writes dst[z]; a negative route is written zero, a route whose
// expert no tensor holds is left as it is.
template <typename scalar_t, int... kTypes>
static __global__ void moe_vec_fused(
    const MoeVecFusedTensors<sizeof...(kTypes)> tensors,
    const void* __restrict__ vy,
    scalar_t* __restrict__ dst,
    const int32_t* __restrict__ topk_ids,
    const int top_k,
    const int ncols,
    const int nrows,
    const int token_stride) {
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= nrows) {
    return;
  }
  const int32_t route = blockIdx.z;
  const int expert = topk_ids[route];
  if (expert < 0) {
    if (threadIdx.x == 0) {
      dst[(int64_t)route * nrows + row] = scalar_t(0.0f);
    }
    return;
  }
  if (expert < tensors.lo[0] || expert >= tensors.end) {
    return;
  }
  moe_vec_fused_route<scalar_t, sizeof...(kTypes), 0, kTypes...>(
      tensors, expert, vy, dst, &route, ncols, nrows, token_stride, top_k, row);
}

}  // namespace gguf
}  // namespace sglang
