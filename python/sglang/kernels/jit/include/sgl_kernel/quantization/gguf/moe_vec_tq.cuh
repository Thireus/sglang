// SPDX-License-Identifier: MIT
//
// The GGUF vector kernels of ik_llama.cpp's six Gyro trellis types: one row of input an expert (MoE),
// several routes of one expert a CTA (MoE), and a dense matrix. The generic kernels (moe_vec_iqk.cuh,
// moe_vec_multi_gen.cuh, vec_rows.cuh) serve these types too, with the type's dot product
// (vec_dot_tq.cuh); these three are the same loops for types that are bound by their look-ups rather
// than by the memory: the codebook sits in the CTA's shared memory (tq_types.cuh), and a run of 32
// values is unpacked once for every row of activations it is multiplied with, or its activations are
// read once for two rows of weights.
//
// Which thread takes which values, the float expression of a run and the order of the sums are the
// generic kernels', so the three give the bits those give, and the same ones as each other.
#pragma once

#include "vec_dot_tq.cuh"
#include "vec_rows.cuh"
#include <cstdint>

namespace sglang {
namespace gguf {

// The 32 activations of a Q8_1 block as words, and their scale times the codebook's.
struct TqActivations {
  int q8[8];
  float scale;

  __device__ __forceinline__ explicit TqActivations(const block_q8_1* __restrict__ y) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      q8[j] = ((const int*)y->qs)[j];
    }
    scale = __low2float(y->ds) * kTqI8Scale;
  }
};

// The 32 weights of run ib32 of a step: vec_dot_tq_q8_1 in two parts.
struct TqWeights {
  int v[8];
  float scale;

  template <typename Step>
  __device__ __forceinline__ TqWeights(const Step* __restrict__ step, const int ib32) {
    step->values(ib32, tq_codebook_shared, v);
    scale = step->scale(ib32 / 4);
  }

  __device__ __forceinline__ float dot(const TqActivations& a) const {
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      sumi = __dp4a(v[j], a.q8[j], sumi);
    }
    return scale * a.scale * (float)sumi;
  }
};

static __device__ __forceinline__ float tq_warp_sum(float sum) {
#pragma unroll
  for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
    sum += SGLANG_SHFL_XOR_SYNC(uint32_t(-1), sum, mask);
  }
  return sum;
}

// The kernel of gguf_moe_a8_vec, a warp taking kRows consecutive rows of the expert.
// grid (ceil(nrows / (kRows * warps)), 1, routes), block (32, warps); the arguments are moe_vec_iqk's.
template <typename scalar_t, int kQuantType, int kRows>
static __global__ void moe_vec_tq(
    const void* __restrict__ vx,
    const void* __restrict__ vy,
    scalar_t* __restrict__ dst,
    const int* topk_ids,
    const int topk,
    const int ncols,
    const int nrows,
    const int token_stride,
    const int expert_lo,
    const int expert_hi) {
  using Step = TqStepOf<kQuantType>;
  const int row = (blockIdx.x * blockDim.y + threadIdx.y) * kRows;
  const int expert = topk_ids[blockIdx.z];
  scalar_t* out = dst + (int64_t)blockIdx.z * nrows + row;
  if (expert < 0) {
    if (threadIdx.x == 0) {
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        if (row + r < nrows) {
          out[r] = scalar_t(0.0f);
        }
      }
    }
    return;
  }
  // a route of another cold group (outside [expert_lo, expert_hi)) is left as it is
  if (expert < expert_lo || expert >= expert_hi) {
    return;
  }

  tq_fill_codebook_shared();
  __syncthreads();
  if (row >= nrows) {
    return;
  }

  const int steps = ncols / QK_K;
  const Step* x = (const Step*)vx + ((int64_t)(expert - expert_lo) * nrows + row) * steps;
  const block_q8_1* y = (const block_q8_1*)((const int*)vy + (int64_t)(blockIdx.z / topk) * token_stride);
  const int last = nrows - 1 - row;  // a row past the expert's repeats its last one and is not stored
  const int ib32 = threadIdx.x % 8;

  float sum[kRows] = {0.0f};
  for (int i = threadIdx.x / 8; i < steps; i += WARP_SIZE / 8) {
    const TqActivations a(y + 8 * i + ib32);
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      sum[r] += TqWeights(x + (int64_t)min(r, last) * steps + i, ib32).dot(a);
    }
  }
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    sum[r] = tq_warp_sum(sum[r]);
    if (threadIdx.x == 0 && r <= last) {
      out[r] = sum[r];
    }
  }
}

// The routes of one block of moe_vec_multi_tq through the weight row x: route[r] < 0 is no route.
// kHoles = false: every one of the kN is a route.
template <typename scalar_t, int kQuantType, int kN, bool kHoles>
static __device__ __forceinline__ void moe_vec_multi_tq_routes(
    const TqStepOf<kQuantType>* __restrict__ x,
    const void* __restrict__ vy,
    scalar_t* __restrict__ dst,
    const int32_t* __restrict__ sids,
    const int steps,
    const int nrows,
    const int token_stride,
    const int top_k,
    const int numel,
    const int row) {
  int route[kN];
  const block_q8_1* y[kN];
  float sum[kN];
#pragma unroll
  for (int r = 0; r < kN; ++r) {
    route[r] = !kHoles || (sids[r] >= 0 && sids[r] < numel) ? sids[r] : -1;
    y[r] = (const block_q8_1*)((const int*)vy + (int64_t)(max(route[r], 0) / top_k) * token_stride);
    sum[r] = 0.0f;
  }
  const int ib32 = threadIdx.x % 8;
  for (int i = threadIdx.x / 8; i < steps; i += WARP_SIZE / 8) {
    const TqWeights w(x + i, ib32);
#pragma unroll
    for (int r = 0; r < kN; ++r) {
      if (!kHoles || route[r] >= 0) {
        sum[r] += w.dot(TqActivations(y[r] + 8 * i + ib32));
      }
    }
  }
#pragma unroll
  for (int r = 0; r < kN; ++r) {
    sum[r] = tq_warp_sum(sum[r]);
    if (threadIdx.x == 0 && (!kHoles || route[r] >= 0)) {
      dst[(int64_t)route[r] * nrows + row] = sum[r];
    }
  }
}

// The kernel of gguf_moe_vec_multi: moe_vec_multi_gen's grid, arguments and walk over the blocks of
// routes. kPrefix: the code built for a block's route count where its routes come first.
template <typename scalar_t, int kQuantType, int kRoutes, bool kPrefix>
static __global__ void moe_vec_multi_tq(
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
  using Step = TqStepOf<kQuantType>;
  const int num_blocks = min(num_post_padded[0] / kRoutes, max_blocks);
  if (blockIdx.y >= num_blocks) {
    return;
  }
  tq_fill_codebook_shared();
  __syncthreads();
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= nrows) {
    return;
  }

  const int steps = ncols / QK_K;
  for (int jb = blockIdx.y; jb < num_blocks; jb += gridDim.y) {
    const int expert = expert_ids[jb];
    if (expert < expert_lo || expert >= expert_hi) {
      continue;
    }
    const int32_t* sids = sorted_ids + jb * kRoutes;
    const Step* x = (const Step*)vx + ((int64_t)(expert - expert_lo) * nrows + row) * steps;

    int valid = 0;   // routes of the block
    int prefix = 0;  // leading routes of the block
#pragma unroll
    for (int r = 0; r < kRoutes; ++r) {
      const bool ok = sids[r] >= 0 && sids[r] < numel;
      valid += ok;
      prefix += ok && prefix == r;
    }
    if (!kPrefix || prefix != valid) {
      moe_vec_multi_tq_routes<scalar_t, kQuantType, kRoutes, true>(
          x, vy, dst, sids, steps, nrows, token_stride, top_k, numel, row);
      continue;
    }
#define SGLANG_VEC_MULTI_TQ_CASE(N)                                         \
  case N:                                                                   \
    if constexpr (N <= kRoutes) {                                           \
      moe_vec_multi_tq_routes<scalar_t, kQuantType, N, false>(              \
          x, vy, dst, sids, steps, nrows, token_stride, top_k, numel, row); \
    }                                                                       \
    break;
    switch (valid) {
      SGLANG_VEC_MULTI_TQ_CASE(1)
      SGLANG_VEC_MULTI_TQ_CASE(2)
      SGLANG_VEC_MULTI_TQ_CASE(3)
      SGLANG_VEC_MULTI_TQ_CASE(4)
      SGLANG_VEC_MULTI_TQ_CASE(5)
      SGLANG_VEC_MULTI_TQ_CASE(6)
      SGLANG_VEC_MULTI_TQ_CASE(7)
      SGLANG_VEC_MULTI_TQ_CASE(8)
      default:
        break;  // no route in the block
    }
#undef SGLANG_VEC_MULTI_TQ_CASE
  }
}

// The kernel of gguf_vec_rows with one warp a weight row: vec_rows_iqk's launch and store.
template <typename scalar_t, int kQuantType, int kN>
static __global__ void vec_rows_tq(
    const void* __restrict__ vx,
    const void* __restrict__ vy,
    scalar_t* __restrict__ dst,
    const int ncols,
    const int nrows,
    const int token_stride) {
  tq_fill_codebook_shared();
  __syncthreads();
  const int row = blockIdx.x * blockDim.z + threadIdx.z;
  if (row >= nrows) {
    return;
  }
  const int steps = ncols / QK_K;
  const TqStepOf<kQuantType>* x = (const TqStepOf<kQuantType>*)vx + (int64_t)row * steps;
  const int ib32 = threadIdx.x % 8;
  float sum[kN] = {0.0f};
  for (int i = threadIdx.x / 8; i < steps; i += WARP_SIZE / 8) {
    const TqWeights w(x + i, ib32);
#pragma unroll
    for (int r = 0; r < kN; ++r) {
      const block_q8_1* y = (const block_q8_1*)((const int*)vy + (int64_t)r * token_stride);
      sum[r] += w.dot(TqActivations(y + 8 * i + ib32));
    }
  }
  vec_rows_store<scalar_t, kN, true>(sum, dst, nrows, row, true);
}

}  // namespace gguf
}  // namespace sglang
