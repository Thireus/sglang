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
// JIT-only: the AOT build does not include this file.
#pragma once

#include "moe_vec_iqk.cuh"
#include "moe_vec_nt.cuh"
#include "vec_row_layout.cuh"
#include <cstdint>

namespace sglang {
namespace gguf {

// What the kernel needs of a type: the thread layout of its single-route kernel (kWords 4-value
// words per block of kBlockSize values, kVdr words per thread), its row layout (kRowMeta bytes of
// row header, then blocks of kBlockBytes) and its dot product. `add` adds to *tmp what one call
// of the single-route kernel's loop adds for the row at `row`, the weight block i and the
// thread's first word iqs; y is the Q8_1 block that block i starts at.
template <int kQuantType>
struct MoeVecMultiDot;

// A type of moe_vec_q: rows of whole blocks, no row header.
#define SGLANG_VEC_MULTI_GGML(type, qk, qi, block, vdr, dot)                                                      \
  template <>                                                                                                     \
  struct MoeVecMultiDot<type> {                                                                                   \
    static constexpr int kBlockSize = qk;                                                                         \
    static constexpr int kWords = qi;                                                                             \
    static constexpr int kVdr = vdr;                                                                              \
    static constexpr int kRowMeta = 0;                                                                            \
    static constexpr int kBlockBytes = sizeof(block);                                                             \
    static __device__ __forceinline__ void                                                                        \
    add(const void* __restrict__ row, const block_q8_1* __restrict__ y, const int i, const int iqs, float* tmp) { \
      *tmp += dot((const block*)row + i, y, iqs);                                                                 \
    }                                                                                                             \
  }

// A type of moe_vec_iqk: 32 words per 256 values, 4 words per thread, rows addressed in bytes.
#define SGLANG_VEC_MULTI_IQK(type, block, meta, dot)                                                              \
  template <>                                                                                                     \
  struct MoeVecMultiDot<type> {                                                                                   \
    static constexpr int kBlockSize = QK_K;                                                                       \
    static constexpr int kWords = QK_K / 8;                                                                       \
    static constexpr int kVdr = 4;                                                                                \
    static constexpr int kRowMeta = meta;                                                                         \
    static constexpr int kBlockBytes = sizeof(block);                                                             \
    static __device__ __forceinline__ void                                                                        \
    add(const void* __restrict__ row, const block_q8_1* __restrict__ y, const int i, const int iqs, float* tmp) { \
      dot(row, y, i, iqs, tmp);                                                                                   \
    }                                                                                                             \
  }

// The instantiations of moe_vec.cuh, in its order.
SGLANG_VEC_MULTI_GGML(2, QK4_0, QI4_0, block_q4_0, VDR_Q4_0_Q8_1_MMVQ, vec_dot_q4_0_q8_1);
SGLANG_VEC_MULTI_GGML(3, QK4_0, QI4_1, block_q4_1, VDR_Q4_1_Q8_1_MMVQ, vec_dot_q4_1_q8_1);
SGLANG_VEC_MULTI_GGML(6, QK5_0, QI5_0, block_q5_0, VDR_Q5_0_Q8_1_MMVQ, vec_dot_q5_0_q8_1);
SGLANG_VEC_MULTI_GGML(7, QK5_1, QI5_1, block_q5_1, VDR_Q5_1_Q8_1_MMVQ, vec_dot_q5_1_q8_1);
SGLANG_VEC_MULTI_GGML(8, QK8_0, QI8_0, block_q8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1);
SGLANG_VEC_MULTI_GGML(10, QK_K, QI2_K, block_q2_K, VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1);
SGLANG_VEC_MULTI_GGML(11, QK_K, QI3_K, block_q3_K, VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1);
SGLANG_VEC_MULTI_GGML(12, QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1);
SGLANG_VEC_MULTI_GGML(13, QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1);
SGLANG_VEC_MULTI_GGML(14, QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1);
SGLANG_VEC_MULTI_GGML(16, QK_K, QI2_XXS, block_iq2_xxs, 1, vec_dot_iq2_xxs_q8_1);
SGLANG_VEC_MULTI_GGML(17, QK_K, QI2_XS, block_iq2_xs, 1, vec_dot_iq2_xs_q8_1);
SGLANG_VEC_MULTI_GGML(22, QK_K, QI2_S, block_iq2_s, 1, vec_dot_iq2_s_q8_1);
SGLANG_VEC_MULTI_GGML(18, QK_K, QI3_XXS, block_iq3_xxs, 1, vec_dot_iq3_xxs_q8_1);
SGLANG_VEC_MULTI_GGML(19, QK_K, QI1_S, block_iq1_s, 1, vec_dot_iq1_s_q8_1);
SGLANG_VEC_MULTI_GGML(29, QK_K, QI1_M, block_iq1_m, 1, vec_dot_iq1_m_q8_1);
SGLANG_VEC_MULTI_GGML(20, QK4_NL, QI4_NL, block_iq4_nl, VDR_Q4_0_Q8_1_MMVQ, vec_dot_iq4_nl_q8_1);
SGLANG_VEC_MULTI_GGML(23, QK_K, QI4_XS, block_iq4_xs, 1, vec_dot_iq4_xs_q8_1);
SGLANG_VEC_MULTI_GGML(21, QK_K, QI3_XS, block_iq3_s, 1, vec_dot_iq3_s_q8_1);

// The launchers of moe_vec_iqk.cuh, in their order.
SGLANG_VEC_MULTI_IQK(144, block_iq4_ks, IQ4_KS_ROW_META, vec_dot_iq4_ks_q8_1);
SGLANG_VEC_MULTI_IQK(145, block_iq2_ks, IQ2_KS_ROW_META, vec_dot_iq2_ks_q8_1);
SGLANG_VEC_MULTI_IQK(146, block_iq4_kss, IQ4_KSS_ROW_META, vec_dot_iq4_kss_q8_1);
SGLANG_VEC_MULTI_IQK(152, block_iq5_ks, IQ5_KS_ROW_META, vec_dot_iq5_ks_q8_1);
SGLANG_VEC_MULTI_IQK(155, block_iq4_kt, IQK_KT_ROW_META, vec_dot_iq4_kt_q8_1);
SGLANG_VEC_MULTI_IQK(156, block_iq3_ks, IQ3_KS_ROW_META, vec_dot_iq3_ks_q8_1);
SGLANG_VEC_MULTI_IQK(157, block_iq2_kl, IQ2_KL_ROW_META, vec_dot_iq2_kl_q8_1);
SGLANG_VEC_MULTI_IQK(137, block_iq2_k, IQ2_K_ROW_META, vec_dot_iq2_k_q8_1);
SGLANG_VEC_MULTI_IQK(138, block_iq3_k, IQ3_K_ROW_META, vec_dot_iq3_k_q8_1);
SGLANG_VEC_MULTI_IQK(139, block_iq4_k, IQ4_K_ROW_META, vec_dot_iq4_k_q8_1);
SGLANG_VEC_MULTI_IQK(140, block_iq5_k, IQ5_K_ROW_META, vec_dot_iq5_k_q8_1);
SGLANG_VEC_MULTI_IQK(141, block_iq6_k, IQ6_K_ROW_META, vec_dot_iq6_k_q8_1);
SGLANG_VEC_MULTI_IQK(158, block_iq1_kt, IQK_KT_ROW_META, vec_dot_iq1_kt_q8_1);
SGLANG_VEC_MULTI_IQK(153, block_iq2_kt, IQK_KT_ROW_META, vec_dot_iq2_kt_q8_1);
SGLANG_VEC_MULTI_IQK(154, block_iq3_kt, IQK_KT_ROW_META, vec_dot_iq3_kt_q8_1);
SGLANG_VEC_MULTI_IQK(133, block_q6_0_x8, Q6_0_ROW_META, vec_dot_q6_0_q8_1);
SGLANG_VEC_MULTI_IQK(151, block_q8_kv, Q8_KV_ROW_META, vec_dot_q8_kv_q8_1);
SGLANG_VEC_MULTI_IQK(219, block_iq1_s_r4_x8, IQ1_S_R4_ROW_META, vec_dot_iq1_s_r4_q8_1);
SGLANG_VEC_MULTI_IQK(229, block_iq1_m_r4_x8, IQ1_M_R4_ROW_META, vec_dot_iq1_m_r4_q8_1);
SGLANG_VEC_MULTI_IQK(399, block_q8_k_r8_row, Q8_K_R8_ROW_META, vec_dot_q8_k_r8_q8_1);
SGLANG_VEC_MULTI_IQK(135, block_iq2_bn_x4, IQ2_BN_ROW_META, vec_dot_iq2_bn_q8_1);
SGLANG_VEC_MULTI_IQK(134, block_iq1_bn_x4, IQ1_BN_ROW_META, vec_dot_iq1_bn_q8_1);

// IQ4_NT and IQ3_NT: rows of another layout (vec_row_layout.cuh), the dot product of moe_vec_nt.cuh.
template <>
struct MoeVecMultiDot<171> : MoeVecNtFormat<64> {};
template <>
struct MoeVecMultiDot<172> : MoeVecNtFormat<48> {};

#undef SGLANG_VEC_MULTI_GGML
#undef SGLANG_VEC_MULTI_IQK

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
  using Dot = MoeVecMultiDot<kQuantType>;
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
  using Dot = MoeVecMultiDot<kQuantType>;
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
