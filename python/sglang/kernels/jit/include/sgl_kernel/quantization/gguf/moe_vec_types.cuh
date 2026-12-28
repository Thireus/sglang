// SPDX-License-Identifier: MIT
//
// The types of the GGUF MoE vector kernels, one row each: ggml's (the kernel moe_vec_q,
// moe_vec.cuh) and ik_llama.cpp's (moe_vec_iqk, moe_vec_iqk.cuh). A row gives a type's packed row
// layout, the thread layout of its kernel and its dot product, and both users are built from it:
// `run` launches the single-route kernel (gguf_moe_a8_vec), `add` is the call the multi-route
// kernels make once per route (moe_vec_multi_gen.cuh, moe_vec_fused.cuh). A type's block, words
// per thread and dot product are written once, so the kernels cannot differ in them.
// JIT-only: the AOT build keeps the launchers of moe_vec.cuh.
#pragma once

#include "moe_vec_iqk.cuh"
#include "moe_vec_nt.cuh"
#include <cstdint>

namespace sglang {
namespace gguf {

// kBlockSize values per block, kWords 4-value words per block, kVdr words per thread and call.
// Row bytes = kRowMeta + K / kBlockSize * kBlockBytes (ggml_row_size): ik's IQ4_KS and trellis
// (KT) rows start with a 4-byte scale, its IQ2_KS / IQ3_KS / IQ2_KL rows with a 2-byte one.
// kAlignment is the address a row must start on: the block's own, or more when the dot product
// loads wider words than the block's fields (IQ2_K reads its scales and codes as 32-bit words).
// `add` adds to *tmp what one call of the single-route kernel's loop adds for the row at `row`,
// the weight block i and the thread's first word iqs; y is the Q8_1 block that block i starts at.
// `run` launches the single-route kernel for m tokens of topk routes on rows of k values, n rows
// an expert: grid (ceil(n / GGML_CUDA_MMV_Y), 1, routes), GGML_CUDA_MMV_Y warps a CTA.
template <int kQuantType>
struct MoeVecFormat;

// A type of moe_vec_q: rows of whole blocks, no row header.
#define SGLANG_MOE_VEC_FORMAT_GGML(type, qk, qi, block, vdr, dot)                                                 \
  template <>                                                                                                     \
  struct MoeVecFormat<type> {                                                                                     \
    static constexpr int kBlockSize = qk;                                                                         \
    static constexpr int kWords = qi;                                                                             \
    static constexpr int kVdr = vdr;                                                                              \
    static constexpr int kRowMeta = 0;                                                                            \
    static constexpr int kBlockBytes = sizeof(block);                                                             \
    static constexpr int kAlignment = alignof(block);                                                             \
    static __device__ __forceinline__ void                                                                        \
    add(const void* __restrict__ row, const block_q8_1* __restrict__ y, const int i, const int iqs, float* tmp) { \
      *tmp += dot((const block*)row + i, y, iqs);                                                                 \
    }                                                                                                             \
    template <typename scalar_t>                                                                                  \
    static void                                                                                                   \
    run(const void* w,                                                                                            \
        const void* q,                                                                                            \
        scalar_t* y,                                                                                              \
        const int* ids,                                                                                           \
        int topk,                                                                                                 \
        int m,                                                                                                    \
        int k,                                                                                                    \
        int n,                                                                                                    \
        int stride,                                                                                               \
        int expert_lo,                                                                                            \
        int expert_hi,                                                                                            \
        cudaStream_t stream) {                                                                                    \
      const dim3 grid((n + GGML_CUDA_MMV_Y - 1) / GGML_CUDA_MMV_Y, 1, m * topk);                                  \
      const dim3 threads(WARP_SIZE, GGML_CUDA_MMV_Y, 1);                                                          \
      moe_vec_q<scalar_t, qk, qi, block, vdr, dot>                                                                \
          <<<grid, threads, 0, stream>>>(w, q, y, ids, topk, k, n, stride, expert_lo, expert_hi);                 \
    }                                                                                                             \
  }

// A type of moe_vec_iqk: 32 words per 256 values, 4 words per thread, rows addressed in bytes.
#define SGLANG_MOE_VEC_FORMAT_IQK(type, block, meta, alignment, dot)                                              \
  template <>                                                                                                     \
  struct MoeVecFormat<type> {                                                                                     \
    static constexpr int kBlockSize = QK_K;                                                                       \
    static constexpr int kWords = QK_K / 8;                                                                       \
    static constexpr int kVdr = 4;                                                                                \
    static constexpr int kRowMeta = meta;                                                                         \
    static constexpr int kBlockBytes = sizeof(block);                                                             \
    static constexpr int kAlignment = alignment;                                                                  \
    static __device__ __forceinline__ void                                                                        \
    add(const void* __restrict__ row, const block_q8_1* __restrict__ y, const int i, const int iqs, float* tmp) { \
      dot(row, y, i, iqs, tmp);                                                                                   \
    }                                                                                                             \
    template <typename scalar_t>                                                                                  \
    static void                                                                                                   \
    run(const void* w,                                                                                            \
        const void* q,                                                                                            \
        scalar_t* y,                                                                                              \
        const int* ids,                                                                                           \
        int topk,                                                                                                 \
        int m,                                                                                                    \
        int k,                                                                                                    \
        int n,                                                                                                    \
        int stride,                                                                                               \
        int expert_lo,                                                                                            \
        int expert_hi,                                                                                            \
        cudaStream_t stream) {                                                                                    \
      const dim3 grid((n + GGML_CUDA_MMV_Y - 1) / GGML_CUDA_MMV_Y, 1, m * topk);                                  \
      const dim3 threads(WARP_SIZE, GGML_CUDA_MMV_Y, 1);                                                          \
      moe_vec_iqk<scalar_t, block, meta, 4, dot>                                                                  \
          <<<grid, threads, 0, stream>>>(w, q, y, ids, topk, k, n, stride, expert_lo, expert_hi);                 \
    }                                                                                                             \
  }

// ggml's types.
SGLANG_MOE_VEC_FORMAT_GGML(2, QK4_0, QI4_0, block_q4_0, VDR_Q4_0_Q8_1_MMVQ, vec_dot_q4_0_q8_1);
SGLANG_MOE_VEC_FORMAT_GGML(3, QK4_0, QI4_1, block_q4_1, VDR_Q4_1_Q8_1_MMVQ, vec_dot_q4_1_q8_1);
SGLANG_MOE_VEC_FORMAT_GGML(6, QK5_0, QI5_0, block_q5_0, VDR_Q5_0_Q8_1_MMVQ, vec_dot_q5_0_q8_1);
SGLANG_MOE_VEC_FORMAT_GGML(7, QK5_1, QI5_1, block_q5_1, VDR_Q5_1_Q8_1_MMVQ, vec_dot_q5_1_q8_1);
SGLANG_MOE_VEC_FORMAT_GGML(8, QK8_0, QI8_0, block_q8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1);
SGLANG_MOE_VEC_FORMAT_GGML(10, QK_K, QI2_K, block_q2_K, VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1);
SGLANG_MOE_VEC_FORMAT_GGML(11, QK_K, QI3_K, block_q3_K, VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1);
SGLANG_MOE_VEC_FORMAT_GGML(12, QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1);
SGLANG_MOE_VEC_FORMAT_GGML(13, QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1);
SGLANG_MOE_VEC_FORMAT_GGML(14, QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1);
SGLANG_MOE_VEC_FORMAT_GGML(16, QK_K, QI2_XXS, block_iq2_xxs, 1, vec_dot_iq2_xxs_q8_1);
SGLANG_MOE_VEC_FORMAT_GGML(17, QK_K, QI2_XS, block_iq2_xs, 1, vec_dot_iq2_xs_q8_1);
SGLANG_MOE_VEC_FORMAT_GGML(22, QK_K, QI2_S, block_iq2_s, 1, vec_dot_iq2_s_q8_1);
SGLANG_MOE_VEC_FORMAT_GGML(18, QK_K, QI3_XXS, block_iq3_xxs, 1, vec_dot_iq3_xxs_q8_1);
SGLANG_MOE_VEC_FORMAT_GGML(19, QK_K, QI1_S, block_iq1_s, 1, vec_dot_iq1_s_q8_1);
SGLANG_MOE_VEC_FORMAT_GGML(29, QK_K, QI1_M, block_iq1_m, 1, vec_dot_iq1_m_q8_1);
SGLANG_MOE_VEC_FORMAT_GGML(20, QK4_NL, QI4_NL, block_iq4_nl, VDR_Q4_0_Q8_1_MMVQ, vec_dot_iq4_nl_q8_1);
SGLANG_MOE_VEC_FORMAT_GGML(23, QK_K, QI4_XS, block_iq4_xs, 1, vec_dot_iq4_xs_q8_1);
SGLANG_MOE_VEC_FORMAT_GGML(21, QK_K, QI3_XS, block_iq3_s, 1, vec_dot_iq3_s_q8_1);

// ik_llama.cpp's types.
SGLANG_MOE_VEC_FORMAT_IQK(144, block_iq4_ks, IQ4_KS_ROW_META, alignof(block_iq4_ks), vec_dot_iq4_ks_q8_1);
SGLANG_MOE_VEC_FORMAT_IQK(145, block_iq2_ks, IQ2_KS_ROW_META, alignof(block_iq2_ks), vec_dot_iq2_ks_q8_1);
SGLANG_MOE_VEC_FORMAT_IQK(146, block_iq4_kss, IQ4_KSS_ROW_META, alignof(block_iq4_kss), vec_dot_iq4_kss_q8_1);
SGLANG_MOE_VEC_FORMAT_IQK(152, block_iq5_ks, IQ5_KS_ROW_META, alignof(block_iq5_ks), vec_dot_iq5_ks_q8_1);
SGLANG_MOE_VEC_FORMAT_IQK(155, block_iq4_kt, IQK_KT_ROW_META, alignof(block_iq4_kt), vec_dot_iq4_kt_q8_1);
SGLANG_MOE_VEC_FORMAT_IQK(156, block_iq3_ks, IQ3_KS_ROW_META, alignof(block_iq3_ks), vec_dot_iq3_ks_q8_1);
SGLANG_MOE_VEC_FORMAT_IQK(157, block_iq2_kl, IQ2_KL_ROW_META, alignof(block_iq2_kl), vec_dot_iq2_kl_q8_1);
SGLANG_MOE_VEC_FORMAT_IQK(137, block_iq2_k, IQ2_K_ROW_META, IQ2_K_ALIGNMENT, vec_dot_iq2_k_q8_1);
SGLANG_MOE_VEC_FORMAT_IQK(138, block_iq3_k, IQ3_K_ROW_META, IQ3_K_ALIGNMENT, vec_dot_iq3_k_q8_1);
SGLANG_MOE_VEC_FORMAT_IQK(139, block_iq4_k, IQ4_K_ROW_META, IQ4_K_ALIGNMENT, vec_dot_iq4_k_q8_1);
SGLANG_MOE_VEC_FORMAT_IQK(140, block_iq5_k, IQ5_K_ROW_META, IQ5_K_ALIGNMENT, vec_dot_iq5_k_q8_1);
SGLANG_MOE_VEC_FORMAT_IQK(141, block_iq6_k, IQ6_K_ROW_META, IQ6_K_ALIGNMENT, vec_dot_iq6_k_q8_1);
SGLANG_MOE_VEC_FORMAT_IQK(158, block_iq1_kt, IQK_KT_ROW_META, alignof(block_iq1_kt), vec_dot_iq1_kt_q8_1);
SGLANG_MOE_VEC_FORMAT_IQK(153, block_iq2_kt, IQK_KT_ROW_META, alignof(block_iq2_kt), vec_dot_iq2_kt_q8_1);
SGLANG_MOE_VEC_FORMAT_IQK(154, block_iq3_kt, IQK_KT_ROW_META, alignof(block_iq3_kt), vec_dot_iq3_kt_q8_1);
SGLANG_MOE_VEC_FORMAT_IQK(133, block_q6_0_x8, Q6_0_ROW_META, Q6_0_ALIGNMENT, vec_dot_q6_0_q8_1);
SGLANG_MOE_VEC_FORMAT_IQK(151, block_q8_kv, Q8_KV_ROW_META, Q8_KV_ALIGNMENT, vec_dot_q8_kv_q8_1);
SGLANG_MOE_VEC_FORMAT_IQK(219, block_iq1_s_r4_x8, IQ1_S_R4_ROW_META, IQ1_S_R4_ALIGNMENT, vec_dot_iq1_s_r4_q8_1);
SGLANG_MOE_VEC_FORMAT_IQK(229, block_iq1_m_r4_x8, IQ1_M_R4_ROW_META, IQ1_M_R4_ALIGNMENT, vec_dot_iq1_m_r4_q8_1);
SGLANG_MOE_VEC_FORMAT_IQK(399, block_q8_k_r8_row, Q8_K_R8_ROW_META, Q8_K_R8_ALIGNMENT, vec_dot_q8_k_r8_q8_1);
SGLANG_MOE_VEC_FORMAT_IQK(135, block_iq2_bn_x4, IQ2_BN_ROW_META, IQ2_BN_ALIGNMENT, vec_dot_iq2_bn_q8_1);
SGLANG_MOE_VEC_FORMAT_IQK(134, block_iq1_bn_x4, IQ1_BN_ROW_META, IQ1_BN_ALIGNMENT, vec_dot_iq1_bn_q8_1);

// IQ4_NT and IQ3_NT: rows of another layout (vec_row_layout.cuh), the kernel of moe_vec_nt.cuh.
template <>
struct MoeVecFormat<171> : MoeVecNtFormat<64> {};
template <>
struct MoeVecFormat<172> : MoeVecNtFormat<48> {};

#undef SGLANG_MOE_VEC_FORMAT_GGML
#undef SGLANG_MOE_VEC_FORMAT_IQK

}  // namespace gguf
}  // namespace sglang
