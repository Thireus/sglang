// SPDX-License-Identifier: MIT
//
// The rows of the MoE vector kernels' type table (moe_vec_types.cuh) for ik_llama.cpp's six Gyro
// trellis types. Compiled behind the kernel's source (kernels/ops/moe/gguf_type_headers.py).
#pragma once

#include "moe_vec_format.cuh"
#include "moe_vec_tq.cuh"

namespace sglang {
namespace gguf {

// `add` is the type's dot product; `run` launches the family's single-route kernel.
template <int kQuantType>
struct MoeVecFormatTq : MoeVecFormatIqk<TqStepOf<kQuantType>, 0, 4, vec_dot_tq_q8_1<kQuantType>> {
  // Weight rows a warp, on one read of the activations. Of 1, 2 and 4 rows, 2 are the fastest at one
  // route an expert on the types and shapes measured (TQK6, TQ2_T and TQP7, rows of 1536 to 7168 values,
  // RTX PRO 6000 Blackwell), but for TQP7 at 7168 values, where 1 is 5 % faster.
  static constexpr int kRows = 2;

  template <typename scalar_t>
  static void
  run(const void* w,
      const void* q,
      scalar_t* y,
      const int* ids,
      int topk,
      int m,
      int k,
      int n,
      int stride,
      int expert_lo,
      int expert_hi,
      cudaStream_t stream) {
    constexpr int kCtaRows = kRows * GGML_CUDA_MMV_Y;
    const dim3 grid((n + kCtaRows - 1) / kCtaRows, 1, m * topk);
    const dim3 threads(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
    moe_vec_tq<scalar_t, kQuantType, kRows>
        <<<grid, threads, 0, stream>>>(w, q, y, ids, topk, k, n, stride, expert_lo, expert_hi);
  }
};

template <>
struct MoeVecFormat<GGML_TYPE_TQK6_ID> : MoeVecFormatTq<GGML_TYPE_TQK6_ID> {};
template <>
struct MoeVecFormat<GGML_TYPE_TQK7_ID> : MoeVecFormatTq<GGML_TYPE_TQK7_ID> {};
template <>
struct MoeVecFormat<GGML_TYPE_TQ2_T_ID> : MoeVecFormatTq<GGML_TYPE_TQ2_T_ID> {};
template <>
struct MoeVecFormat<GGML_TYPE_TQP5_ID> : MoeVecFormatTq<GGML_TYPE_TQP5_ID> {};
template <>
struct MoeVecFormat<GGML_TYPE_TQP6_ID> : MoeVecFormatTq<GGML_TYPE_TQP6_ID> {};
template <>
struct MoeVecFormat<GGML_TYPE_TQP7_ID> : MoeVecFormatTq<GGML_TYPE_TQP7_ID> {};

}  // namespace gguf
}  // namespace sglang
