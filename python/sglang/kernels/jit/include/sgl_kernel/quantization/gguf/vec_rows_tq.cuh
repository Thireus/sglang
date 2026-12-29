// SPDX-License-Identifier: MIT
//
// The rows of the dense vector kernel's type table (vec_rows.cuh) for ik_llama.cpp's six Gyro
// trellis types. Compiled behind the kernel's source (kernels/ops/moe/gguf_type_headers.py).
#pragma once

#include "moe_vec_tq.cuh"
#include "vec_rows_format.cuh"

namespace sglang {
namespace gguf {

// One warp a weight row: the family's kernel. Several warps a weight row (a small matrix, whose CTAs
// take a row each): the generic kernel, whose few look-ups a CTA do not pay for a copy of the codebook.
template <int kQuantType>
struct VecRowsFormatTq : VecRowsFormatIqk<TqStepOf<kQuantType>, 0, 4, vec_dot_tq_q8_1<kQuantType>> {
  using Generic = VecRowsFormatIqk<TqStepOf<kQuantType>, 0, 4, vec_dot_tq_q8_1<kQuantType>>;

  template <typename scalar_t, int kN>
  static void launch(
      dim3 grid,
      dim3 threads,
      cudaStream_t stream,
      const void* w,
      const void* q,
      scalar_t* y,
      int k,
      int n,
      int stride) {
    if (threads.y == 1) {
      vec_rows_tq<scalar_t, kQuantType, kN><<<grid, threads, 0, stream>>>(w, q, y, k, n, stride);
    } else {
      Generic::template launch<scalar_t, kN>(grid, threads, stream, w, q, y, k, n, stride);
    }
  }
};

template <>
struct VecRowsFormat<GGML_TYPE_TQK6_ID> : VecRowsFormatTq<GGML_TYPE_TQK6_ID> {};
template <>
struct VecRowsFormat<GGML_TYPE_TQK7_ID> : VecRowsFormatTq<GGML_TYPE_TQK7_ID> {};
template <>
struct VecRowsFormat<GGML_TYPE_TQ2_T_ID> : VecRowsFormatTq<GGML_TYPE_TQ2_T_ID> {};
template <>
struct VecRowsFormat<GGML_TYPE_TQP5_ID> : VecRowsFormatTq<GGML_TYPE_TQP5_ID> {};
template <>
struct VecRowsFormat<GGML_TYPE_TQP6_ID> : VecRowsFormatTq<GGML_TYPE_TQP6_ID> {};
template <>
struct VecRowsFormat<GGML_TYPE_TQP7_ID> : VecRowsFormatTq<GGML_TYPE_TQP7_ID> {};

}  // namespace gguf
}  // namespace sglang
