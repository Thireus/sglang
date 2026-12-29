// SPDX-License-Identifier: MIT
//
// Q2_0 (42) and PQ2_0 (142) in the table of the dense GGUF vector kernel (vec_rows.cuh): the dot
// product of the MoE vector kernels (moe_vec_types_q2.cuh).
#pragma once

#include "moe_vec_types_q2.cuh"
#include "vec_rows.cuh"

namespace sglang {
namespace gguf {

template <int kValues>
struct VecRowsFormatQ2 {
  static constexpr int kBlockSize = QK_K;
  static constexpr int kRowMeta = kQ2RowMeta;
  static constexpr int kBlockBytes = sizeof(block_q2_step<kValues>);
  static constexpr int kAlignment = kQ2Alignment;
  static constexpr int kThreadsPerBlock = QK_K / 8 / kQ2Vdr;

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
      vec_rows_iqk<scalar_t, block_q2_step<kValues>, kQ2RowMeta, kQ2Vdr, vec_dot_q2_q8_1<kValues>, kN, true>
          <<<grid, threads, 0, stream>>>(w, q, y, k, n, stride);
    } else if constexpr (kN <= kVecRowsMaxWarpedRows) {
      vec_rows_iqk<scalar_t, block_q2_step<kValues>, kQ2RowMeta, kQ2Vdr, vec_dot_q2_q8_1<kValues>, kN, false>
          <<<grid, threads, 0, stream>>>(w, q, y, k, n, stride);
    }
  }
};

template <>
struct VecRowsFormat<GGML_TYPE_Q2_0_ID> : VecRowsFormatQ2<64> {};
template <>
struct VecRowsFormat<GGML_TYPE_PQ2_0_ID> : VecRowsFormatQ2<128> {};

}  // namespace gguf
}  // namespace sglang
