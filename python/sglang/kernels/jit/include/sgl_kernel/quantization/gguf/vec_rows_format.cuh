// SPDX-License-Identifier: MIT
//
// A row of the type table of the dense GGUF vector kernel (vec_rows.cuh) as a base class, for
// the types whose rows sit in a header of their own (vec_rows_<family>.cuh, compiled behind the
// kernel's source in the modules of those types only):
//   template <> struct VecRowsFormat<id> : VecRowsFormatIqk<block, row_meta, alignment, dot> {};
#pragma once

#include "vec_rows.cuh"

namespace sglang {
namespace gguf {

// A type of vec_rows_iqk; the members are those of the rows of vec_rows.cuh.
template <typename block_q_t, int row_meta, int alignment, vec_dot_iqk_cuda_t dot>
struct VecRowsFormatIqk {
  static constexpr int kBlockSize = QK_K;
  static constexpr int kRowMeta = row_meta;
  static constexpr int kBlockBytes = sizeof(block_q_t);
  static constexpr int kAlignment = alignment;
  static constexpr int kThreadsPerBlock = QK_K / 8 / 4;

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
      vec_rows_iqk<scalar_t, block_q_t, row_meta, 4, dot, kN, true>
          <<<grid, threads, 0, stream>>>(w, q, y, k, n, stride);
    } else if constexpr (kN <= kVecRowsMaxWarpedRows) {
      vec_rows_iqk<scalar_t, block_q_t, row_meta, 4, dot, kN, false>
          <<<grid, threads, 0, stream>>>(w, q, y, k, n, stride);
    }
  }
};

}  // namespace gguf
}  // namespace sglang
