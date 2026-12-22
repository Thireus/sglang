// SPDX-License-Identifier: MIT
//
// A row of the type table of the GGUF MoE vector kernels (moe_vec_types.cuh) as a base class,
// for the types whose rows sit in a header of their own (moe_vec_types_<family>.cuh, compiled
// behind the kernel's source in the modules of those types only):
//   template <> struct MoeVecFormat<id> : MoeVecFormatIqk<block, row_meta, alignment, dot> {};
#pragma once

#include "moe_vec_types.cuh"

namespace sglang {
namespace gguf {

// A type of moe_vec_iqk: 32 words per 256 values, 4 words per thread, rows addressed in bytes,
// row bytes = row_meta + K / 256 * sizeof(block_q_t). The members are those of the rows of
// moe_vec_types.cuh.
template <typename block_q_t, int row_meta, int alignment, vec_dot_iqk_cuda_t dot>
struct MoeVecFormatIqk {
  static constexpr int kBlockSize = QK_K;
  static constexpr int kWords = QK_K / 8;
  static constexpr int kVdr = 4;
  static constexpr int kRowMeta = row_meta;
  static constexpr int kBlockBytes = sizeof(block_q_t);
  static constexpr int kAlignment = alignment;

  static __device__ __forceinline__ void
  add(const void* __restrict__ row, const block_q8_1* __restrict__ y, const int i, const int iqs, float* tmp) {
    dot(row, y, i, iqs, tmp);
  }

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
    const dim3 grid((n + GGML_CUDA_MMV_Y - 1) / GGML_CUDA_MMV_Y, 1, m * topk);
    const dim3 threads(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
    moe_vec_iqk<scalar_t, block_q_t, row_meta, 4, dot>
        <<<grid, threads, 0, stream>>>(w, q, y, ids, topk, k, n, stride, expert_lo, expert_hi);
  }
};

}  // namespace gguf
}  // namespace sglang
