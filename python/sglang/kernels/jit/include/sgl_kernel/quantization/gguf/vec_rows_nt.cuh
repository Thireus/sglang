// SPDX-License-Identifier: MIT
//
// The dense GGUF vector kernel (vec_rows.cuh) for ik_llama.cpp's nibble trellis types IQ4_NT
// (171) and IQ3_NT (172): vec_rows_iqk with the rows and the dot product of moe_vec_nt.cuh. The
// two forms are vec_rows_iqk's: with one warp a row a row's result is what the MoE vector kernel
// writes for it (the same calls in the same order, the exact columns on the warp's first four
// threads, the same warp sum); with several warps a row the first warp adds the exact columns.
// Included by vec_rows.cuh, after the kernels of the other types.
#pragma once

#include "moe_vec_nt.cuh"
#include <cstdint>

namespace sglang {
namespace gguf {

template <typename scalar_t, int kCodeBytes, int kN, bool kOneWarp>
static __global__ void vec_rows_nt(
    const void* __restrict__ vx,
    const void* __restrict__ vy,
    scalar_t* __restrict__ dst,
    const int ncols,
    const int nrows,
    const int token_stride) {
  constexpr int qi = QK_K / 8;  // 32 four-value words per 256 values
  constexpr int vdr = 4;
  const int row = blockIdx.x * blockDim.z + threadIdx.z;
  const bool live = row < nrows;
  if (kOneWarp && !live) {
    return;
  }
  const int warps = kOneWarp ? 1 : blockDim.y;
  const int tid = kOneWarp ? threadIdx.x : threadIdx.y * WARP_SIZE + threadIdx.x;
  const int blocks_per_row = live ? ncols / QK_K : 0;
  const int blocks_per_iter = vdr * warps * WARP_SIZE / qi;
  const void* x = (const char*)vx + (int64_t)row * nt::row_bytes<kCodeBytes>(ncols);
  const int iqs = vdr * (tid % (qi / vdr));

  float tmp[kN];
#pragma unroll
  for (int r = 0; r < kN; ++r) {
    tmp[r] = 0.0f;
  }
  for (int i = tid / (qi / vdr); i < blocks_per_row; i += blocks_per_iter) {
#pragma unroll
    for (int r = 0; r < kN; ++r) {
      const block_q8_1* y = (const block_q8_1*)(((const int*)vy) + (int64_t)r * token_stride);
      vec_dot_nt_q8_1<kCodeBytes>(x, ncols, &y[i * (QK_K / QK8_1)], i, iqs, &tmp[r]);
    }
  }
  if (live) {
#pragma unroll
    for (int r = 0; r < kN; ++r) {
      const block_q8_1* y = (const block_q8_1*)(((const int*)vy) + (int64_t)r * token_stride);
      vec_exact_nt_q8_1<kCodeBytes>(x, ncols, y, tid, &tmp[r]);
    }
  }
  vec_rows_store<scalar_t, kN, kOneWarp>(tmp, dst, nrows, row, live);
}

// The row of VecRowsFormat for the type of kCodeBytes code bytes a block of 128 values.
template <int kCodeBytes>
struct VecRowsNtFormat : MoeVecNtFormat<kCodeBytes> {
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
      vec_rows_nt<scalar_t, kCodeBytes, kN, true><<<grid, threads, 0, stream>>>(w, q, y, k, n, stride);
    } else if constexpr (kN <= kVecRowsMaxWarpedRows) {
      vec_rows_nt<scalar_t, kCodeBytes, kN, false><<<grid, threads, 0, stream>>>(w, q, y, k, n, stride);
    }
  }
};

}  // namespace gguf
}  // namespace sglang
