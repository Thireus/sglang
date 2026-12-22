// SPDX-License-Identifier: MIT
//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// Q2_0 (42) and PQ2_0 (142) in the type table of the GGUF MoE vector kernels (moe_vec_types.cuh):
// the dot product of the single-route and the multi-route kernels, and of the dense one
// (vec_rows_q2.cuh).
#pragma once

#include "moe_vec_types.cuh"
#include "q2_codes.cuh"

namespace sglang {
namespace gguf {

// Words of four values a thread takes from a step of 256: a quarter of it. The five words of codes
// and the nine 64-bit words of its two activation blocks are fourteen loads; two threads of 32
// values each would make 28.
inline constexpr int kQ2Vdr = 8;

template <int kValues>
static __device__ __forceinline__ void vec_dot_q2_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result) {
  using Quarter = Q2Quarter<kValues>;
  const int q = iqs / kQ2Vdr;  // iqs is 0, 8, 16, 24
  const void* step = (const block_q2_step<kValues>*)vbq + kbx;
  const uint32_t* w = Quarter::words(step, q);
  const float d = Quarter::scale(step, w[0], q);

  // Two activation blocks: a half2 of scales and eight words of int8 each. A step of 256 values is
  // eight of them, 288 bytes, and the rows start on 8 bytes.
  const uint2* y = (const uint2*)(bq8_1 + 2 * q);
  uint32_t yw[18];
#pragma unroll
  for (int j = 0; j < 9; ++j) {
    const uint2 t = y[j];
    yw[2 * j + 0] = t.x;
    yw[2 * j + 1] = t.y;
  }

  int sumi[2] = {0, 0};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int v[4];
    q2_values(Quarter::codes(w[j], w[j + 1], q), v);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      sumi[j / 2] = __dp4a(v[l], static_cast<int>(yw[9 * (j / 2) + 1 + 4 * (j % 2) + l]), sumi[j / 2]);
    }
  }
  const float d0 = __half2float(__ushort_as_half(static_cast<unsigned short>(yw[0])));
  const float d1 = __half2float(__ushort_as_half(static_cast<unsigned short>(yw[9])));
  *result += d * (d0 * sumi[0] + d1 * sumi[1]);
}

template <int kValues>
struct MoeVecFormatQ2 {
  static constexpr int kBlockSize = QK_K;
  static constexpr int kWords = QK_K / 8;
  static constexpr int kVdr = kQ2Vdr;
  static constexpr int kRowMeta = kQ2RowMeta;
  static constexpr int kBlockBytes = sizeof(block_q2_step<kValues>);
  static constexpr int kAlignment = kQ2Alignment;

  static __device__ __forceinline__ void
  add(const void* __restrict__ row, const block_q8_1* __restrict__ y, const int i, const int iqs, float* tmp) {
    vec_dot_q2_q8_1<kValues>(row, y, i, iqs, tmp);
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
    moe_vec_iqk<scalar_t, block_q2_step<kValues>, kQ2RowMeta, kQ2Vdr, vec_dot_q2_q8_1<kValues>>
        <<<grid, threads, 0, stream>>>(w, q, y, ids, topk, k, n, stride, expert_lo, expert_hi);
  }
};

template <>
struct MoeVecFormat<GGML_TYPE_Q2_0_ID> : MoeVecFormatQ2<64> {};
template <>
struct MoeVecFormat<GGML_TYPE_PQ2_0_ID> : MoeVecFormatQ2<128> {};

}  // namespace gguf
}  // namespace sglang
