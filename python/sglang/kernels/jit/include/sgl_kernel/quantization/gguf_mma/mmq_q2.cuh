// SPDX-License-Identifier: MIT
//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// Q2_0 (42) and PQ2_0 (142) in the table of the GGUF int8 tensor-core kernels (mmq_id.cuh): the tile
// loader; the product is the one of the types with a scale a 32 values. ik_llama.cpp's loaders
// (ggml/src/ggml-cuda/mmq.cuh load_tiles_q2_0 and load_tiles_pq2_0) write the same tile.
#pragma once

#include <sgl_kernel/quantization/gguf/q2_codes.cuh>
#include <sgl_kernel/quantization/gguf_mma/mmq_format.cuh>

#include <cstdint>

namespace sglang {
namespace gguf_mma {

// A thread takes a quarter of a row's step, 64 values, whose scale goes to the two runs of 32
// values it covers.
template <int kValues, int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void
load_tiles_q2(const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  using Quarter = gguf::Q2Quarter<kValues>;
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int q = threadIdx.x / 8;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += 8 * kWarps) {
    int i = i0 + 8 * threadIdx.y + threadIdx.x % 8;

    if (need_check) {
      i = min(i, i_max);
    }

    const void* step = (const gguf::block_q2_step<kValues>*)(x + (int64_t)i * stride) + kbx0;
    const uint32_t* w = Quarter::words(step, q);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int v[4];
      gguf::q2_values(Quarter::codes(w[j], w[j + 1], q), v);
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        x_qs[i * kTileXK_Q8_0 + 16 * q + 4 * j + l] = v[l];
      }
    }
    const float d = Quarter::scale(step, w[0], q);
    x_df[i * kTileXK_Q8_0 + 2 * q + 0] = d;
    x_df[i * kTileXK_Q8_0 + 2 * q + 1] = d;
  }
}

template <int kValues>
struct MmqTraitsQ2 : MmqScale32<gguf::block_q2_step<kValues>, gguf::kQ2RowMeta, gguf::kQ2Alignment> {
  template <int mmq_y, bool need_check, int kWarps = kNWarps>
  static __device__ __forceinline__ void load(const char* x, int* t, int kb, int i_max, int stride) {
    load_tiles_q2<kValues, mmq_y, need_check, kWarps>(x, t, kb, i_max, stride);
  }
};

template <>
struct MmqTraits<GGML_TYPE_Q2_0_ID> : MmqTraitsQ2<64> {};
template <>
struct MmqTraits<GGML_TYPE_PQ2_0_ID> : MmqTraitsQ2<128> {};

}  // namespace gguf_mma
}  // namespace sglang
