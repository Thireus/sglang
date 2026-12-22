// SPDX-License-Identifier: MIT
//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// The FP4 types MXFP4 (39) and NVFP4_KS (168) in the int8 tensor-core (MMQ) kernels: their tile
// loaders and their rows of the traits table (mmq_id.cuh), from which the 16-route, wide, staged
// and dense kernels are built. After ik_llama.cpp's load_tiles_mxfp4 (ggml-cuda/mmq_id_common.cuh)
// and load_tiles_nvfp4_ks (template-instances/mmq-instance-nvfp4_ks_id.cu):
//   - MXFP4 has one scale a 32 values: the Q8_0 tile and its m16n8k32 products;
//   - NVFP4_KS has one a 16 values: the block-16 tile and its m16n8k16 products, exact for any two
//     scales. ik re-rounds two scales into one int8 tile for wide batches (load_tiles_nvfp4_ks_q8):
//     that changes the weights and is not ported.
// For the modules of these types (behind the kernels' own sources).
#pragma once

#include <sgl_kernel/quantization/gguf/fp4_codes.cuh>
#include <sgl_kernel/quantization/gguf_mma/mmq_format.cuh>

#include <cstdint>

namespace sglang {
namespace gguf_mma {

// A thread takes one block of 32 values of a row.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_mxfp4(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kqsx = threadIdx.x / 4;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += 4 * kWarps) {
    int i = i0 + 4 * threadIdx.y + threadIdx.x % 4;

    if (need_check) {
      i = min(i, i_max);
    }

    const char* step = x + (int64_t)i * stride + MXFP4_ROW_META + (int64_t)kbx0 * sizeof(block_mxfp4_x8);
    uint32_t q4[4];
    mxfp4_code_words(step, kqsx, q4);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int2 v = fp4_int8_values(q4[j]);
      x_qs[i * kTileXK_Q8_0 + 8 * kqsx + j + 0] = v.x;
      x_qs[i * kTileXK_Q8_0 + 8 * kqsx + j + 4] = v.y;
    }
    x_df[i * kTileXK_Q8_0 + kqsx] = fp4_e8m0_half(((const uint8_t*)step)[17 * kqsx]);
  }
}

// A thread takes 32 values of a row, two scales.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_nvfp4_ks(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  constexpr int qstep = 8;
  const int kqsx = threadIdx.x % qstep;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * kWarpSize / qstep) {
    int i = i0 + threadIdx.y * (kWarpSize / qstep) + threadIdx.x / qstep;

    if (need_check) {
      i = min(i, i_max);
    }

    const float* dptr = (const float*)(x + (int64_t)i * stride);
    const block_nvfp4* bxi = ((const block_nvfp4_x4*)(dptr + 1) + kbx0)->b + kqsx / 2;
    const int half = kqsx % 2;

#pragma unroll
    for (int l = 0; l < 2; ++l) {
      const int2 v1 = fp4_int8_values(bxi->qs[4 * half + 2 * l + 0]);
      const int2 v2 = fp4_int8_values(bxi->qs[4 * half + 2 * l + 1]);
      x_qs[i * kTileXK_Q3_K + 8 * kqsx + 4 * l + 0] = v1.x;
      x_qs[i * kTileXK_Q3_K + 8 * kqsx + 4 * l + 1] = v2.x;
      x_qs[i * kTileXK_Q3_K + 8 * kqsx + 4 * l + 2] = v1.y;
      x_qs[i * kTileXK_Q3_K + 8 * kqsx + 4 * l + 3] = v2.y;
    }

    const float d = dptr[0] * 0.5f;
    const uint32_t scales = bxi->d >> (16 * half);
    x_df[i * kTileXK_Q3_K + 2 * kqsx + 0] = d * fp4_ue4m3(scales);
    x_df[i * kTileXK_Q3_K + 2 * kqsx + 1] = d * fp4_ue4m3(scales >> 8);
  }
}

template <>
struct MmqTraits<GGML_TYPE_MXFP4_ID> : MmqScale32<block_mxfp4_x8, MXFP4_ROW_META, MXFP4_ALIGNMENT> {
  template <int mmq_y, bool need_check, int kWarps = kNWarps>
  static __device__ __forceinline__ void load(const char* x, int* t, int kb, int i_max, int stride) {
    load_tiles_mxfp4<mmq_y, need_check, kWarps>(x, t, kb, i_max, stride);
  }
};

template <>
struct MmqTraits<GGML_TYPE_NVFP4_KS_ID> : MmqScale16<block_nvfp4_x4, NVFP4_KS_ROW_META, NVFP4_KS_ALIGNMENT> {
  template <int mmq_y, bool need_check, int kWarps = kNWarps>
  static __device__ __forceinline__ void load(const char* x, int* t, int kb, int i_max, int stride) {
    load_tiles_nvfp4_ks<mmq_y, need_check, kWarps>(x, t, kb, i_max, stride);
  }
};

}  // namespace gguf_mma
}  // namespace sglang
