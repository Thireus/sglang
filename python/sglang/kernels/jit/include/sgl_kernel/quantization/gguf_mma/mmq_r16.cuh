// SPDX-License-Identifier: MIT
//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// The int8 tensor-core traits (MmqTraits) of ik_llama.cpp's two 16-row types, on the rows of
// r16_types.cuh: both fill the Q8_0 tile (int8 values, a fp32 scale a 32 values). Compiled behind
// the kernel's source (kernels/ops/moe/gguf_type_headers.py).
// ik's own loader of IQ3_KS_R16 (load_tiles_iq3_ks_r16, mmq-instance-iq3_ks_r16_id.cu) reads the
// groups of sixteen rows and writes the same tile; Q8_K_R16 has no CUDA kernel in ik.
#pragma once

#include <sgl_kernel/quantization/gguf/r16_types.cuh>

#include "mmq_format.cuh"

namespace sglang {
namespace gguf_mma {

// Q8_K_R16: the block's codes as int8 values, its float scale for each of the 8 runs of 32.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_q8_k_r16(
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

    const block_q8_k_r16_row* bxi = (const block_q8_k_r16_row*)(x + (int64_t)i * stride) + kbx0;

#pragma unroll
    for (int j = 0; j < 8; ++j) {
      x_qs[i * kTileXK_Q8_0 + 8 * kqsx + j] = gguf::q8_k_r16_values(bxi, 8 * kqsx + j);
    }
    x_df[i * kTileXK_Q8_0 + kqsx] = bxi->d;
  }
}

// IQ3_KS_R16: load_tiles_iq3_ks with the float row scale.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq3_ks_r16(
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

    const char* row = x + (int64_t)i * stride;
    const float d = gguf::iq3_ks_r16_row_scale(row);
    const block_iq3_ks* bxi = (const block_iq3_ks*)(row + IQ3_KS_R16_ROW_META) + kbx0;

    int qh = mmq_get_int_b2(bxi->qh, kqsx);

    uint32_t extra32 = uint32_t(bxi->extra >> 8) * 0x01010101;

#pragma unroll
    for (int l = 0; l < qstep / 4; ++l) {
      const int ql = mmq_get_int_b2(bxi->qs, kqsx + qstep * l);
      const uint32_t val1 = ((ql >> 0) & 0x33333333) | ((qh << 2) & 0x04040404) | ((extra32 << 3) & 0x08080808) |
                            ((qh << 4) & 0x40404040) | ((extra32 << 5) & 0x80808080);
      const uint32_t val2 = ((ql >> 2) & 0x33333333) | ((qh << 1) & 0x04040404) | ((extra32 << 2) & 0x08080808) |
                            ((qh << 3) & 0x40404040) | ((extra32 << 4) & 0x80808080);
      const int2 v1 = iqk_get_int_from_table_16(val1, iqk_iq3nl_values);
      const int2 v2 = iqk_get_int_from_table_16(val2, iqk_iq3nl_values);

      extra32 >>= 4;
      qh >>= 4;

      x_qs[i * kTileXK_Q8_0 + kqsx + 32 * l + 0] = v1.x;
      x_qs[i * kTileXK_Q8_0 + kqsx + 32 * l + 8] = v2.x;
      x_qs[i * kTileXK_Q8_0 + kqsx + 32 * l + 16] = v1.y;
      x_qs[i * kTileXK_Q8_0 + kqsx + 32 * l + 24] = v2.y;
    }

    x_df[i * kTileXK_Q8_0 + kqsx] =
        d * (int(((bxi->scales[kqsx % 4] >> 4 * (kqsx / 4)) & 0xf) | (((bxi->extra >> kqsx) & 1) << 4)) - 16);
  }
}

template <>
struct MmqTraits<GGML_TYPE_Q8_K_R16_ID> : MmqScale32<block_q8_k_r16_row, Q8_K_R16_ROW_META, Q8_K_R16_ALIGNMENT> {
  template <int mmq_y, bool need_check, int kWarps = kNWarps>
  static __device__ __forceinline__ void load(const char* x, int* t, int kb, int i_max, int stride) {
    load_tiles_q8_k_r16<mmq_y, need_check, kWarps>(x, t, kb, i_max, stride);
  }
};

template <>
struct MmqTraits<GGML_TYPE_IQ3_KS_R16_ID> : MmqScale32<block_iq3_ks, IQ3_KS_R16_ROW_META, IQ3_KS_R16_ALIGNMENT> {
  template <int mmq_y, bool need_check, int kWarps = kNWarps>
  static __device__ __forceinline__ void load(const char* x, int* t, int kb, int i_max, int stride) {
    load_tiles_iq3_ks_r16<mmq_y, need_check, kWarps>(x, t, kb, i_max, stride);
  }
};

// The staged copy of an IQ3_KS_R16 tile (mmq_staged.cuh). The general MmqStage wants the blocks
// behind a float row header to be a multiple of 4 bytes, so that the header it writes in front of
// a staged block can be read as a float. IQ3_KS's blocks are 102 bytes: a staged header sits on an
// even address, and so does a row in memory, which is why the loader above reads it as two 16-bit
// words. The sizes are the general ones.
template <int kType>
struct MmqStage;

template <>
struct MmqStage<GGML_TYPE_IQ3_KS_R16_ID> {
  using Traits = MmqTraits<GGML_TYPE_IQ3_KS_R16_ID>;
  static_assert(Traits::kAlignment == 2, "the loader reads the row header as 16-bit words");
  static constexpr int kVecBytes = 16;  // kStVecBytes
  static constexpr int kMinStride = Traits::kBlockBytes + Traits::kRowMeta + 15;
  static constexpr int kRowVecs = (Traits::kBlockBytes + 14 + 15) / kVecBytes;
  static constexpr int kVecs = kMmqY * kRowVecs;
  static constexpr int kStageWords = pad_to(kMmqY * (kMinStride + 15) + 1, kVecBytes) / 4;
  static constexpr int kHdrWords = pad_to(kMmqY * Traits::kRowMeta, kVecBytes) / 4;

  static __device__ __forceinline__ int stride(const int stride_row_x) {
    return kMinStride + ((stride_row_x - kMinStride) & (kVecBytes - 1));
  }
};

}  // namespace gguf_mma
}  // namespace sglang
