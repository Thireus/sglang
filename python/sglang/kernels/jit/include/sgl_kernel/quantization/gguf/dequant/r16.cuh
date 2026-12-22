// SPDX-License-Identifier: MIT
//
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// The two 16-row types of ik_llama.cpp that are quantisers of their own, after
// dequantize_row_q8_k_r16 and dequantize_row_iq3ks_r16 (iqk/iqk_quantize.cpp at 789e8921).
// ik stores 16 rows together; the GGUF loader regroups them into one row after the other
// (gguf_ik/rowgroups.py), which is the layout read here:
//   Q8_K_R16    397  blocks of 256 in 260 bytes: float d, then 256 unsigned codes u; the
//                    weight is d * u + m with m = -128 d, one fused multiply-add (fmaf) as ik's
//                    CPU library computes it (so u = 128 gives +0.0 for any d)
//   IQ3_KS_R16  346  a float row scale d, then the blocks of 256 of IQ3_KS (102 bytes: u16
//                    extra, 4 scale bytes, 64 bytes of low bits, 32 of high bits), into which the
//                    loader moves the bits of ik's blocks of 16 rows x 32 columns: the weight is
//                    d * (ls - 16) * iq3nl[code], as IQ3_KS with a float row scale in place of
//                    a half
#pragma once

#include "../iqk_types.cuh"
#include "common.cuh"

namespace sglang {
namespace gguf {
namespace dequant {

template <>
struct Format<397> {
  static constexpr int kBlock = 256;
  static constexpr int kBlockBytes = 260;
  static constexpr int kRowMeta = 0;

  __device__ static __forceinline__ void unit(const uint8_t*, const uint8_t* blk, int u, float* v) {
    const float d = load_f32(blk);
    const float m = -128.f * d;
    const uint8_t* qs = blk + 4 + kUnit * u;
#pragma unroll
    for (int i = 0; i < kUnit; ++i) {
      v[i] = __fmaf_rn(d, static_cast<float>(qs[i]), m);
    }
  }
};

template <>
struct Format<346> {
  static constexpr int kBlock = 256;
  static constexpr int kBlockBytes = 102;
  static constexpr int kRowMeta = 4;

  __device__ static __forceinline__ void unit(const uint8_t* row, const uint8_t* blk, int u, float* v) {
    const float d = load_f32(row);
    const uint32_t extra = load_u16(blk);
    const int ib = u >> 2;  // 32 values: 0..7
    const int s = blk[2 + (ib & 3)];
    const int ls = (ib < 4 ? s & 0x0F : s >> 4) | (((extra >> ib) & 1) << 4);
    const float dl = d * static_cast<float>(ls - 16);
    const int8_t* values = iqk_iq3nl_values + (((extra >> (8 + ib)) & 1) << 3);
    const int l0 = 8 * (u & 3);
    const uint8_t* qs = blk + 6 + 32 * (ib >> 2) + l0;
    const uint8_t* qh = blk + 70 + l0;
    const int shift = 2 * (ib & 3);
#pragma unroll
    for (int i = 0; i < kUnit; ++i) {
      v[i] = dl * static_cast<float>(values[((qs[i] >> shift) & 3) | (((qh[i] >> ib) & 1) << 2)]);
    }
  }
};

}  // namespace dequant
}  // namespace gguf
}  // namespace sglang
