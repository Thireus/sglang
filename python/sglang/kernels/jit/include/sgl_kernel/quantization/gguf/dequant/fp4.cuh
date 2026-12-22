// SPDX-License-Identifier: MIT
//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// The FP4 types of GGUF files, after ik_llama.cpp's CPU dequantisers (iqk/iqk_quantize.cpp,
// ggml-impl.h, ik_llama.cpp 789e8921):
//   MXFP4     39  blocks of 32 values in 17 bytes: an E8M0 exponent e, then 16 bytes of nibbles,
//                 value j in the low nibble of byte j and value j + 16 in the high one;
//                 value = ggml_e8m0_to_fp32_half(e) * kvalues_mxfp4[nibble]
//   NVFP4_KS 168  a float row scale, then blocks of 64 values in 36 bytes: four UE4M3 scale bytes
//                 (one for 16 values), then 32 bytes of nibbles; within 16 values, byte 8 s + j
//                 holds value j (low nibble) and value j + 8 (high nibble);
//                 value = (row_scale * 0.5f * ue4m3(byte)) * kvalues_mxfp4[nibble]
// kvalues_mxfp4 is twice the E2M1 table, which the half of the E8M0 / UE4M3 scale makes up for.
// Every value is fp32 products of exact operands in ik's order, written with __fmul_rn so that
// no contraction or reordering can change a bit. ik's E8M0 reads 255 as 2^127 (no NaN) and its
// UE4M3 ignores bit 7 (0x7f is 480): both are kept, so every byte string reads as on ik's CPU.
#pragma once

#include "common.cuh"

namespace sglang {
namespace gguf {
namespace dequant {

// kvalues_mxfp4 (ggml-common.h)
__device__ __forceinline__ float kvalue_mxfp4(uint32_t q) {
  constexpr uint64_t kMag = 0x0c08060403020100ull;  // 0 1 2 3 4 6 8 12
  const int m = static_cast<int>((kMag >> (8 * (q & 7))) & 0xff);
  return static_cast<float>((q & 8) ? -m : m);  // an int, as ik's table: index 8 is +0
}

// ggml_e8m0_to_fp32_half: 2^(e - 128); e = 0 and 1 are the subnormals 2^-129 and 2^-128.
__device__ __forceinline__ float e8m0_half(uint32_t e) {
  return __uint_as_float(e >= 2 ? (e - 1) << 23 : (e == 1 ? 0x00400000u : 0x00200000u));
}

// ggml_ue4m3_to_fp32: bits 3-6 the exponent (bias 7), bits 0-2 the mantissa, bit 7 unused.
__device__ __forceinline__ float ue4m3(uint32_t x) {
  const uint32_t e = (x >> 3) & 0xf;
  const uint32_t m = x & 0x7;
  return e == 0 ? __fmul_rn(static_cast<float>(m), 1.0f / 512) : __uint_as_float((e + 120) << 23 | m << 20);
}

template <>
struct Format<39> {
  static constexpr int kBlock = 32;
  static constexpr int kBlockBytes = 17;
  static constexpr int kRowMeta = 0;

  __device__ static __forceinline__ void unit(const uint8_t*, const uint8_t* blk, int u, float* v) {
    const float d = e8m0_half(blk[0]);
    const uint8_t* qs = blk + 1;
#pragma unroll
    for (int i = 0; i < kUnit; ++i) {
      const int p = kUnit * u + i;
      const uint32_t q = p < 16 ? (qs[p] & 0xf) : (qs[p - 16] >> 4);
      v[i] = __fmul_rn(d, kvalue_mxfp4(q));
    }
  }
};

template <>
struct Format<168> {
  static constexpr int kBlock = 64;
  static constexpr int kBlockBytes = 36;
  static constexpr int kRowMeta = 4;

  __device__ static __forceinline__ void unit(const uint8_t* row, const uint8_t* blk, int u, float* v) {
    const int s = u >> 1;  // 16 values a scale, 8 a unit
    const float d = __fmul_rn(__fmul_rn(load_f32(row), 0.5f), ue4m3(blk[s]));
    const uint8_t* qs = blk + 4 + 8 * s;
    const int shift = (u & 1) ? 4 : 0;  // the second unit of a scale: the high nibbles
#pragma unroll
    for (int i = 0; i < kUnit; ++i) {
      v[i] = __fmul_rn(d, kvalue_mxfp4((qs[i] >> shift) & 0xf));
    }
  }
};

}  // namespace dequant
}  // namespace gguf
}  // namespace sglang
