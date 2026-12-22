// SPDX-License-Identifier: MIT
//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// The FP8 types of GGUF files, after ik_llama.cpp's CPU dequantisers (ggml.c, ik_llama.cpp
// 789e8921: ggml_table_f8_e4m3, ggml_fp8_e4m3_ks_to_fp32_row, ggml_fp8_e4m3_b128_to_fp32_row):
//   F8_E4M3_KS   169  a 16-byte row header whose first 4 bytes are a float row scale, then one
//                     E4M3 byte a value: value = e4m3(byte) * row_scale
//   F8_E4M3_B128 170  blocks of 128 values: a float scale, then 128 E4M3 bytes:
//                     value = e4m3(byte) * scale
// The GGUF loader converts F8_E4M3 (43) with its .scale companion into F8_E4M3_KS rows, as
// ik_llama.cpp's loader does. E4M3 has bias 7, subnormals m / 512, and NaN at 0x7f and 0xff
// (which the loader refuses). F8_E4M3_KS has no block: its format decodes units of 8 bytes, so
// a row is 16 + K bytes as ggml_row_size says, for K a multiple of 8.
#pragma once

#include "common.cuh"

namespace sglang {
namespace gguf {
namespace dequant {

// ggml_table_f8_e4m3 (ggml.c) as bits: the table's NaN is C's NAN.
__device__ __forceinline__ float e4m3(uint32_t b) {
  const uint32_t e = (b >> 3) & 0xf;
  const uint32_t m = b & 0x7;
  if ((b & 0x7f) == 0x7f) return __uint_as_float(0x7fc00000u);
  const float mag = e == 0 ? __fmul_rn(static_cast<float>(m), 1.0f / 512) : __uint_as_float((e + 120) << 23 | m << 20);
  return __uint_as_float(__float_as_uint(mag) | ((b & 0x80) << 24));
}

template <>
struct Format<169> {
  static constexpr int kBlock = 8;
  static constexpr int kBlockBytes = 8;
  static constexpr int kRowMeta = 16;

  __device__ static __forceinline__ void unit(const uint8_t* row, const uint8_t* blk, int, float* v) {
    const float s = load_f32(row);
#pragma unroll
    for (int i = 0; i < kUnit; ++i) {
      v[i] = __fmul_rn(e4m3(blk[i]), s);
    }
  }
};

template <>
struct Format<170> {
  static constexpr int kBlock = 128;
  static constexpr int kBlockBytes = 132;
  static constexpr int kRowMeta = 0;

  __device__ static __forceinline__ void unit(const uint8_t*, const uint8_t* blk, int u, float* v) {
    const float s = load_f32(blk);
    const uint8_t* q = blk + 4 + kUnit * u;
#pragma unroll
    for (int i = 0; i < kUnit; ++i) {
      v[i] = __fmul_rn(e4m3(q[i]), s);
    }
  }
};

}  // namespace dequant
}  // namespace gguf
}  // namespace sglang
