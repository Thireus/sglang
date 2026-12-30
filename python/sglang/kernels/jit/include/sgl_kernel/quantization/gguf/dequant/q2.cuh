// SPDX-License-Identifier: MIT
//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// Q2_0 of ik_llama.cpp, after dequantize_row_q2_0 (ggml-quants.c at 789e8921):
//   Q2_0  42  blocks of 64 in 18 bytes: half scale d, then 16 bytes of 2-bit codes q, value j in
//             bits 2 (j % 4) of byte j / 4; the weight is (q - 1) * d
// The GGUF loader also serves PQ2_0, Q1_0_G128, PTQ1_0 and their 8-row repacks as Q2_0 rows
// where their rows do not have one scale throughout (gguf_ik/ternary.py).
#pragma once

#include "common.cuh"

namespace sglang {
namespace gguf {
namespace dequant {

template <>
struct Format<42> {
  static constexpr int kBlock = 64;
  static constexpr int kBlockBytes = 18;
  static constexpr int kRowMeta = 0;

  __device__ static __forceinline__ void unit(const uint8_t*, const uint8_t* blk, int u, float* v) {
    const float d = load_f16(blk);
    const uint8_t* qs = blk + 2 + 2 * u;  // values 8 u .. 8 u + 7: two bytes
#pragma unroll
    for (int i = 0; i < kUnit; ++i) {
      const int q = (qs[i >> 2] >> (2 * (i & 3))) & 3;
      v[i] = static_cast<float>(q - 1) * d;
    }
  }
};

}  // namespace dequant
}  // namespace gguf
}  // namespace sglang
