// SPDX-License-Identifier: MIT
//
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// The packed rows of the two 16-row types of ik_llama.cpp that are quantisers of their own,
// IQ3_KS_R16 (346) and Q8_K_R16 (397), as the GGUF loader writes them: ik stores sixteen rows
// together, the loader regroups them into one row after the other without changing a bit's
// meaning (gguf_ik/rowgroups.py). dequant/r16.cuh reads the same rows.
//   Q8_K_R16: blocks of 256 values in 260 bytes, a float d and 256 unsigned codes u; the weight
//     is d * (u - 128). ik computes d * u - 128 d in one fused multiply-add: the same number
//     rounded once, so the int8 code u - 128 (the byte with its top bit flipped) times d is
//     ik's weight, but for the sign of the zero at u = 128. No CUDA kernel in ik.
//   IQ3_KS_R16: a float row scale, then IQ3_KS's blocks of 256 values (102 bytes): IQ3_KS with a
//     float in place of the half. A row of an odd number of blocks is 2 bytes more than a
//     multiple of 4, so a row starts on an even address only and its scale is read as two
//     16-bit words.
#pragma once

#include "iqk_types.cuh"
#include <cstdint>

#define GGML_TYPE_IQ3_KS_R16_ID 346
#define GGML_TYPE_Q8_K_R16_ID 397

typedef struct {
  float d;
  uint8_t qs[QK_K];
} block_q8_k_r16_row;
static_assert(sizeof(block_q8_k_r16_row) == sizeof(float) + QK_K, "wrong q8_k_r16 row block size/padding");
#define Q8_K_R16_ROW_META 0
#define Q8_K_R16_ALIGNMENT 4

#define IQ3_KS_R16_ROW_META 4
#define IQ3_KS_R16_ALIGNMENT 2

namespace sglang {
namespace gguf {

// Four of a Q8_K_R16 block's codes as int8 values (u - 128), word w of its 64.
static __device__ __forceinline__ int q8_k_r16_values(const block_q8_k_r16_row* __restrict__ b, const int w) {
  return static_cast<int>(((const uint32_t*)b->qs)[w] ^ 0x80808080u);
}

// The row scale of an IQ3_KS_R16 row, which starts on an even address.
static __device__ __forceinline__ float iq3_ks_r16_row_scale(const void* __restrict__ row) {
  const uint16_t* h = (const uint16_t*)row;
  return __uint_as_float(h[0] | (uint32_t(h[1]) << 16));
}

// The codebook of IQ3_KS's blocks (iqk_iq3nl_values) in two words: its second page is the first plus
// 4, value by value, so eight codes take four byte permutes where a table of sixteen values takes
// eight, and the page is added to the bytes (no byte carries: the values are -63 ... 51).
constexpr uint32_t kIq3nlLow = 0xF6E9D8C1u;   // -63, -40, -23, -10
constexpr uint32_t kIq3nlHigh = 0x2F1C0D01u;  // 1, 13, 28, 47

// Eight 3-bit codes, one a nibble (its top bit clear) -> their values of the first page: the low
// nibbles' in the first word, the high nibbles' in the second.
static __device__ __forceinline__ uint2 iq3_ks_r16_first_page(const uint32_t codes) {
  const uint32_t a = __byte_perm(kIq3nlLow, kIq3nlHigh, codes);
  const uint32_t b = __byte_perm(kIq3nlLow, kIq3nlHigh, codes >> 16);
  return make_uint2(__byte_perm(a, b, 0x6420), __byte_perm(a, b, 0x7531));
}

// What page bit `bit` of `pages` adds to four values.
static __device__ __forceinline__ uint32_t iq3_ks_r16_page(const uint32_t pages, const int bit) {
  return ((pages >> bit) & 1u) * 0x04040404u;
}

}  // namespace gguf
}  // namespace sglang
