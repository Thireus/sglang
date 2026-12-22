// SPDX-License-Identifier: MIT
//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// Q2_0 (42) and PQ2_0 (142) for the GGUF matmul kernels: blocks of 64 or 128 values, a half scale d
// and two bits a value, four consecutive values a byte, the first in the low bits; the weight is
// (q - 1) * d (ik_llama.cpp ggml-common.h block_q2_0 and block_pq2_0, ggml-quants.c
// dequantize_row_q2_0 and dequantize_row_pq2_0). The GGUF loader also stores Q1_0_G128, PTQ1_0 and
// the 8-row repacks of all four in these rows where a row has more than one scale
// (gguf_ik/ternary.py), so the kernels serve them too.
//
// The kernels step through a row 256 values at a time and take a step in quarters of 64 values. A
// step is 72 bytes (Q2_0: four blocks of 18) or 68 (PQ2_0: two blocks of 34), so it starts on 4
// bytes when the row does, and the 16 bytes of codes of a quarter start on 4 bytes or 2 bytes
// behind them: five aligned 32-bit words of the step hold them. No word behind the step is read.
#pragma once

#include "ggml-common.h"
#include <cstdint>

#define GGML_TYPE_Q2_0_ID 42
#define GGML_TYPE_PQ2_0_ID 142

namespace sglang {
namespace gguf {

template <int kValues>
struct block_q2 {
  half d;
  uint8_t qs[kValues / 4];
};
static_assert(sizeof(block_q2<64>) == 18 && sizeof(block_q2<128>) == 34, "wrong q2_0 block size/padding");

// The blocks of a step of 256 values.
template <int kValues>
struct block_q2_step {
  block_q2<kValues> b[256 / kValues];
};
static_assert(sizeof(block_q2_step<64>) == 72 && sizeof(block_q2_step<128>) == 68, "wrong q2_0 step size/padding");

inline constexpr int kQ2RowMeta = 0;
inline constexpr int kQ2Alignment = 4;

// Quarter q (0...3) of a step.
template <int kValues>
struct Q2Quarter {
  // the first of the five words that hold its codes
  static __device__ __forceinline__ const uint32_t* words(const void* step, const int q) {
    return (const uint32_t*)step + (kValues == 64 ? (9 * q) >> 1 : 4 * q);
  }

  // whether its codes start with the second word, else in the upper half of the first
  static __device__ __forceinline__ bool aligned(const int q) {
    return kValues == 64 ? (q & 1) != 0 : q >= 2;
  }

  // its word j of codes (values 16 j ... 16 j + 15), from words j and j + 1 of the five
  static __device__ __forceinline__ uint32_t codes(const uint32_t wj, const uint32_t wj1, const int q) {
    return __byte_perm(wj, wj1, aligned(q) ? 0x7654 : 0x5432);
  }

  // the scale of its block; w0: the first of its five words, which holds the scale of a block that
  // starts with this quarter (every quarter of Q2_0): right in front of the codes
  static __device__ __forceinline__ float scale(const void* step, const uint32_t w0, const int q) {
    if constexpr (kValues == 64) {
      return __half2float(__ushort_as_half(static_cast<unsigned short>(w0 >> (aligned(q) ? 16 : 0))));
    } else {
      return __half2float(((const block_q2_step<kValues>*)step)->b[q / 2].d);
    }
  }
};

// The 16 values of a word of codes as int8, four a word, in order: a byte permute whose selector is
// the codes themselves looks four of them up in {-1, 0, 1, 2} (ik_llama.cpp vecdotq.cuh
// vec_dot_q2_0_q8_1): first the values at even places, then those at odd places, then both woven
// back into order.
static __device__ __forceinline__ void q2_values(const uint32_t codes, int* v) {
  constexpr unsigned int kValueOf = 0x020100FF;
  const uint32_t even = codes & 0x33333333;
  const uint32_t odd = (codes >> 2) & 0x33333333;
  const uint32_t e0 = __byte_perm(kValueOf, kValueOf, even);
  const uint32_t o0 = __byte_perm(kValueOf, kValueOf, odd);
  const uint32_t e1 = __byte_perm(kValueOf, kValueOf, even >> 16);
  const uint32_t o1 = __byte_perm(kValueOf, kValueOf, odd >> 16);
  v[0] = static_cast<int>(__byte_perm(e0, o0, 0x5140));
  v[1] = static_cast<int>(__byte_perm(e0, o0, 0x7362));
  v[2] = static_cast<int>(__byte_perm(e1, o1, 0x5140));
  v[3] = static_cast<int>(__byte_perm(e1, o1, 0x7362));
}

}  // namespace gguf
}  // namespace sglang
