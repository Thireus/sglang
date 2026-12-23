// SPDX-License-Identifier: MIT
//
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// The decode of ik_llama.cpp's nibble trellis types (nt_codes.cuh) for the kernels of the cold
// tier (moe_vec_nt_fused.cuh, gguf_mma/mmq_nt_staged.cuh): the values of nt_codes.cuh's functions
// in fewer instructions. A thread of the vector kernels spends most of its time in them.
//   - The scale byte's q / 255 is computed, not looked up: no load depends on another load.
//   - A quarter's bytes are read apart from their decode (load_quarter, decode_quarter): the vector
//     kernels ask for the next ones before they work on these.
//   - The words of a type's tables stay in registers (Tables): as constants the compiler moves one
//     into a register before every table permute.
//   - IQ3_NT: the third bits of a word's symbols are spread to their nibbles together with the
//     shift to their place, of the word before only the two last symbols are made, and a table
//     index is not masked again.
// The loop of IQ3_NT's one-route kernel is 252 instructions in place of 292.
// JIT-only: the AOT build does not include this file.
#pragma once

#include "nt_codes.cuh"
#include <cstdint>

namespace sglang {
namespace gguf {
namespace nt {

// q255[q] of nt_codes.cuh, (float)(q / 255.0): the product with the rounded inverse and one
// correction step give the correctly rounded quotient for every byte q.
static __device__ __forceinline__ float q255_of(const uint32_t q) {
  constexpr float inverse = 1.0f / 255.0f;
  const float f = static_cast<float>(q);
  const float r = __fmul_rn(f, inverse);
  return __fmaf_rn(__fmaf_rn(-r, 255.0f, f), inverse, r);
}

// Ask the second-level cache for the 64 bytes of memory at p. No value depends on it.
static __device__ __forceinline__ void prefetch_l2(const void* p) {
  asm volatile("prefetch.global.L2 [%0];" : : "l"(p));
}

// The tables of the type of kCodeBytes code bytes a block (nt_codes.cuh SGLANG_NT4_TABLES and
// SGLANG_NT3_TABLES: the entries plus 32 each, eight bytes a table) as run-time values. `zero` is
// a value the compiler does not know to be 0.
template <int kCodeBytes>
struct Tables {
  uint32_t t[4][2];

  __device__ __forceinline__ explicit Tables(const uint32_t zero) {
    constexpr uint32_t k4[4][2] = {
        {0x131e2722u, 0x2d3f0119u}, {0x1322193fu, 0x2d011e27u}, {0x01131922u, 0x2d271e3fu}, {0x3f22272du, 0x0113191eu}};
    constexpr uint32_t k3[4][2] = {
        {0x192e2712u, 0x1e013f22u}, {0x1e012719u, 0x3f2e1222u}, {0x1e272e22u, 0x3f191201u}, {0x3f2e271eu, 0x12192201u}};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        t[i][j] = (kCodeBytes == 64 ? k4[i][j] : k3[i][j]) + zero;
      }
    }
  }

  // The sum of the four tables' entries at the four low nibbles of i0 .. i3, a byte each. IQ3_NT's
  // indices are below 8, IQ4_NT's need not be.
  __device__ __forceinline__ uint32_t
  sum(const uint32_t i0, const uint32_t i1, const uint32_t i2, const uint32_t i3) const {
    return entry(0, i0) + entry(1, i1) + entry(2, i2) + entry(3, i3);
  }

  __device__ __forceinline__ uint32_t entry(const int table, const uint32_t index) const {
    if constexpr (kCodeBytes == 64) {
      return __byte_perm(t[table][0], t[table][1], index);
    } else {
      // __byte_perm masks its index to 3 bits a nibble with an instruction of its own; the bare
      // permute reads the low 16 bits, whose fourth bits are 0 here
      uint32_t r;
      asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(t[table][0]), "r"(t[table][1]), "r"(index));
      return r;
    }
  }
};

// labels4 (nt_codes.cuh) on tables in registers.
static __device__ __forceinline__ void
decode4(const Tables<64>& tables, const uint32_t prev, const uint32_t cur, uint32_t& even, uint32_t& odd) {
  const uint32_t z1 = __funnelshift_r(prev, cur, 28);
  const uint32_t z2 = __funnelshift_r(prev, cur, 24);
  const uint32_t z3 = __funnelshift_r(prev, cur, 20);
  const uint32_t s03 = nibble_add(cur, z3);
  const uint32_t i0 = (cur & 0x77777777u) + (z2 & 0x77777777u);
  const uint32_t i2 = nibble_add(s03, z1) >> 1;
  const uint32_t i3 = nibble_add(s03, z2) >> 1;
  const uint32_t lo = tables.sum(i0, s03, i2, i3);
  const uint32_t hi = tables.sum(i0 >> 16, s03 >> 16, i2 >> 16, i3 >> 16);
  even = __byte_perm(lo, hi, 0x6420) ^ 0x80808080u;
  odd = __byte_perm(lo, hi, 0x7531) ^ 0x80808080u;
}

// labels3 (nt_codes.cuh) on tables in registers.
static __device__ __forceinline__ void decode3(
    const Tables<48>& tables,
    const uint32_t s0,
    const uint32_t s1,
    const uint32_t s2,
    const uint32_t s3,
    const uint32_t s4,
    uint32_t& lo,
    uint32_t& hi) {
  const uint32_t a = add3(s0, s4);
  const uint32_t b = add3(s1, s2);
  const uint32_t i1 = add3(a, s3);
  const uint32_t i2 = add3(i1, s1);
  const uint32_t i0 = add3(a, b);
  const uint32_t i3 = add3(i1, b);
  lo = tables.sum(i0, i1, i2, i3) ^ 0x80808080u;
  hi = tables.sum(i0 >> 16, i1 >> 16, i2 >> 16, i3 >> 16) ^ 0x80808080u;
}

// IQ3_NT: the 8 symbols of one parity of low-plane word number m of a thread's two (w: the word
// for the even stream positions, the word shifted right by 2 for the odd ones), a nibble each; h:
// the 16 high-plane bits of the two words' symbols of that parity.
template <int m>
static __device__ __forceinline__ uint32_t symbols3(const uint32_t w, const uint32_t h) {
  static_assert(m == 0 || m == 1, "a thread takes two words");
  // bits 0 .. 3 and 4 .. 7 of byte m of h to bits 2 .. 5 and 18 .. 21, then two bits a byte, then
  // bit 2 of every nibble
  uint32_t x = m == 0 ? ((h << 2) | (h << 14)) & 0x003C003Cu : ((h >> 6) | (h << 6)) & 0x003C003Cu;
  x = (x | (x << 6)) & 0x0C0C0C0Cu;
  x = (x | (x << 3)) & 0x44444444u;
  return (w & 0x33333333u) | x;
}

// IQ3_NT: of the 8 symbols of one parity of the word before a thread's first, the last two (the
// nibbles 6 and 7; the others are 0): w as symbols3's, h: the byte with their third bits.
static __device__ __forceinline__ uint32_t symbols3_last(const uint32_t w, const uint32_t h) {
  return (w & 0x33000000u) | ((h << 20) & 0x04000000u) | ((h << 23) & 0x40000000u);
}

// The packed bytes of the 32 values a thread takes of a block, read but not decoded: a loop can ask
// for the next ones before it works on these.
template <int kCodeBytes>
struct Quarter;

// IQ4_NT: the word before and the quarter's four code words.
template <>
struct Quarter<64> {
  uint32_t w[5];
};

// IQ3_NT: the word of the low plane before and the quarter's two, the high-plane bytes of the
// symbols before the quarter and of its own, by parity.
template <>
struct Quarter<48> {
  uint32_t w[3];
  uint32_t before[2];
  uint32_t high[2];
};

// Read quarter `quarter` of a block. low: its first code word of the quarter (the word before it is
// the one before in the row's stream); high: IQ3_NT's 16 high-plane bytes of the block (the 9 bytes
// before them are read too). first: the block is the row's first one, whose stream starts from the
// state in the word before `low`.
template <int kCodeBytes>
static __device__ __forceinline__ Quarter<kCodeBytes>
load_quarter(const uint32_t* __restrict__ low, const uint8_t* __restrict__ high, const int quarter, const bool first) {
  Quarter<kCodeBytes> q;
  if constexpr (kCodeBytes == 64) {
#pragma unroll
    for (int m = 0; m < 5; ++m) {
      q.w[m] = low[m - 1];
    }
  } else {
    static_assert(kCodeBytes == 48, "IQ4_NT has 64 code bytes a block, IQ3_NT 48");
#pragma unroll
    for (int m = 0; m < 3; ++m) {
      q.w[m] = low[m - 1];
    }
    // the block's own bytes, or for its first quarter the last ones of the block before (each parity
    // has 8 bytes of a block)
    const int w0 = 2 * quarter;
    q.before[0] = high[w0 ? w0 - 1 : -9];
    q.before[1] = high[w0 ? w0 + 7 : -1];
    if (first && w0 == 0) {
      const uint32_t state = q.w[0] >> 16;  // the start state (nt_codes.cuh), zeros for a whole row
      q.before[0] = (state & 3u) << 6;
      q.before[1] = (state & 0xcu) << 4;
    }
    q.high[0] = *(const uint16_t*)(high + w0);
    q.high[1] = *(const uint16_t*)(high + 8 + w0);
  }
  return q;
}

// labels3_quarter / labels4_quarter (nt_codes.cuh): the int8 values of a quarter. even[m]: columns
// 16 * quarter + 4 * m .. + 3 of the block, odd[m]: the columns 64 further.
template <int kCodeBytes>
static __device__ __forceinline__ void
decode_quarter(const Tables<kCodeBytes>& tables, const Quarter<kCodeBytes>& q, uint32_t* even, uint32_t* odd) {
  if constexpr (kCodeBytes == 64) {
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      decode4(tables, q.w[m], q.w[m + 1], even[m], odd[m]);
    }
  } else {
    uint32_t p0 = symbols3_last(q.w[0], q.before[0]);
    uint32_t p1 = symbols3_last(q.w[0] >> 2, q.before[1]);
    const uint32_t s[2][2] = {
        {symbols3<0>(q.w[1], q.high[0]), symbols3<0>(q.w[1] >> 2, q.high[1])},
        {symbols3<1>(q.w[2], q.high[0]), symbols3<1>(q.w[2] >> 2, q.high[1])}};
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const uint32_t s0 = s[m][0], s1 = s[m][1];
      const uint32_t q0 = __funnelshift_r(p0, s0, 28), r0 = __funnelshift_r(p0, s0, 24);
      const uint32_t q1 = __funnelshift_r(p1, s1, 28), r1 = __funnelshift_r(p1, s1, 24);
      decode3(tables, s0, q1, q0, r1, r0, even[2 * m], even[2 * m + 1]);
      decode3(tables, s1, s0, q1, q0, r1, odd[2 * m], odd[2 * m + 1]);
      p0 = s0;
      p1 = s1;
    }
  }
}

}  // namespace nt
}  // namespace gguf
}  // namespace sglang
