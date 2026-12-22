// SPDX-License-Identifier: MIT
//
// The int8 values of IQ5_K, IQ5_KS and IQ6_K computed from their codes: what iqk_iq5nl_values and
// iqk_iq6nl_values (iqk_types.cuh) hold, without a load. A lookup is a byte load from global
// memory a value, 64 a thread and tile in the MMQ kernels, where the other types' tables fit two
// or four registers.
//
// Both tables are a cubic of the code rounded to the nearest integer (IQ6_K's by definition; one
// goes through the 32 values of IQ5's too), and their second half is the first plus a constant.
// The cubic is evaluated in fp16, two codes an instruction:
//   x = code - center                 (exact)
//   v = ((a x + b) x + c) x + d       (three fused multiply-adds, each rounded to fp16)
// d is an integer plus 1536: an fp16 between 1024 and 2048 is an integer, so the last multiply-add
// rounds to the nearest one, and the low byte of its bits is the int8 value. The constant of the
// second half is added to d as an integer. a, b and c were searched among the fp16 numbers for
// equality with the table at every code; of those, the ones that keep the sum farthest from a tie.
// The equality is exact, not an approximation: test_gguf_value_cubic.py compares every entry.
#pragma once

#include "iqk_types.cuh"
#include <cstdint>
#include <cuda_fp16.h>

namespace sglang {

// Four codes, one a byte, and the table half (0 or 1) -> four int8 values in one word, the first
// in the low byte. The constants are the bits of an fp16, the high byte of kD 0x66.
template <uint32_t kMinus, uint32_t kA, uint32_t kB, uint32_t kC, uint32_t kD, uint32_t kHalf>
static __device__ __forceinline__ int iqk_cubic_values(const uint32_t codes, const uint32_t half) {
  static_assert(kD >> 8 == 0x66 && (kD + kHalf) >> 8 == 0x66, "the codes are read under d's high byte");
  constexpr uint32_t kBoth = 0x00010001u;  // one constant in both halves of a word
  const uint32_t minus = kMinus * kBoth, a = kA * kBoth, b = kB * kBoth, c = kC * kBoth;
  const uint32_t d = kD * kBoth + half * (kHalf * kBoth);
  uint32_t v[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    // a code under the high byte of d, 0x66, reads 1536 + code in fp16; minus is -(1536 + center)
    const uint32_t y = __byte_perm(codes, d, k == 0 ? 0x5150 : 0x5352);
    const __half2 x = __hadd2(*(const __half2*)&y, *(const __half2*)&minus);
    __half2 s = __hfma2(*(const __half2*)&a, x, *(const __half2*)&b);
    s = __hfma2(s, x, *(const __half2*)&c);
    s = __hfma2(s, x, *(const __half2*)&d);
    v[k] = *(const uint32_t*)&s;
  }
  return __byte_perm(v[0], v[1], 0x6420);
}

// The eight values a word q of 4-bit codes holds: .x those of the low nibbles, .y those of the high
// ones. h: the word of the codes' higher bits, for byte j of q in byte j of h. half_lo, half_hi:
// the table half (the offset bit) of each four.

// IQ5_K and IQ5_KS: bit 0 of h's bytes is the fifth bit of the low nibbles' codes, bit 1 of the
// high ones'. center 17, a = 0.0095367431640625, b = 0.047821044921875, c = 5.75390625, d = 5.
static __device__ __forceinline__ int2
iqk_iq5_values(const uint32_t q, const uint32_t h, const uint32_t half_lo, const uint32_t half_hi) {
  const uint32_t lo = (q & 0x0f0f0f0fu) | ((h << 4) & 0x10101010u);
  const uint32_t hi = ((q >> 4) & 0x0f0f0f0fu) | ((h << 3) & 0x10101010u);
  return make_int2(
      iqk_cubic_values<0xe611, 0x20e2, 0x2a1f, 0x45c1, 0x6605, 2>(lo, half_lo),
      iqk_cubic_values<0xe611, 0x20e2, 0x2a1f, 0x45c1, 0x6605, 2>(hi, half_hi));
}

// IQ6_K: bits 0 and 1 of h's bytes are the two high bits of the low nibbles' codes, bits 2 and 3 of
// the high ones'. center 55, a = 0.0012073516845703125, b = 0.0860595703125, c = 4.79296875, d = 77.
static __device__ __forceinline__ int2
iqk_iq6_values(const uint32_t q, const uint32_t h, const uint32_t half_lo, const uint32_t half_hi) {
  const uint32_t lo = (q & 0x0f0f0f0fu) | ((h << 4) & 0x30303030u);
  const uint32_t hi = ((q >> 4) & 0x0f0f0f0fu) | ((h << 2) & 0x30303030u);
  return make_int2(
      iqk_cubic_values<0xe637, 0x14f2, 0x2d82, 0x44cb, 0x664d, 1>(lo, half_lo),
      iqk_cubic_values<0xe637, 0x14f2, 0x2d82, 0x44cb, 0x664d, 1>(hi, half_hi));
}

}  // namespace sglang
