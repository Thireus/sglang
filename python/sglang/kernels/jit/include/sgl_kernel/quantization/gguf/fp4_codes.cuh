// SPDX-License-Identifier: MIT
//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// The FP4 types of GGUF files as the matmul kernels read them (ik_llama.cpp 789e8921,
// ggml-common.h block_mxfp4 and block_nvfp4; ggml-impl.h, the two scale formats):
//   MXFP4     39  blocks of 32 values in 17 bytes: an E8M0 exponent, then 16 bytes of codes, value
//                 j in the low nibble of byte j and value j + 16 in the high one
//   NVFP4_KS 168  a float row scale, then blocks of 64 values in 36 bytes: four UE4M3 scales, one a
//                 16 values, then the codes, within 16 values byte j holding values j and j + 8
// A code is E2M1, read as twice its value: an int8 of at most 12. The halves of the scales make up
// for it. The kernels take steps of 256 values: eight MXFP4 blocks (136 bytes) or four NVFP4 blocks
// (144 bytes), which start on a 4-byte address in every row of whole steps. A 17-byte block does
// not, so its codes are read as the aligned words that hold them, shifted into place.
#pragma once

#include "ggml-common.h"
#include <cstdint>

#define GGML_TYPE_MXFP4_ID 39
#define GGML_TYPE_NVFP4_KS_ID 168

typedef struct {
  uint8_t e;
  uint8_t qs[16];
} block_mxfp4;
static_assert(sizeof(block_mxfp4) == 17, "wrong mxfp4 block size/padding");
typedef struct {
  block_mxfp4 b[QK_K / 32];
} block_mxfp4_x8;
static_assert(sizeof(block_mxfp4_x8) == 136, "wrong mxfp4 step size/padding");
#define MXFP4_ROW_META 0
#define MXFP4_ALIGNMENT 4

typedef struct {
  uint32_t d;      // four UE4M3 bytes, the scale of values 0..15 in the low one
  uint32_t qs[8];  // two words a scale
} block_nvfp4;
static_assert(sizeof(block_nvfp4) == 36, "wrong nvfp4 block size/padding");
typedef struct {
  block_nvfp4 b[QK_K / 64];
} block_nvfp4_x4;
static_assert(sizeof(block_nvfp4_x4) == 144, "wrong nvfp4 step size/padding");
#define NVFP4_KS_ROW_META 4
#define NVFP4_KS_ALIGNMENT 4

// The int8 values of eight codes: x the low nibbles of the four bytes, y the high ones
// (ik's get_int_from_table_16 with kvalues_mxfp4 = 0 1 2 3 4 6 8 12 and their negatives, code 8
// being 0; the table is in the instructions).
static __device__ __forceinline__ int2 fp4_int8_values(const uint32_t q4) {
  const uint32_t mask = 0x32103210 | ((q4 & 0x88888888) >> 1);
  const uint32_t lo =
      __byte_perm(__byte_perm(0x03020100, 0x0c080604, q4), __byte_perm(0xfdfeff00, 0xf4f8fafc, q4), mask);
  const uint32_t q4h = q4 >> 16;
  const uint32_t hi =
      __byte_perm(__byte_perm(0x03020100, 0x0c080604, q4h), __byte_perm(0xfdfeff00, 0xf4f8fafc, q4h), mask >> 16);
  return make_int2(__byte_perm(lo, hi, 0x6420), __byte_perm(lo, hi, 0x7531));
}

// ggml_e8m0_to_fp32_half: 2^(e - 128), the exponents 0 and 1 below the normal floats, 255 read as
// 2^127 (no NaN).
static __device__ __forceinline__ float fp4_e8m0_half(const uint32_t e) {
  return __uint_as_float(e >= 2 ? (e - 1) << 23 : 0x00200000u << e);
}

// ggml_ue4m3_to_fp32 of the low byte of x: bits 3-6 the exponent (bias 7), bits 0-2 the mantissa,
// bit 7 unused.
static __device__ __forceinline__ float fp4_ue4m3(const uint32_t x) {
  const uint32_t em = x & 0x7f;
  return em >= 8 ? __uint_as_float((em << 20) + (120u << 23)) : static_cast<float>(static_cast<int>(em)) * (1.0f / 512);
}

// The four code words of MXFP4 block b (0..7) of the step at `step` (on a 4-byte address). The
// codes start at byte 17 b + 1: the aligned words from there on, five of them unless the codes are
// aligned themselves (b = 3 and 7: the last block of a tensor is not read past its end).
static __device__ __forceinline__ void mxfp4_code_words(const char* __restrict__ step, const int b, uint32_t* q4) {
  const int at = 17 * b + 1;
  const uint32_t* w = (const uint32_t*)(step + (at & ~3));
  const int sh = 8 * (at & 3);
  uint32_t lo = w[0];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t hi = w[j < 3 ? j + 1 : 3 + (sh != 0)];
    q4[j] = __funnelshift_r(lo, hi, sh);
    lo = hi;
  }
}
