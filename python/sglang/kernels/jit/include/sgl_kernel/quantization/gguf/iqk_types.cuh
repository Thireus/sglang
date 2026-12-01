// SPDX-License-Identifier: MIT
//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// Block layouts, value tables and table lookups of ik_llama.cpp's IQ2_K (ggml type 137),
// IQ4_KS (144), IQ2_KS (145), IQ3_KS (156) and IQ2_KL (157), and the block layouts and value
// generator of its trellis types IQ2_KT (153), IQ3_KT (154) and IQ1_KT (158), copied from
// ik_llama.cpp 7c1deaf3:
// ggml/src/ggml-common.h (block_iq2_k, block_iq4_ks, block_iq2_ks, block_iq3_ks, block_iq2_kl,
// block_iq1_kt, block_iq2_kt, block_iq3_kt, iq2nl_values, iq3nl_values, iq4k_values, iq2kl_values),
// ggml/src/ggml-cuda/iqk_mmvq_templates.cuh (kt_dot4, kt_dot4_signed: the generator),
// ggml/src/ggml-cuda/iqk_cuda_common.h (get_int_from_table_8) and
// ggml/src/ggml-cuda/vecdotq.cuh (get_int_from_table_16).
//
// The KS / KL types carry a per-row header before the first block: IQ4_KS one float (4 bytes),
// IQ2_KS, IQ3_KS and IQ2_KL one half (2 bytes). A row of K values is therefore
// meta + K / 256 * sizeof(block) bytes (ggml_row_size), not a whole number of blocks. IQ2_K has
// no row header: its block starts with its own half scale. A trellis row starts with one float.
//
// One definition of a type's tables serves the matmul kernels (moe_vec_iqk.cuh, gguf_mma) and the
// dequantise kernel (dequant/iqk.cuh, which checks its Format sizes against the blocks here).
#pragma once

#include "ggml-common.h"

#define GGML_TYPE_IQ2_S_ID 22
#define GGML_TYPE_IQ2_K_ID 137
#define GGML_TYPE_IQ4_KS_ID 144
#define GGML_TYPE_IQ2_KS_ID 145
#define GGML_TYPE_IQ2_KT_ID 153
#define GGML_TYPE_IQ3_KT_ID 154
#define GGML_TYPE_IQ3_KS_ID 156
#define GGML_TYPE_IQ2_KL_ID 157
#define GGML_TYPE_IQ1_KT_ID 158

typedef struct {
  uint8_t scales[QK_K / 32];
  uint8_t qs[QK_K / 2];
} block_iq4_ks;
static_assert(sizeof(block_iq4_ks) == QK_K / 32 + QK_K / 2, "wrong iq4_ks block size/padding");
#define IQ4_KS_ROW_META 4

typedef struct {
  uint16_t extra;
  uint8_t scales[QK_K / 64];
  uint8_t qs[QK_K / 4];
} block_iq2_ks;
static_assert(sizeof(block_iq2_ks) == sizeof(uint16_t) + QK_K / 64 + QK_K / 4, "wrong iq2_ks block size/padding");
#define IQ2_KS_ROW_META 2

// The 32-bit fields of the kernels' loads (scales and qs as words) need the block on a 4-byte
// address: rows of whole 76-byte blocks keep it when the tensor starts on one.
typedef struct {
  half d;
  uint16_t extra;
  uint8_t scales[QK_K / 32];
  uint8_t qs[QK_K / 4];
} block_iq2_k;
static_assert(
    sizeof(block_iq2_k) == sizeof(half) + sizeof(uint16_t) + QK_K / 32 + QK_K / 4, "wrong iq2_k block size/padding");
#define IQ2_K_ROW_META 0
#define IQ2_K_ALIGNMENT 4

typedef struct {
  uint16_t extra;
  uint8_t scales[QK_K / 64];
  uint8_t qs[QK_K / 4];
  uint8_t qh[QK_K / 8];
} block_iq3_ks;
static_assert(
    sizeof(block_iq3_ks) == sizeof(uint16_t) + QK_K / 64 + QK_K / 4 + QK_K / 8, "wrong iq3_ks block size/padding");
#define IQ3_KS_ROW_META 2

typedef struct {
  uint16_t scales_h;
  uint8_t scales_l[QK_K / 64];
  uint8_t qs[QK_K / 4];
  uint8_t qh[QK_K / 16];
} block_iq2_kl;
static_assert(
    sizeof(block_iq2_kl) == sizeof(uint16_t) + QK_K / 64 + QK_K / 4 + QK_K / 16, "wrong iq2_kl block size/padding");
#define IQ2_KL_ROW_META 2

// The trellis types: a float scale a row, then blocks of whole 4-byte words. An index stands
// for a group of 8 values: 13 bits (IQ1_KT: ql, 4 bits of qh, 1 bit of sh) or 16 bits (ql).
typedef struct {
  uint8_t sh[QK_K / 32];  // 4-bit scales + 13th bits for groups of 8
  uint8_t ql[QK_K / 8];   // low 8 bits for groups of 8
  uint8_t qh[QK_K / 16];  // high 4 bits for groups of 8
} block_iq1_kt;
static_assert(sizeof(block_iq1_kt) == QK_K / 8 + QK_K / 16 + QK_K / 32, "wrong iq1_kt block size/padding");

typedef struct {
  uint8_t scales[QK_K / 64];
  uint8_t ql[QK_K / 4];
} block_iq2_kt;
static_assert(sizeof(block_iq2_kt) == QK_K / 4 + QK_K / 64, "wrong iq2_kt block size/padding");

// qh: the sign of weight w of the block is bit w / 32 of qh[w % 32].
typedef struct {
  uint8_t scales[QK_K / 64];
  uint8_t ql[QK_K / 4];
  uint8_t qh[QK_K / 8];
} block_iq3_kt;
static_assert(sizeof(block_iq3_kt) == QK_K / 4 + QK_K / 8 + QK_K / 64, "wrong iq3_kt block size/padding");
#define IQK_KT_ROW_META 4

// The lookups below read the tables as 32-bit words.
alignas(16) static const __device__ int8_t iqk_iq2nl_values[8] = {-31, -13, 1, 17, -26, -8, 6, 22};

alignas(16) static const __device__ int8_t iqk_iq3nl_values[16] = {
    -63, -40, -23, -10, 1, 13, 28, 47, -59, -36, -19, -6, 5, 17, 32, 51};

// IQ2_KL: a pair of int8 values an entry, the low byte is the first value.
alignas(16) static const __device__ uint16_t iqk_iq2kl_values[32] = {
    0xe9c1, 0x0dc1, 0xc1d8, 0xf6d8, 0x0dd8, 0x2fd8, 0xd8e9, 0xe9e9, 0x01e9, 0x0de9, 0x1ce9,
    0xc1f6, 0x01f6, 0x0df6, 0x2ff6, 0xe901, 0xf601, 0x0101, 0x0d01, 0x1c01, 0xd80d, 0xe90d,
    0xf60d, 0x010d, 0x0d0d, 0xc11c, 0xe91c, 0x011c, 0x1c1c, 0x2f1c, 0xe92f, 0x0d2f};

alignas(16) static const __device__ int8_t iqk_iq4k_values[32] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    -123, -100, -79, -61, -45, -31, -18, -6,  5, 17, 29, 42, 57, 73, 93, 117};

// 8 3-bit indices per byte pair -> 8 int8 values (iq2nl table of IQ2_KS and IQ2_K).
static __device__ __forceinline__ int2 iqk_get_int_from_table_8(const int& q4, const int8_t* values) {
  const uint32_t* values32 = (const uint32_t*)values;
  uint32_t v1 = __byte_perm(values32[0], values32[1], q4);
  uint32_t v2 = __byte_perm(values32[0], values32[1], q4 >> 16);
  return make_int2(__byte_perm(v1, v2, 0x6420), __byte_perm(v1, v2, 0x7531));
}

// 8 4-bit indices -> 8 int8 values (iq4k table of IQ4_KS, iq3nl table of IQ3_KS).
static __device__ __forceinline__ int2 iqk_get_int_from_table_16(const int& q4, const int8_t* values) {
  uint32_t v1, v2, v3, v4, mask;
  const uint32_t* values32 = (const uint32_t*)values;

  mask = (0x32103210 | ((q4 & 0x88888888) >> 1));
  v1 = __byte_perm(values32[0], values32[1], q4);
  v2 = __byte_perm(values32[2], values32[3], q4);
  v3 = __byte_perm(v1, v2, mask);
  v1 = __byte_perm(values32[0], values32[1], q4 >> 16);
  v2 = __byte_perm(values32[2], values32[3], q4 >> 16);
  v4 = __byte_perm(v1, v2, mask >> 16);

  return make_int2(__byte_perm(v3, v4, 0x6420), __byte_perm(v3, v4, 0x7531));
}

// The trellis types have no code table: a group's index (plus 4096) seeds a 32-bit generator
// and each step gives one value, the sum of the four 6-bit fields of the state minus 126
// (QuantizerIQKT<..., is_int = true>::set_values). One definition for the dequantise kernel
// (dequant/kt.cuh) and the matmul kernels.
static __device__ __forceinline__ int iqk_trellis_next(uint32_t& x) {
  x *= 0xCBAC1FEDu;
  return __dp4a(static_cast<int>(x & 0x3F3F3F3Fu), 0x01010101, -126);
}

// Four steps as int8 in one word, the first value in the low byte.
static __device__ __forceinline__ int iqk_trellis4(uint32_t& x) {
  int v4 = 0;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    v4 |= (iqk_trellis_next(x) & 0xff) << 8 * k;
  }
  return v4;
}

// The same for IQ3_KT, whose codes are magnitudes: negated where `signs` holds 0xff in the
// value's byte.
static __device__ __forceinline__ int iqk_trellis4_signed(uint32_t& x, const uint32_t signs) {
  int v4 = 0;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    v4 |= abs(iqk_trellis_next(x)) << 8 * k;
  }
  return __vsub4(v4 ^ signs, signs);
}
