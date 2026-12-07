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
// IQ4_KSS (146) and IQ5_KS (152) are KS types with a float row header, IQ4_KT (155) is the fourth
// trellis type (block_iq4_kss, block_iq5_ks, block_iq4_kt and iq5nl_values of ggml-common.h).
//
// One definition of a type's tables serves the matmul kernels (moe_vec_iqk.cuh, gguf_mma) and the
// dequantise kernel (dequant/iqk.cuh, which checks its Format sizes against the blocks here).
//
// The wider members of the K family, IQ3_K (138), IQ4_K (139), IQ5_K (140) and IQ6_K (141), are
// built as IQ2_K is: no row header, a half scale a block, one table bit ("extra") and one integer
// scale a 16 values (ggml-common.h block_iq3_k, block_iq4_k, block_iq5_k, block_iq6_k, iq5nl_values
// and iq6nl_values; ggml-cuda/iqk_mmvq_templates.cuh int_from_table).
//
// The scalar types Q6_0 (133) and Q8_KV (151), one scale times an integer code, are here as well
// (ggml-common.h block_q6_0; ggml.c: a Q8_KV row is 8 bytes of row header and one int8 a value).
//
// The row-group format IQ1_S_R4 (219) is here as ROWS. ik_llama.cpp stores four rows interleaved
// (four half scales, then blocks that hold the bytes of the four rows); the loader regroups them
// into one row after the other, each with its own scale and the bytes of its own blocks
// (model_loader/gguf_ik/rowgroups.py: the same bytes, permuted), and that row is what the
// dequantise kernel (dequant/iq1_r4.cuh) and the matmul kernels read. The value arithmetic is
// ik_llama.cpp 77183881's: ggml/src/iqk/iqk_quantize.cpp dequantize_row_iq1_s_r4 and
// ggml/src/ggml-cuda/mmq_id_common.cuh load_tiles_iq1_s_r4.
// IQ1_M_R4 (229) is the second such format and is read the same way, as rows (iqk_quantize.cpp
// dequantize_row_iq1_m_r4).
// Q8_K_R8 (399), eight rows interleaved in ik's file, is read as rows too (dequantize_row_q8_k_r8).
//
// The ternary types IQ1_BN (134) and IQ2_BN (135), a row scale times -1, 0 or 1, are here as well
// (ggml-common.h block_iq1_bn and block_iq2_bn; iqk_quantize.cpp dequantize_row_iq1_bn and
// dequantize_row_iq2_bn, which return the codes and leave the row scale to the dot product).
#pragma once

#include "ggml-common.h"

#define GGML_TYPE_IQ2_S_ID 22
#define GGML_TYPE_Q6_0_ID 133
#define GGML_TYPE_IQ1_BN_ID 134
#define GGML_TYPE_IQ2_BN_ID 135
#define GGML_TYPE_IQ2_K_ID 137
#define GGML_TYPE_IQ3_K_ID 138
#define GGML_TYPE_IQ4_K_ID 139
#define GGML_TYPE_IQ5_K_ID 140
#define GGML_TYPE_IQ6_K_ID 141
#define GGML_TYPE_IQ4_KS_ID 144
#define GGML_TYPE_IQ2_KS_ID 145
#define GGML_TYPE_IQ4_KSS_ID 146
#define GGML_TYPE_Q8_KV_ID 151
#define GGML_TYPE_IQ5_KS_ID 152
#define GGML_TYPE_IQ2_KT_ID 153
#define GGML_TYPE_IQ3_KT_ID 154
#define GGML_TYPE_IQ4_KT_ID 155
#define GGML_TYPE_IQ3_KS_ID 156
#define GGML_TYPE_IQ2_KL_ID 157
#define GGML_TYPE_IQ1_KT_ID 158
#define GGML_TYPE_IQ1_S_R4_ID 219
#define GGML_TYPE_IQ1_M_R4_ID 229
#define GGML_TYPE_Q8_K_R8_ID 399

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

// IQ4_KSS: IQ4_KS without its scale bytes. A 32-value sub-block is eight 16-bit words: bit 0 of
// word w is bit w of the sub-block's scale byte, and the other 15 bits, xored with themselves
// shifted down by one, are the word's four 4-bit codes.
typedef struct {
  uint32_t qs[QK_K / 8];
} block_iq4_kss;
static_assert(sizeof(block_iq4_kss) == QK_K / 8 * sizeof(uint32_t), "wrong iq4_kss block size/padding");
#define IQ4_KSS_ROW_META 4

// IQ5_KS: IQ4_KS with a fifth code bit in qh (bit s of qh[j] for value j of sub-block s).
typedef struct {
  uint8_t scales[QK_K / 32];
  uint8_t qs[QK_K / 2];
  uint8_t qh[QK_K / 8];
} block_iq5_ks;
static_assert(sizeof(block_iq5_ks) == QK_K / 32 + QK_K / 2 + QK_K / 8, "wrong iq5_ks block size/padding");
#define IQ5_KS_ROW_META 4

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

// IQ3_K: a sign bit (scales_h) and a 4-bit magnitude m (scales_l) a 16 values, the scale is
// +-(2 m + 1). A 110-byte block stays on a 2-byte address only: every field is read as bytes or
// 16-bit words.
typedef struct {
  half d;
  uint16_t extra;
  uint16_t scales_h;
  uint8_t scales_l[QK_K / 32];
  uint8_t qs[QK_K / 4];
  uint8_t qh[QK_K / 8];
} block_iq3_k;
static_assert(
    sizeof(block_iq3_k) == sizeof(half) + 2 * sizeof(uint16_t) + QK_K / 32 + QK_K / 4 + QK_K / 8,
    "wrong iq3_k block size/padding");
#define IQ3_K_ROW_META 0
#define IQ3_K_ALIGNMENT 2

// IQ4_K and IQ5_K: a 6-bit scale a 16 values (4 bits in scales_l, 2 in scales_h), minus 32.
// The codes (and IQ5_K's and IQ6_K's high bits) are read as 32-bit words: blocks of 144, 176 and
// 212 bytes keep a 4-byte address when the tensor starts on one.
typedef struct {
  half d;
  uint16_t extra;
  uint8_t scales_h[QK_K / 64];
  uint8_t scales_l[QK_K / 32];
  uint8_t qs[QK_K / 2];
} block_iq4_k;
static_assert(
    sizeof(block_iq4_k) == sizeof(half) + sizeof(uint16_t) + QK_K / 2 + 3 * QK_K / 64,
    "wrong iq4_k block size/padding");
#define IQ4_K_ROW_META 0
#define IQ4_K_ALIGNMENT 4

typedef struct {
  half d;
  uint16_t extra;
  uint8_t scales_h[QK_K / 64];
  uint8_t scales_l[QK_K / 32];
  uint8_t qs[QK_K / 2];
  uint8_t qh[QK_K / 8];
} block_iq5_k;
static_assert(
    sizeof(block_iq5_k) == sizeof(half) + sizeof(uint16_t) + QK_K / 2 + QK_K / 8 + 3 * QK_K / 64,
    "wrong iq5_k block size/padding");
#define IQ5_K_ROW_META 0
#define IQ5_K_ALIGNMENT 4

// IQ6_K: an int8 scale a 16 values.
typedef struct {
  half d;
  uint16_t extra;
  int8_t scales[QK_K / 16];
  uint8_t qs[QK_K / 2];
  uint8_t qh[QK_K / 4];
} block_iq6_k;
static_assert(
    sizeof(block_iq6_k) == sizeof(half) + sizeof(uint16_t) + QK_K / 2 + QK_K / 4 + QK_K / 16,
    "wrong iq6_k block size/padding");
#define IQ6_K_ROW_META 0
#define IQ6_K_ALIGNMENT 4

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

// IQ4_KT: an index stands for a group of 4 values. qs[0..7]: one word a 32-value sub-block (bit 0
// the seed offset, bits 1-7 the scale, bits 8-31 the top three index bits of its 8 groups), then
// 64 bytes of low index bits and 32 bytes of 4-bit middle ones.
typedef struct {
  uint32_t qs[QK_K / 8];
} block_iq4_kt;
static_assert(sizeof(block_iq4_kt) == QK_K / 2, "wrong iq4_kt block size/padding");
#define IQK_KT_ROW_META 4

// Q6_0: blocks of 32 values with a half scale each, the code of a value is 4 bits of qs and 2 of
// qh, minus 32. The kernels step through a row 256 values at a time: eight blocks.
#define QK6_0 32
typedef struct {
  half d;                 // delta
  uint8_t qh[QK6_0 / 4];  // 5+6-th bit of quants
  uint8_t qs[QK6_0 / 2];  // nibbles / quants
} block_q6_0;
static_assert(sizeof(block_q6_0) == sizeof(half) + QK6_0 / 2 + QK6_0 / 4, "wrong q6_0 block size/padding");
typedef struct {
  block_q6_0 b[QK_K / QK6_0];
} block_q6_0_x8;
static_assert(sizeof(block_q6_0_x8) == QK_K / QK6_0 * sizeof(block_q6_0), "wrong q6_0 step size/padding");
#define Q6_0_ROW_META 0
#define Q6_0_ALIGNMENT 2

// Q8_KV: no blocks. A row is a float scale, 4 bytes that ik's CPU dot products use (the sum of
// the row's codes; nothing here reads them) and one int8 a value, read as 32-bit words.
typedef struct {
  int8_t qs[QK_K];
} block_q8_kv;
static_assert(sizeof(block_q8_kv) == QK_K, "wrong q8_kv step size/padding");
#define Q8_KV_ROW_META 8
#define Q8_KV_ALIGNMENT 4

// IQ1_S_R4 as a row (see the top): a half scale, then blocks of 32 values: the low index bytes
// of the block's four groups of 8 and qh (3 high index bits a group, 3 bits of scale and, in bit
// 15, the sign of the shift). It shares IQ1_S's codebook and is a quantiser of its own: blocks of
// 32 values where IQ1_S has 256, one scale a row where IQ1_S has one a block. The kernels step
// through a row 256 values at a time: eight blocks.
typedef struct {
  uint8_t qs[4];
  uint16_t qh;
} block_iq1_s_r4_row;
static_assert(sizeof(block_iq1_s_r4_row) == 6, "wrong iq1_s_r4 row block size/padding");
typedef struct {
  block_iq1_s_r4_row b[QK_K / 32];
} block_iq1_s_r4_x8;
static_assert(sizeof(block_iq1_s_r4_x8) == QK_K / 32 * 6, "wrong iq1_s_r4 step size/padding");
#define IQ1_S_R4_ROW_META 2
#define IQ1_S_R4_ALIGNMENT 2

// IQ1_M_R4 as a row: a half scale, then blocks of 32 values in two runs of 16. qs holds the low
// index bytes of the two groups of 8 of run 0, then of run 1; qh[run] the 3 high index bits and
// the shift sign of each of its two groups (bits 0-2 and 3, bits 4-6 and 7); scales a 4-bit scale
// a run. It shares IQ1_S's codebook and is not IQ1_M regrouped: blocks of 32, one scale a row.
typedef struct {
  uint8_t qs[4];
  uint8_t qh[2];
  uint8_t scales;
} block_iq1_m_r4_row;
static_assert(sizeof(block_iq1_m_r4_row) == 7, "wrong iq1_m_r4 row block size/padding");
typedef struct {
  block_iq1_m_r4_row b[QK_K / 32];
} block_iq1_m_r4_x8;
static_assert(sizeof(block_iq1_m_r4_x8) == QK_K / 32 * 7, "wrong iq1_m_r4 step size/padding");
#define IQ1_M_R4_ROW_META 2
#define IQ1_M_R4_ALIGNMENT 2

// Q8_K_R8 as a row: blocks of 256 values, a half scale and an int8 a value (Q8_K's values with the
// block scale rounded to a half and without its block sums). A 258-byte block keeps a 2-byte
// address only: the values are read as 16-bit words.
typedef struct {
  half d;
  int8_t qs[QK_K];
} block_q8_k_r8_row;
static_assert(sizeof(block_q8_k_r8_row) == sizeof(half) + QK_K, "wrong q8_k_r8 row block size/padding");
#define Q8_K_R8_ROW_META 0
#define Q8_K_R8_ALIGNMENT 2

// The ternary types: a row scale (IQ2_BN a float, IQ1_BN a half), then blocks of 64 values of
// -1, 0 or 1. The kernels step through a row 256 values at a time: four blocks.
// IQ2_BN: two bits a value in 16 bytes, the four bit pairs of byte j being the values j, j + 16,
// j + 32 and j + 48 (the code minus 1). The bytes are read as 32-bit words.
#define QK_IQ1BN 64
typedef struct {
  uint8_t qs[QK_IQ1BN / 4];
} block_iq2_bn;
static_assert(sizeof(block_iq2_bn) == QK_IQ1BN / 4, "wrong iq2_bn block size/padding");
typedef struct {
  block_iq2_bn b[QK_K / QK_IQ1BN];
} block_iq2_bn_x4;
static_assert(sizeof(block_iq2_bn_x4) == QK_K / 4, "wrong iq2_bn step size/padding");
#define IQ2_BN_ROW_META 4
#define IQ2_BN_ALIGNMENT 4

// IQ1_BN: 13 bytes: 12 bytes of five base-3 digits each (three bytes a run of 16 values) and one
// byte whose first four digits are the 16th value of each run.
typedef struct {
  uint8_t ql[12];
  uint8_t extra;
} block_iq1_bn;
static_assert(sizeof(block_iq1_bn) == 13, "wrong iq1_bn block size/padding");
typedef struct {
  block_iq1_bn b[QK_K / QK_IQ1BN];
} block_iq1_bn_x4;
static_assert(sizeof(block_iq1_bn_x4) == QK_K / QK_IQ1BN * 13, "wrong iq1_bn step size/padding");
#define IQ1_BN_ROW_META 2
#define IQ1_BN_ALIGNMENT 2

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

alignas(16) static const __device__ int8_t iqk_iq5nl_values[64] = {
    -126, -114, -103, -92, -83, -74, -65, -57, -50, -43, -36,  -30,  -24,  -18, -12, -6,  -1,  5,   11,  17,  23,  29,
    36,   43,   51,   59,  68,  77,  87,  97,  109, 121, -124, -112, -101, -90, -81, -72, -63, -55, -48, -41, -34, -28,
    -22,  -16,  -10,  -4,  1,   7,   13,  19,  25,  31,  38,   45,   53,   61,  70,  79,  89,  99,  111, 123};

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

// IQ6_K as ik's matmul kernels and its quantiser read it: the cubic of the 6-bit code that
// ik's dequantize_row_iq6_k evaluates in fp32 (dequant/iqk.cuh), rounded to the nearest integer;
// the second half is the first plus 1. An int8 product can only take these.
alignas(16) static const __device__ int8_t iqk_iq6nl_values[128] = {
    -127, -121, -115, -109, -104, -98, -93, -88, -84, -79, -74, -70, -66, -62, -58, -54, -51, -47, -44, -40, -37,  -34,
    -31,  -28,  -25,  -22,  -19,  -16, -13, -11, -8,  -5,  -2,  0,   3,   6,   9,   12,  14,  17,  20,  23,  27,   30,
    33,   36,   40,   44,   47,   51,  55,  59,  63,  68,  72,  77,  82,  87,  92,  98,  103, 109, 115, 121, -126, -120,
    -114, -108, -103, -97,  -92,  -87, -83, -78, -73, -69, -65, -61, -57, -53, -50, -46, -43, -39, -36, -33, -30,  -27,
    -24,  -21,  -18,  -15,  -12,  -10, -7,  -4,  -1,  1,   4,   7,   10,  13,  15,  18,  21,  24,  28,  31,  34,   37,
    41,   45,   48,   52,   56,   60,  64,  69,  73,  78,  83,  88,  93,  99,  104, 110, 116, 122};

// 4 indices, one a byte -> 4 int8 values in one word, the first in the low byte (the 64- and
// 128-entry tables of IQ5_K and IQ6_K, whose index carries the table bit).
static __device__ __forceinline__ int iqk_get_int_from_table_bytes(const uint8_t* idx, const int8_t* values) {
  const uint8_t* v = (const uint8_t*)values;
  return v[idx[0]] | (v[idx[1]] << 8) | (v[idx[2]] << 16) | (v[idx[3]] << 24);
}

// Q6_0: the eight values that word j (0...3) of a block's qs holds, as int8 (the code minus 32):
// .x the values 4 j ... 4 j + 3 (low nibbles), .y the values 16 + 4 j ... 19 + 4 j (high nibbles),
// each with its two bits of qh. One definition for the vector kernel and the MMQ tile loader.
static __device__ __forceinline__ int2 iqk_q6_0_values(const block_q6_0* bq6, const int j) {
  const uint16_t* ql = (const uint16_t*)bq6->qs + 2 * j;
  const uint16_t* qh = (const uint16_t*)bq6->qh + 2 * (j % 2);
  const uint32_t vl = ql[0] | (uint32_t(ql[1]) << 16);
  const uint32_t vh = (qh[0] | (uint32_t(qh[1]) << 16)) >> 4 * (j / 2);
  return make_int2(
      __vsub4(((vl >> 0) & 0x0F0F0F0F) | ((vh << 4) & 0x30303030), 0x20202020),
      __vsub4(((vl >> 4) & 0x0F0F0F0F) | ((vh << 2) & 0x30303030), 0x20202020));
}

// IQ1_S_R4 and IQ1_M_R4: the 8 values of codebook entry `index` in eighths, as int8. A value is g + 1/8 or
// g - 1/8 (`minus`) with g in -1, 0, 1, so 8 g + 1 or 8 g - 1, and the eighth goes into the scale
// (as ik's MMQ tile loader does). iq1s_grid_gpu keeps g + 1 in a nibble: .x the values 0...3 (the
// low nibbles of its bytes 0...3), .y the values 4...7. One definition for both matmul kernels.
static __device__ __forceinline__ int2 iqk_iq1_r4_values(const int index, const bool minus) {
  const uint32_t grid = static_cast<uint32_t>(iq1s_grid_gpu[index]);
  const uint32_t shift = minus ? 0x09090909 : 0x07070707;
  return make_int2(__vsub4((grid & 0x0f0f0f0f) << 3, shift), __vsub4(((grid >> 4) & 0x0f0f0f0f) << 3, shift));
}

// IQ1_S_R4: the scale of a block's int8 values: the row scale x (2 x (3 bits of qh) + 1) / 8.
static __device__ __forceinline__ float iqk_iq1_s_r4_scale(const float d, const uint32_t qh) {
  return 0.125f * d * (2 * ((qh >> 12) & 7) + 1);
}

// IQ2_BN: word j (0...3) of quarter q (0...3) of a block, the values 16 q + 4 j ... 16 q + 4 j + 3
// as int8: the 2-bit code minus 1. One definition for both matmul kernels.
static __device__ __forceinline__ int iqk_iq2_bn_values(const block_iq2_bn* bq2, const int q, const int j) {
  const uint32_t w = ((const uint32_t*)bq2->qs)[j];
  return __vsub4((w >> 2 * q) & 0x03030303, 0x01010101);
}

// IQ1_BN: digit m (0...4) of a byte q is (((q x 3^(4 - m)) mod 256) x 3) / 256, minus 1 (ik's
// IQ1BNQuantizer::k_mult); `qm` is q x 3^(4 - m).
static __device__ __forceinline__ uint32_t iqk_iq1_bn_code(const uint32_t qm) {
  const uint32_t t = qm & 0xff;
  return (((t + (t >> 1)) >> 7) - 1) & 0xff;
}

// IQ1_BN: the 16 values of run g (0...3) of a block as four words of int8, the first value in the
// low byte of val[0]. One definition for both matmul kernels.
static __device__ __forceinline__ void iqk_iq1_bn_values(const block_iq1_bn* bq1, const int g, int* val) {
  const uint32_t mult[5] = {81, 27, 9, 3, 1};
  uint32_t v[4] = {0, 0, 0, 0};
#pragma unroll
  for (int r = 0; r < 15; ++r) {
    v[r / 4] |= iqk_iq1_bn_code(bq1->ql[3 * g + r / 5] * mult[r % 5]) << 8 * (r % 4);
  }
  v[3] |= iqk_iq1_bn_code(bq1->extra * mult[g]) << 24;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    val[j] = static_cast<int>(v[j]);
  }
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
