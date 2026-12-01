// SPDX-License-Identifier: MIT
//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// GGUF vector MoE projection for ik_llama.cpp's IQ4_KS (144), IQ2_KS (145), IQ3_KS (156),
// IQ2_KL (157), IQ2_K (137) and the trellis types IQ2_KT (153), IQ3_KT (154) and IQ1_KT (158).
// The vec_dot_<type>_q8_1 functions are copied from ik_llama.cpp 7c1deaf3
// ggml/src/ggml-cuda/template-instances/mmvq-instance-{iq4_ks,iq2_ks,iq3_ks,iq2_kl,iq2_k,
// iq1_kt,iq2_kt,iq3_kt}.cu (CUDA branch; whole blocks of 256 only: a row that ends in ik's
// 32-value tail blocks is refused on the host). The kernel follows moe_vec_q (moe_vec.cuh) but
// addresses rows in bytes: a KS / KL / KT row starts with a 4-byte (IQ4_KS, KT) or 2-byte scale
// before its first block, so the block-count expert offset of moe_vec_q would mis-stride them
// (IQ2_K has no row header and takes the same kernel with a header of 0). JIT-only: the AOT
// build does not include this file.
//
// Each function adds, for the eight 4-value words of one thread, scale x activation scale x the
// integer dot product of the codes' int8 values (the tables of iqk_types.cuh, the values the
// dequantise kernel multiplies by the same scales in dequant/iqk.cuh) with the Q8_1 activations.
#pragma once

#include "iqk_types.cuh"
#include "moe_vec.cuh"

typedef void (*vec_dot_iqk_cuda_t)(
    const void* __restrict__ vrow, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result);

static __device__ __forceinline__ void vec_dot_iq4_ks_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result) {
  float scale = *(const float*)vbq;
  const block_iq4_ks* bq4 = (const block_iq4_ks*)((const char*)vbq + sizeof(float)) + kbx;

  // iqs is 0...28
  const int ib32 = iqs / 4;
  const int32_t* q8 = (const int*)bq8_1[ib32].qs;
  const uint32_t* q4 = (const uint32_t*)bq4->qs + 4 * ib32;
  const float dl = scale * ((bq4->scales[ib32] & 254) - 127);
  auto values = iqk_iq4k_values + ((bq4->scales[ib32] & 1) << 4);
  int sumi = 0;
  for (int j = 0; j < 4; ++j) {
    auto v = iqk_get_int_from_table_16(q4[j], values);
    sumi = __dp4a(v.x, q8[j + 0], sumi);
    sumi = __dp4a(v.y, q8[j + 4], sumi);
  }
  *result += dl * __low2float(bq8_1[ib32].ds) * sumi;
}

static __device__ __forceinline__ void vec_dot_iq2_ks_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result) {
  float scale = __half2float(*(const half*)vbq);
  const block_iq2_ks* bq2 = (const block_iq2_ks*)((const char*)vbq + sizeof(half)) + kbx;

  int i4 = iqs / 4;  // 0...7: q8 blocks 4*(i4/4) ... 4*(i4/4)+3
  const int32_t* q8_1 = (const int*)bq8_1[4 * (i4 / 4) + 0].qs + 2 * (i4 % 4);
  const int32_t* q8_2 = (const int*)bq8_1[4 * (i4 / 4) + 1].qs + 2 * (i4 % 4);
  const int32_t* q8_3 = (const int*)bq8_1[4 * (i4 / 4) + 2].qs + 2 * (i4 % 4);
  const int32_t* q8_4 = (const int*)bq8_1[4 * (i4 / 4) + 3].qs + 2 * (i4 % 4);

  const uint16_t* q2 = (const uint16_t*)bq2->qs + 16 * (i4 / 4) + 4 * (i4 % 4);
  const uint16_t extra = bq2->extra >> 4 * (i4 / 4);

  uint32_t val1 = q2[0] | (q2[1] << 16), val2 = q2[2] | (q2[3] << 16);

  int32_t scales32;
  const uint16_t* scales16 = (const uint16_t*)bq2->scales;
  scales32 = __vsub4((scales16[i4 / 4] | (scales16[i4 / 4] << 12)) & 0x0f0f0f0f, 0x10101010);
  int8_t* s8 = (int8_t*)&scales32;
  s8[0] += ((extra >> 4) & 0x10);
  s8[1] += ((extra >> 6) & 0x10);
  s8[2] += ((extra >> 5) & 0x10);
  s8[3] += ((extra >> 7) & 0x10);

  uint32_t extra32 = uint32_t(extra & 0xf) * 0x01010101;

  uint32_t this_extra = ((extra32 << 2) & 0x04040404) | ((extra32 << 4) & 0x40404040);
  uint32_t idx1 = ((val1 >> 0) & 0x33333333) | this_extra;
  uint32_t idx2 = ((val2 >> 0) & 0x33333333) | this_extra;
  int2 v1 = iqk_get_int_from_table_8(idx1, iqk_iq2nl_values);
  int2 v2 = iqk_get_int_from_table_8(idx2, iqk_iq2nl_values);

  int sumi1 = __dp4a(v2.x, q8_1[1], __dp4a(v1.x, q8_1[0], 0)) * s8[0];
  int sumi3 = __dp4a(v2.y, q8_3[1], __dp4a(v1.y, q8_3[0], 0)) * s8[1];

  this_extra = ((extra32 << 1) & 0x04040404) | ((extra32 << 3) & 0x40404040);
  idx1 = ((val1 >> 2) & 0x33333333) | this_extra;
  idx2 = ((val2 >> 2) & 0x33333333) | this_extra;
  v1 = iqk_get_int_from_table_8(idx1, iqk_iq2nl_values);
  v2 = iqk_get_int_from_table_8(idx2, iqk_iq2nl_values);

  int sumi2 = __dp4a(v2.x, q8_2[1], __dp4a(v1.x, q8_2[0], 0)) * s8[2];
  int sumi4 = __dp4a(v2.y, q8_4[1], __dp4a(v1.y, q8_4[0], 0)) * s8[3];

  *result +=
      scale * (__low2float(bq8_1[4 * (i4 / 4) + 0].ds) * sumi1 + __low2float(bq8_1[4 * (i4 / 4) + 1].ds) * sumi2 +
               __low2float(bq8_1[4 * (i4 / 4) + 2].ds) * sumi3 + __low2float(bq8_1[4 * (i4 / 4) + 3].ds) * sumi4);
}

// IQ3_KS: a thread takes the same 8 values of each of the four 32-value sub-blocks of one
// 128-value half (one byte of qs holds one 2-bit code of each of the four, qh their third bit).
static __device__ __forceinline__ void vec_dot_iq3_ks_q8_1(
    const void* __restrict__ vbq,
    const block_q8_1* __restrict__ bq8_1,
    const int& kbx,
    const int& iiqs,
    float* result) {
  float d = __half2float(*(const half*)vbq);
  const block_iq3_ks* bq3 = (const block_iq3_ks*)((const char*)vbq + sizeof(half)) + kbx;

  int iqs = iiqs / 4;
  const int ib128 = iqs / 4;  // 0 or 1: values 0...127 or 128...255
  const int il8 = iqs % 4;    // 0...3: values 8 * il8 ... 8 * il8 + 7 of each 32-value sub-block

  const uint16_t* ql = (const uint16_t*)bq3->qs + 16 * ib128 + 4 * il8;
  const uint16_t* qh = (const uint16_t*)bq3->qh + 4 * il8;

  uint16_t extra = bq3->extra >> 4 * ib128;
  uint32_t extra_v = uint32_t(extra >> 8) * 0x01010101;

  uint32_t extra32_1 = ((extra_v << 3) & 0x08080808) | ((extra_v << 5) & 0x80808080);
  uint32_t extra32_2 = ((extra_v << 2) & 0x08080808) | ((extra_v << 4) & 0x80808080);

  const int* q8;
  int sumi[4] = {0, 0, 0, 0};
  for (int i = 0; i < 2; ++i) {
    uint32_t vl = ql[2 * i + 0] | (ql[2 * i + 1] << 16);
    uint32_t vh = ((qh[2 * i + 0] | (qh[2 * i + 1] << 16)) >> 4 * ib128);

    uint32_t val1 = ((vl >> 0) & 0x33333333) | extra32_1 | ((vh << 2) & 0x04040404) | ((vh << 4) & 0x40404040);
    uint32_t val2 = ((vl >> 2) & 0x33333333) | extra32_2 | ((vh << 1) & 0x04040404) | ((vh << 3) & 0x40404040);
    int2 v1 = iqk_get_int_from_table_16(val1, iqk_iq3nl_values);
    int2 v2 = iqk_get_int_from_table_16(val2, iqk_iq3nl_values);

    q8 = (const int*)bq8_1[4 * ib128 + 0].qs + 2 * il8;
    sumi[0] = __dp4a(v1.x, q8[i], sumi[0]);

    q8 += sizeof(block_q8_1) / 4;
    sumi[1] = __dp4a(v2.x, q8[i], sumi[1]);

    q8 += sizeof(block_q8_1) / 4;
    sumi[2] = __dp4a(v1.y, q8[i], sumi[2]);

    q8 += sizeof(block_q8_1) / 4;
    sumi[3] = __dp4a(v2.y, q8[i], sumi[3]);
  }
  const uint16_t* sl16 = (const uint16_t*)bq3->scales;
  int32_t aux32 = __vsub4(((sl16[0] | (sl16[1] << 16)) >> 4 * ib128) & 0x0f0f0f0f, 0x10101010);
  const int8_t* a8 = (const int8_t*)&aux32;
  *result += d * (__low2float(bq8_1[4 * ib128 + 0].ds) * (a8[0] + ((extra << 4) & 0x10)) * sumi[0] +
                  __low2float(bq8_1[4 * ib128 + 1].ds) * (a8[1] + ((extra << 3) & 0x10)) * sumi[1] +
                  __low2float(bq8_1[4 * ib128 + 2].ds) * (a8[2] + ((extra << 2) & 0x10)) * sumi[2] +
                  __low2float(bq8_1[4 * ib128 + 3].ds) * (a8[3] + ((extra << 1) & 0x10)) * sumi[3]);
}

// IQ2_KL: a thread takes 16 values of each of the two 32-value sub-blocks of one 64-value group
// (a byte of qs holds the low four index bits of a value pair of each sub-block, qh the fifth).
static __device__ __forceinline__ void vec_dot_iq2_kl_q8_1(
    const void* __restrict__ vbq,
    const block_q8_1* __restrict__ bq8_1,
    const int& kbx,
    const int& iiqs,
    float* result) {
  float d = __half2float(*(const half*)vbq);
  const block_iq2_kl* bq2 = (const block_iq2_kl*)((const char*)vbq + sizeof(half)) + kbx;

  int iqs = iiqs / 4;
  const int ib64 = iqs / 2;  // 0...3: values 64 * ib64 ... 64 * ib64 + 63
  const int il16 = iqs % 2;  // 0 or 1: the first or second 16 values of each 32-value sub-block

  const uint16_t* ql = (const uint16_t*)bq2->qs + 8 * ib64 + 4 * il16;
  const uint16_t* qh = (const uint16_t*)bq2->qh + 4 * il16;

  int32_t aux32;
  const uint8_t* aux8 = (const uint8_t*)&aux32;

  const int* q8l = (const int*)bq8_1[2 * ib64 + 0].qs + 4 * il16;
  const int* q8h = (const int*)bq8_1[2 * ib64 + 1].qs + 4 * il16;

  int sumi1 = 0, sumi2 = 0;
  int v1, v2;
  for (int i = 0; i < 2; ++i) {
    uint32_t vl = ql[2 * i + 0] | (ql[2 * i + 1] << 16);
    uint32_t vh = (qh[2 * i + 0] | (qh[2 * i + 1] << 16)) >> 2 * ib64;

    aux32 = (vl & 0x0f0f0f0f) | ((vh << 4) & 0x10101010);
    v1 = iqk_iq2kl_values[aux8[0]] | (iqk_iq2kl_values[aux8[1]] << 16);
    v2 = iqk_iq2kl_values[aux8[2]] | (iqk_iq2kl_values[aux8[3]] << 16);
    sumi1 = __dp4a(v1, q8l[2 * i + 0], __dp4a(v2, q8l[2 * i + 1], sumi1));

    aux32 = ((vl >> 4) & 0x0f0f0f0f) | ((vh << 3) & 0x10101010);
    v1 = iqk_iq2kl_values[aux8[0]] | (iqk_iq2kl_values[aux8[1]] << 16);
    v2 = iqk_iq2kl_values[aux8[2]] | (iqk_iq2kl_values[aux8[3]] << 16);
    sumi2 = __dp4a(v1, q8h[2 * i + 0], __dp4a(v2, q8h[2 * i + 1], sumi2));
  }

  auto sh = bq2->scales_h >> 4 * ib64;
  int ls1 = int(((bq2->scales_l[(2 * ib64 + 0) % 4] >> 4 * (ib64 / 2)) & 0xf) | ((sh << 4) & 0x30)) - 32;
  int ls2 = int(((bq2->scales_l[(2 * ib64 + 1) % 4] >> 4 * (ib64 / 2)) & 0xf) | ((sh << 2) & 0x30)) - 32;

  *result +=
      d * (__low2float(bq8_1[2 * ib64 + 0].ds) * ls1 * sumi1 + __low2float(bq8_1[2 * ib64 + 1].ds) * ls2 * sumi2);
}

// IQ2_K: as IQ2_KS, with the scale in the block, one 4-bit scale and one table bit a 16 values.
// A thread takes the same 8 values of each of the four 32-value sub-blocks of one 128-value half;
// the 8 values sit in one 16-value half of their sub-block, so one scale nibble each.
static __device__ __forceinline__ void vec_dot_iq2_k_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result) {
  int i4 = iqs / 4;  // 0...7: q8 blocks 4*(i4/4) ... 4*(i4/4)+3
  const int32_t* q8_1 = (const int*)bq8_1[4 * (i4 / 4) + 0].qs + 2 * (i4 % 4);
  const int32_t* q8_2 = (const int*)bq8_1[4 * (i4 / 4) + 1].qs + 2 * (i4 % 4);
  const int32_t* q8_3 = (const int*)bq8_1[4 * (i4 / 4) + 2].qs + 2 * (i4 % 4);
  const int32_t* q8_4 = (const int*)bq8_1[4 * (i4 / 4) + 3].qs + 2 * (i4 % 4);

  const block_iq2_k* bq2 = (const block_iq2_k*)vbq + kbx;
  const uint32_t* q2 = (const uint32_t*)bq2->qs + 8 * (i4 / 4) + 2 * (i4 % 4);
  const uint16_t extra = bq2->extra >> (8 * (i4 / 4) + (i4 % 4) / 2);

  const uint32_t* scales = (const uint32_t*)bq2->scales;
  uint32_t s32 = __vsub4((scales[i4 / 4] >> 4 * (((i4 % 4) / 2) % 2)) & 0x0f0f0f0f, 0x08080808);
  const int8_t* s8 = (const int8_t*)&s32;

  uint32_t extra32 = uint32_t(extra & 0xff) * 0x01010101;
  uint32_t extra32_1 = (extra32 << 2) & 0x44444444;
  uint32_t extra32_2 = (extra32 << 0) & 0x44444444;

  uint32_t val1, val2;

  val1 = ((q2[0] >> 0) & 0x33333333) | extra32_1;
  val2 = ((q2[1] >> 0) & 0x33333333) | extra32_1;
  int2 v1 = iqk_get_int_from_table_8(val1, iqk_iq2nl_values);
  int2 v2 = iqk_get_int_from_table_8(val2, iqk_iq2nl_values);
  int sumi1 = __dp4a(v2.x, q8_1[1], __dp4a(v1.x, q8_1[0], 0)) * s8[0];
  int sumi3 = __dp4a(v2.y, q8_3[1], __dp4a(v1.y, q8_3[0], 0)) * s8[2];

  val1 = ((q2[0] >> 2) & 0x33333333) | extra32_2;
  val2 = ((q2[1] >> 2) & 0x33333333) | extra32_2;
  v1 = iqk_get_int_from_table_8(val1, iqk_iq2nl_values);
  v2 = iqk_get_int_from_table_8(val2, iqk_iq2nl_values);
  int sumi2 = __dp4a(v2.x, q8_2[1], __dp4a(v1.x, q8_2[0], 0)) * s8[1];
  int sumi4 = __dp4a(v2.y, q8_4[1], __dp4a(v1.y, q8_4[0], 0)) * s8[3];

  *result += __half2float(bq2->d) *
             (__low2float(bq8_1[4 * (i4 / 4) + 0].ds) * sumi1 + __low2float(bq8_1[4 * (i4 / 4) + 1].ds) * sumi2 +
              __low2float(bq8_1[4 * (i4 / 4) + 2].ds) * sumi3 + __low2float(bq8_1[4 * (i4 / 4) + 3].ds) * sumi4);
}

// The trellis types: a thread takes one 32-value sub-block, four groups of 8 values that each
// come from the generator seeded with the group's index (iqk_types.cuh, the values the
// dequantise kernel makes in dequant/kt.cuh), times one scale a sub-block.
//
// IQ1_KT: a 13-bit index (ql, 4 bits of qh, 1 bit of sh), the scale iq4k[4 bits of sh].
static __device__ __forceinline__ void vec_dot_iq1_kt_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result) {
  float scale = *(const float*)vbq;
  const block_iq1_kt* bq1 = (const block_iq1_kt*)((const char*)vbq + sizeof(float)) + kbx;

  // iqs is 0...28
  const int ib32 = iqs / 4;
  const int32_t* q8 = (const int*)bq8_1[ib32].qs;
  const int ls = iqk_iq4k_values[bq1->sh[ib32] & 0xf];
  const float dl = scale * ls;
  int sumi = 0;
  for (int j = 0; j < 4; ++j) {
    uint32_t val = bq1->ql[4 * ib32 + j] + 4096 + ((bq1->qh[4 * (ib32 % 4) + j] << (8 - 4 * (ib32 / 4))) & 0xf00) +
                   ((bq1->sh[ib32] << (8 - j)) & 0x1000);
    sumi = __dp4a(iqk_trellis4(val), q8[2 * j + 0], sumi);
    sumi = __dp4a(iqk_trellis4(val), q8[2 * j + 1], sumi);
  }
  *result += dl * __low2float(bq8_1[ib32].ds) * sumi;
}

// IQ2_KT: a 16-bit index, the scale iq4k[4 bits]. The value is that of ik's
// dequantize_row_iq2_kt, which the dequantise kernel reproduces; ik's own matmul kernels scale
// this type by 1.05 more (mmvq-instance-iq2_kt.cu), its dequantiser does not.
static __device__ __forceinline__ void vec_dot_iq2_kt_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result) {
  float scale = *(const float*)vbq;
  const block_iq2_kt* bq2 = (const block_iq2_kt*)((const char*)vbq + sizeof(float)) + kbx;

  // iqs is 0...28
  const int ib32 = iqs / 4;
  const int32_t* q8 = (const int*)bq8_1[ib32].qs;
  const int ls = iqk_iq4k_values[(bq2->scales[ib32 % 4] >> 4 * (ib32 / 4)) & 0xf];
  const float dl = scale * ls;
  auto ql = (const uint16_t*)bq2->ql;
  int sumi = 0;
  for (int j = 0; j < 4; ++j) {
    uint32_t val = ql[4 * ib32 + j] + 4096;
    sumi = __dp4a(iqk_trellis4(val), q8[2 * j + 0], sumi);
    sumi = __dp4a(iqk_trellis4(val), q8[2 * j + 1], sumi);
  }
  *result += dl * __low2float(bq8_1[ib32].ds) * sumi;
}

// IQ3_KT: a 16-bit index for the magnitudes, a 4-bit scale, and one sign bit a weight (bit
// w / 32 of qh[w % 32]): a sign that a zero-sign repair set is applied as it is. The row scale
// is multiplied by 1.01 first, as the dequantiser does.
static __device__ __forceinline__ void vec_dot_iq3_kt_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result) {
  const float scale = *(const float*)vbq * 1.01f;
  const block_iq3_kt* bq3 = (const block_iq3_kt*)((const char*)vbq + sizeof(float)) + kbx;

  // iqs is 0...28
  const int ib32 = iqs / 4;
  const int32_t* q8 = (const int*)bq8_1[ib32].qs;
  const int ls = (bq3->scales[ib32 % 4] >> 4 * (ib32 / 4)) & 0xf;
  const float dl = scale * ls;
  auto ql = (const uint16_t*)bq3->ql;
  const uint32_t mask = 0x01010101u << ib32;
  const uint32_t* qh = (const uint32_t*)bq3->qh;
  int sumi = 0;
  for (int j = 0; j < 4; ++j) {
    uint32_t val = ql[4 * ib32 + j] + 4096;
    sumi = __dp4a(iqk_trellis4_signed(val, __vcmpne4(qh[2 * j + 0] & mask, 0)), q8[2 * j + 0], sumi);
    sumi = __dp4a(iqk_trellis4_signed(val, __vcmpne4(qh[2 * j + 1] & mask, 0)), q8[2 * j + 1], sumi);
  }
  *result += dl * __low2float(bq8_1[ib32].ds) * sumi;
}

template <typename scalar_t, typename block_q_t, int row_meta, int vdr, vec_dot_iqk_cuda_t vec_dot>
static __global__ void moe_vec_iqk(
    const void* __restrict__ vx,
    const void* __restrict__ vy,
    scalar_t* __restrict__ dst,
    const int* topk_ids,
    const int topk,
    const int ncols,
    const int nrows,
    const int token_stride) {
  constexpr int qi = QK_K / 8;  // QI4_XS: 32 four-value words per block
  const auto row = blockIdx.x * blockDim.y + threadIdx.y;
  const auto token = blockIdx.z / topk;
  const auto expert = topk_ids[blockIdx.z];

  if (row >= nrows) {
    return;
  }
  if (expert < 0) {
    if (threadIdx.x == 0) {
      dst[blockIdx.z * nrows + row] = scalar_t(0.0f);
    }
    return;
  }

  const int blocks_per_row = ncols / QK_K;
  const int blocks_per_warp = vdr * WARP_SIZE / qi;
  const int64_t row_size = row_meta + (int64_t)blocks_per_row * sizeof(block_q_t);
  const void* x = (const char*)vx + ((int64_t)expert * nrows + row) * row_size;
  const block_q8_1* y = (const block_q8_1*)(((const int*)vy) + token * token_stride);

  float tmp = 0.0f;
  for (int i = threadIdx.x / (qi / vdr); i < blocks_per_row; i += blocks_per_warp) {
    const int iqs = vdr * (threadIdx.x % (qi / vdr));
    vec_dot(x, &y[i * (QK_K / QK8_1)], i, iqs, &tmp);
  }

#pragma unroll
  for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
    tmp += SGLANG_SHFL_XOR_SYNC(uint32_t(-1), tmp, mask);
  }

  if (threadIdx.x == 0) {
    dst[blockIdx.z * nrows + row] = tmp;
  }
}

#define SGLANG_MOE_VEC_IQK_LAUNCHER(name, block, meta, dot)                                                \
  template <typename scalar_t>                                                                             \
  static void name(                                                                                        \
      const void* vx,                                                                                      \
      const void* vy,                                                                                      \
      scalar_t* dst,                                                                                       \
      const int* topk_ids,                                                                                 \
      const int top_k,                                                                                     \
      const int tokens,                                                                                    \
      const int ncols,                                                                                     \
      const int nrows,                                                                                     \
      const int token_stride,                                                                              \
      cudaStream_t stream) {                                                                               \
    const int block_num_y = (nrows + GGML_CUDA_MMV_Y - 1) / GGML_CUDA_MMV_Y;                               \
    const dim3 block_nums(block_num_y, 1, tokens * top_k);                                                 \
    const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);                                                  \
    moe_vec_iqk<scalar_t, block, meta, 4, dot>                                                             \
        <<<block_nums, block_dims, 0, stream>>>(vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride); \
  }

SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_iq4_ks_q8_1_cuda, block_iq4_ks, IQ4_KS_ROW_META, vec_dot_iq4_ks_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_iq2_ks_q8_1_cuda, block_iq2_ks, IQ2_KS_ROW_META, vec_dot_iq2_ks_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_iq3_ks_q8_1_cuda, block_iq3_ks, IQ3_KS_ROW_META, vec_dot_iq3_ks_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_iq2_kl_q8_1_cuda, block_iq2_kl, IQ2_KL_ROW_META, vec_dot_iq2_kl_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_iq2_k_q8_1_cuda, block_iq2_k, IQ2_K_ROW_META, vec_dot_iq2_k_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_iq1_kt_q8_1_cuda, block_iq1_kt, IQK_KT_ROW_META, vec_dot_iq1_kt_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_iq2_kt_q8_1_cuda, block_iq2_kt, IQK_KT_ROW_META, vec_dot_iq2_kt_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_iq3_kt_q8_1_cuda, block_iq3_kt, IQK_KT_ROW_META, vec_dot_iq3_kt_q8_1)

#undef SGLANG_MOE_VEC_IQK_LAUNCHER
