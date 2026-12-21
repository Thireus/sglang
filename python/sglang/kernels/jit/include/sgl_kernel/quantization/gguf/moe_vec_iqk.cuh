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
// IQ4_KSS (146), IQ5_KS (152) and the trellis type IQ4_KT (155) are here too: mmvq-instance-
// {iq4_kss,iq5_ks,iq4_kt}.cu, a 4-byte row scale each.
//
// Each function adds, for the eight 4-value words of one thread, scale x activation scale x the
// integer dot product of the codes' int8 values (the tables of iqk_types.cuh, the values the
// dequantise kernel multiplies by the same scales in dequant/iqk.cuh) with the Q8_1 activations.
//
// IQ3_K (138), IQ4_K (139), IQ5_K (140) and IQ6_K (141) follow IQ2_K (mmvq-instance-iq3_k.cu,
// -iq4_k.cu, -iq5_k.cu and -iq6_k.cu; no row header). IQ6_K is the one type whose dequantiser
// does not multiply integers: ik's dequantize_row_iq6_k evaluates a cubic of the code in fp32,
// while its matmul kernels, and this one, take the cubic rounded to an int8 (iqk_iq6nl_values).
//
// The scalar types Q6_0 (133) and Q8_KV (151) take the same kernel: Q6_0 after ik's
// vec_dot_q6_0_q8_1 (ggml-cuda/vecdotq.cuh), a row being whole steps of eight 32-value blocks;
// Q8_KV, for which ik has no CUDA kernel, as Q8_0 with one float scale a row (8 bytes of header).
//
// The row-group format IQ1_S_R4 (219) takes it too, on the rows the loader regroups (iqk_types.cuh).
// ik_llama.cpp 77183881's vec_dot_iq1_s_r4_q8_1 (mmvq-instance-iq1_s_r4.cu) does the four
// interleaved rows of a group in one warp and adds the shift through the sum of the activations;
// here a warp does one row, as for every other type, and the shift is in the int8 values, as in
// ik's MMQ tile loader: the integer sum is the one of the dequantised values, in eighths.
// IQ1_M_R4 (229) is done the same way (ik: mmvq-instance-iq1_m_r4.cu), with its 4-bit scale a 16
// values multiplied into the integer sum.
// Q8_K_R8 (399), for which ik has no CUDA kernel, is Q8_KV's dot product with a half scale a 256
// values in place of the row's float.
//
// The ternary types IQ2_BN (135) and IQ1_BN (134) take it as well. ik's vec_dot_iq2_bn_q8_1 and
// vec_dot_iq1_bn_q8_1 (mmvq-instance-iq2_bn.cu, -iq1_bn.cu) keep the codes unsigned and take the
// 1 off through the sum that a Q8_1 block carries as a half; here the 1 comes off the codes, so
// the integer sum is the one of the dequantised values.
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

// IQ4_KSS: the codes and scale of IQ4_KS, packed in 16-bit words (block_iq4_kss).
static __device__ __forceinline__ void vec_dot_iq4_kss_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result) {
  float scale = *(const float*)vbq;
  const block_iq4_kss* bq4 = (const block_iq4_kss*)((const char*)vbq + sizeof(float)) + kbx;

  // iqs is 0...28
  const int ib32 = iqs / 4;
  const int32_t* q8 = (const int*)bq8_1[ib32].qs;
  const uint32_t* q4 = bq4->qs + 4 * ib32;
  uint32_t s32 =
      (q4[0] & 0x00010001) | ((q4[1] & 0x00010001) << 2) | ((q4[2] & 0x00010001) << 4) | ((q4[3] & 0x00010001) << 6);
  uint8_t ls = (s32 | (s32 >> 15)) & 0xff;
  const float dl = scale * ((ls & 254) - 127);
  auto values = iqk_iq4k_values + ((ls & 1) << 4);
  int sumi = 0;
  for (int j = 0; j < 4; ++j) {
    uint32_t aux32 = q4[j] & 0xfffefffe;
    aux32 ^= (aux32 >> 1);
    auto v = iqk_get_int_from_table_16(aux32, values);
    sumi = __dp4a(v.x, q8[j + 0], sumi);
    sumi = __dp4a(v.y, q8[j + 4], sumi);
  }
  *result += dl * __low2float(bq8_1[ib32].ds) * sumi;
}

// IQ5_KS: a thread takes 16 values of each of the two 32-value sub-blocks of one 64-value group
// (a byte of qs holds the low four code bits of one value of each sub-block, qh the fifth; the
// table half of a sub-block is bit 0 of its scale byte).
static __device__ __forceinline__ void vec_dot_iq5_ks_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result) {
  float scale = *(const float*)vbq;
  const block_iq5_ks* bq5 = (const block_iq5_ks*)((const char*)vbq + sizeof(float)) + kbx;
  const uint8_t* all_values = (const uint8_t*)iqk_iq5nl_values;

  int i4 = iqs / 4;  // 0...7: sub-blocks 2 * (i4 / 2) and 2 * (i4 / 2) + 1, their half i4 % 2

  const int32_t* q8_1 = (const int*)bq8_1[2 * (i4 / 2) + 0].qs + 4 * (i4 % 2);
  const int32_t* q8_2 = (const int*)bq8_1[2 * (i4 / 2) + 1].qs + 4 * (i4 % 2);
  const uint32_t* q4 = (const uint32_t*)bq5->qs + 8 * (i4 / 2) + 4 * (i4 % 2);
  const uint32_t* qh = (const uint32_t*)bq5->qh + 4 * (i4 % 2);
  const uint8_t* values1 = all_values + ((bq5->scales[2 * (i4 / 2) + 0] & 1) << 5);
  const uint8_t* values2 = all_values + ((bq5->scales[2 * (i4 / 2) + 1] & 1) << 5);
  uint32_t aux32[2];
  const uint8_t* a8 = (const uint8_t*)aux32;
  int sumi1 = 0, sumi2 = 0;
  for (int j = 0; j < 4; ++j) {
    uint32_t h = qh[j] >> 2 * (i4 / 2);
    aux32[0] = ((q4[j] >> 0) & 0x0f0f0f0f) | ((h << 4) & 0x10101010);
    aux32[1] = ((q4[j] >> 4) & 0x0f0f0f0f) | ((h << 3) & 0x10101010);
    const int v1 = values1[a8[0]] | (values1[a8[1]] << 8) | (values1[a8[2]] << 16) | (values1[a8[3]] << 24);
    const int v2 = values2[a8[4]] | (values2[a8[5]] << 8) | (values2[a8[6]] << 16) | (values2[a8[7]] << 24);
    sumi1 = __dp4a(v1, q8_1[j], sumi1);
    sumi2 = __dp4a(v2, q8_2[j], sumi2);
  }
  const int ls1 = (bq5->scales[2 * (i4 / 2) + 0] & 254) - 127;
  const int ls2 = (bq5->scales[2 * (i4 / 2) + 1] & 254) - 127;
  *result += scale * (__low2float(bq8_1[2 * (i4 / 2) + 0].ds) * sumi1 * ls1 +
                      __low2float(bq8_1[2 * (i4 / 2) + 1].ds) * sumi2 * ls2);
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

// IQ3_K: as IQ3_KS (two code bits in qs, the third in qh, the iq3nl table), with the scale in the
// block, one table bit, one 4-bit scale magnitude m and one scale sign a 16 values: +-(2 m + 1).
// A thread takes the same 8 values of each of the four 32-value sub-blocks of one 128-value half.
static __device__ __forceinline__ void vec_dot_iq3_k_q8_1(
    const void* __restrict__ vbq,
    const block_q8_1* __restrict__ bq8_1,
    const int& kbx,
    const int& iiqs,
    float* result) {
  const block_iq3_k* bq3 = (const block_iq3_k*)vbq + kbx;

  int iqs = iiqs / 4;
  const int ib128 = iqs / 4;  // 0 or 1: values 0...127 or 128...255
  const int il8 = iqs % 4;    // 0...3: values 8 * il8 ... 8 * il8 + 7 of each 32-value sub-block
  const int shift = 4 * (il8 / 2);

  const uint16_t* ql = (const uint16_t*)bq3->qs + 16 * ib128 + 4 * il8;
  const uint16_t* qh = (const uint16_t*)bq3->qh + 4 * il8;

  uint32_t aux32;
  const uint8_t* aux8 = (const uint8_t*)&aux32;

  const int hshift = 4 * (1 - ib128);
  const uint16_t sh = bq3->scales_h >> (8 * ib128 + il8 / 2);

  const uint8_t extra = bq3->extra >> (8 * ib128 + il8 / 2);
  uint32_t extra32 = uint32_t(extra) * 0x01010101;
  uint32_t extra32_1 = (extra32 << 3) & 0x88888888;
  uint32_t extra32_2 = (extra32 << 1) & 0x88888888;

  const int* q8;
  int sumi[4] = {0, 0, 0, 0};
  for (int i = 0; i < 2; ++i) {
    uint32_t vl = ql[2 * i + 0] | (ql[2 * i + 1] << 16);
    uint32_t vh = ((qh[2 * i + 0] | (qh[2 * i + 1] << 16)) << hshift);

    uint32_t val1 = ((vl >> 0) & 0x33333333) | extra32_1 | ((vh >> 2) & 0x04040404) | ((vh >> 0) & 0x40404040);
    uint32_t val2 = ((vl >> 2) & 0x33333333) | extra32_2 | ((vh >> 3) & 0x04040404) | ((vh >> 1) & 0x40404040);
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
  const float d = __half2float(bq3->d);
  const uint16_t* sl16 = (const uint16_t*)bq3->scales_l + 2 * ib128;
  aux32 = ((((sl16[0] | (sl16[1] << 16)) >> shift) & 0x0f0f0f0f) << 1) | 0x01010101;
  *result += d * (__low2float(bq8_1[4 * ib128 + 0].ds) * aux8[0] * (sh & 0x01 ? -1 : 1) * sumi[0] +
                  __low2float(bq8_1[4 * ib128 + 1].ds) * aux8[1] * (sh & 0x04 ? -1 : 1) * sumi[1] +
                  __low2float(bq8_1[4 * ib128 + 2].ds) * aux8[2] * (sh & 0x10 ? -1 : 1) * sumi[2] +
                  __low2float(bq8_1[4 * ib128 + 3].ds) * aux8[3] * (sh & 0x40 ? -1 : 1) * sumi[3]);
}

// IQ4_K: a thread takes one 32-value sub-block (the low nibbles of its 16 bytes are the first 16
// values, the high nibbles the second 16), each half with its own table bit and 6-bit scale. The
// shifted half of the iq4k table is the first half plus 4 and no entry reaches 0xfc, so the table
// bit is a packed byte add.
static __device__ __forceinline__ void vec_dot_iq4_k_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result) {
  const block_iq4_k* bq4 = (const block_iq4_k*)vbq + kbx;

  // iqs is 0...28
  const int ib32 = iqs / 4;
  const int32_t* q8 = (const int*)bq8_1[ib32].qs;
  const uint16_t* q4 = (const uint16_t*)bq4->qs + 8 * ib32;
  const uint16_t extra = bq4->extra >> 2 * ib32;
  const int add1 = 0x04040404 & -(extra & 1);
  const int add2 = 0x04040404 & -((extra >> 1) & 1);
  int sumi1 = 0, sumi2 = 0;
  for (int j = 0; j < 4; ++j) {
    const int aux32 = q4[2 * j + 0] | (q4[2 * j + 1] << 16);
    const int2 v = iqk_get_int_from_table_16(aux32, iqk_iq4k_values);
    sumi1 = __dp4a(v.x + add1, q8[j + 0], sumi1);
    sumi2 = __dp4a(v.y + add2, q8[j + 4], sumi2);
  }
  const float d = __half2float(bq4->d) * __low2float(bq8_1[ib32].ds);
  const uint8_t sh = bq4->scales_h[ib32 / 2] >> 4 * (ib32 % 2);
  const int ls1 = ((bq4->scales_l[ib32] & 0xf) | ((sh << 4) & 0x30)) - 32;
  const int ls2 = ((bq4->scales_l[ib32] >> 4) | ((sh << 2) & 0x30)) - 32;
  *result += d * (sumi1 * ls1 + sumi2 * ls2);
}

// IQ5_K: a thread takes 16 bytes of qs of one 64-value group: their low nibbles are 16 values of
// the group's first half, their high nibbles the 16 values 32 further; the fifth code bits are in
// qh and the table bit is part of the index (the 64-entry iq5nl table).
static __device__ __forceinline__ void vec_dot_iq5_k_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result) {
  const block_iq5_k* bq5 = (const block_iq5_k*)vbq + kbx;

  const int i4 = iqs / 4;  // 0...7: 16-value sub-blocks 4 * (i4 / 2) + i4 % 2 and that plus 2

  const int32_t* q8_1 = (const int*)bq8_1[2 * (i4 / 2) + 0].qs + 4 * (i4 % 2);
  const int32_t* q8_2 = (const int*)bq8_1[2 * (i4 / 2) + 1].qs + 4 * (i4 % 2);
  const uint32_t* q4 = (const uint32_t*)bq5->qs + 8 * (i4 / 2) + 4 * (i4 % 2);
  const uint32_t* qh = (const uint32_t*)bq5->qh + 4 * (i4 % 2);
  const uint16_t extra = bq5->extra >> (4 * (i4 / 2) + (i4 % 2));
  const int8_t* values1 = iqk_iq5nl_values + 32 * (extra & 1);
  const int8_t* values2 = iqk_iq5nl_values + 8 * (extra & 4);
  uint32_t aux32[2];
  const uint8_t* a8 = (const uint8_t*)aux32;
  int sumi1 = 0, sumi2 = 0;
  for (int j = 0; j < 4; ++j) {
    const uint32_t h = qh[j] >> 2 * (i4 / 2);
    aux32[0] = ((q4[j] >> 0) & 0x0f0f0f0f) | ((h << 4) & 0x10101010);
    aux32[1] = ((q4[j] >> 4) & 0x0f0f0f0f) | ((h << 3) & 0x10101010);
    sumi1 = __dp4a(iqk_get_int_from_table_bytes(a8 + 0, values1), q8_1[j], sumi1);
    sumi2 = __dp4a(iqk_get_int_from_table_bytes(a8 + 4, values2), q8_2[j], sumi2);
  }
  const float d5 = __half2float(bq5->d);
  const uint8_t sh = bq5->scales_h[i4 / 2] >> 2 * (i4 % 2);
  const int ls1 = (((bq5->scales_l[2 * (i4 / 2) + 0] >> 4 * (i4 % 2)) & 0xf) | ((sh << 4) & 0x30)) - 32;
  const int ls2 = (((bq5->scales_l[2 * (i4 / 2) + 1] >> 4 * (i4 % 2)) & 0xf) | ((sh << 0) & 0x30)) - 32;
  *result += d5 * (__low2float(bq8_1[2 * (i4 / 2) + 0].ds) * sumi1 * ls1 +
                   __low2float(bq8_1[2 * (i4 / 2) + 1].ds) * sumi2 * ls2);
}

// IQ6_K: as IQ5_K with two high code bits a value (qh) and an int8 scale a 16 values. The values
// are the int8 table of ik's kernels (see the note at the top).
static __device__ __forceinline__ void vec_dot_iq6_k_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result) {
  const block_iq6_k* bq6 = (const block_iq6_k*)vbq + kbx;

  const int i4 = iqs / 4;  // 0...7: 16-value sub-blocks 4 * (i4 / 2) + i4 % 2 and that plus 2

  const int32_t* q8_1 = (const int*)bq8_1[2 * (i4 / 2) + 0].qs + 4 * (i4 % 2);
  const int32_t* q8_2 = (const int*)bq8_1[2 * (i4 / 2) + 1].qs + 4 * (i4 % 2);
  const uint32_t* q4 = (const uint32_t*)bq6->qs + 8 * (i4 / 2) + 4 * (i4 % 2);
  const uint32_t* qh = (const uint32_t*)bq6->qh + 8 * (i4 / 4) + 4 * (i4 % 2);
  const uint16_t extra = bq6->extra >> (4 * (i4 / 2) + (i4 % 2));
  const int8_t* values1 = iqk_iq6nl_values + 64 * (extra & 1);
  const int8_t* values2 = iqk_iq6nl_values + 16 * (extra & 4);
  uint32_t aux32[2];
  const uint8_t* a8 = (const uint8_t*)aux32;
  int sumi1 = 0, sumi2 = 0;
  for (int j = 0; j < 4; ++j) {
    const uint32_t h = qh[j] >> 4 * ((i4 / 2) % 2);
    aux32[0] = ((q4[j] >> 0) & 0x0f0f0f0f) | ((h << 4) & 0x30303030);
    aux32[1] = ((q4[j] >> 4) & 0x0f0f0f0f) | ((h << 2) & 0x30303030);
    sumi1 = __dp4a(iqk_get_int_from_table_bytes(a8 + 0, values1), q8_1[j], sumi1);
    sumi2 = __dp4a(iqk_get_int_from_table_bytes(a8 + 4, values2), q8_2[j], sumi2);
  }
  const float d6 = __half2float(bq6->d);
  *result += d6 * (__low2float(bq8_1[2 * (i4 / 2) + 0].ds) * sumi1 * bq6->scales[4 * (i4 / 2) + (i4 % 2)] +
                   __low2float(bq8_1[2 * (i4 / 2) + 1].ds) * sumi2 * bq6->scales[4 * (i4 / 2) + (i4 % 2) + 2]);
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

// IQ4_KT: an index stands for a group of 4 values, so a 32-value sub-block is 8 groups. The 15-bit
// index is ql, 4 bits of qh and 3 bits of the sub-block's word, whose bit 0 adds 32768 to the seed
// and whose bits 1-7 are the scale (minus 64).
static __device__ __forceinline__ void vec_dot_iq4_kt_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result) {
  float scale = *(const float*)vbq;
  const block_iq4_kt* bq4 = (const block_iq4_kt*)((const char*)vbq + sizeof(float)) + kbx;

  // iqs is 0...28
  const int ib32 = iqs / 4;
  const int32_t* q8 = (const int*)bq8_1[ib32].qs;
  const int ls = (bq4->qs[ib32] & 0xff) >> 1;
  const float dl = scale * (ls - 64);
  const uint32_t idx0 = ((bq4->qs[ib32] & 1) << 15) + 4096;
  auto ql = (const uint8_t*)(bq4->qs + 8);
  auto qh = ql + 64;
  ql += 8 * ib32;
  qh += 8 * (ib32 % 4);
  const int shift1 = 8 - 4 * (ib32 / 4);
  int sumi = 0;
  for (int j = 0; j < 8; ++j) {
    const uint32_t sh = bq4->qs[ib32] >> (8 + 3 * j);
    uint32_t val = ql[j] + ((qh[j] << shift1) & 0xf00) + ((sh & 7) << 12) + idx0;
    sumi = __dp4a(iqk_trellis4(val), q8[j], sumi);
  }
  *result += dl * __low2float(bq8_1[ib32].ds) * sumi;
}

// Q6_0: a thread takes one block of 32 values. ik's kernel keeps the codes unsigned and takes
// the 32 off through the sum that a Q8_1 block carries as a half; here the 32 comes off the codes
// (iqk_q6_0_values), so the integer sum is the one of the dequantised values and no rounded sum
// enters the result.
static __device__ __forceinline__ void vec_dot_q6_0_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result) {
  // iqs is 0...28
  const int ib32 = iqs / 4;
  const block_q6_0* bq6 = ((const block_q6_0_x8*)vbq + kbx)->b + ib32;
  const int32_t* q8 = (const int*)bq8_1[ib32].qs;
  int sumi = 0;
  for (int j = 0; j < 4; ++j) {
    const int2 v = iqk_q6_0_values(bq6, j);
    sumi = __dp4a(v.x, q8[j + 0], sumi);
    sumi = __dp4a(v.y, q8[j + 4], sumi);
  }
  *result += __half2float(bq6->d) * __low2float(bq8_1[ib32].ds) * sumi;
}

// Q8_KV: a thread takes 32 of the row's int8 values, the scale is the float the row starts with.
static __device__ __forceinline__ void vec_dot_q8_kv_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result) {
  const float scale = *(const float*)vbq;
  const block_q8_kv* bq8 = (const block_q8_kv*)((const char*)vbq + Q8_KV_ROW_META) + kbx;

  // iqs is 0...28
  const int ib32 = iqs / 4;
  const int32_t* q8 = (const int*)bq8_1[ib32].qs;
  const int32_t* v = (const int*)bq8->qs + 8 * ib32;
  int sumi = 0;
  for (int j = 0; j < 8; ++j) {
    sumi = __dp4a(v[j], q8[j], sumi);
  }
  *result += scale * __low2float(bq8_1[ib32].ds) * sumi;
}

// IQ1_S_R4: a thread takes one block of 32 values of the row: four codebook entries of 8 values.
static __device__ __forceinline__ void vec_dot_iq1_s_r4_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result) {
  const float d = __half2float(*(const half*)vbq);

  // iqs is 0...28
  const int ib32 = iqs / 4;
  const block_iq1_s_r4_row* bq1 = ((const block_iq1_s_r4_x8*)((const char*)vbq + IQ1_S_R4_ROW_META) + kbx)->b + ib32;
  const int32_t* q8 = (const int*)bq8_1[ib32].qs;
  const uint32_t qh = bq1->qh;
  const bool minus = qh & 0x8000;
  int sumi = 0;
  for (int i = 0; i < 4; ++i) {
    const int2 v = iqk_iq1_r4_values(bq1->qs[i] | (((qh >> 3 * i) & 7) << 8), minus);
    sumi = __dp4a(v.x, q8[2 * i + 0], sumi);
    sumi = __dp4a(v.y, q8[2 * i + 1], sumi);
  }
  *result += iqk_iq1_s_r4_scale(d, qh) * __low2float(bq8_1[ib32].ds) * sumi;
}

// IQ1_M_R4: a thread takes one block of 32 values of the row: two runs of 16, each two codebook
// entries of 8 values with their own shift sign and one 4-bit scale.
static __device__ __forceinline__ void vec_dot_iq1_m_r4_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result) {
  const float d = __half2float(*(const half*)vbq);

  // iqs is 0...28
  const int ib32 = iqs / 4;
  const block_iq1_m_r4_row* bq1 = ((const block_iq1_m_r4_x8*)((const char*)vbq + IQ1_M_R4_ROW_META) + kbx)->b + ib32;
  const int32_t* q8 = (const int*)bq8_1[ib32].qs;
  int sumi[2] = {0, 0};
  for (int r = 0; r < 2; ++r) {
    const int qh = bq1->qh[r];
    const int2 v1 = iqk_iq1_r4_values(bq1->qs[2 * r + 0] | ((qh & 0x07) << 8), qh & 0x08);
    const int2 v2 = iqk_iq1_r4_values(bq1->qs[2 * r + 1] | ((qh & 0x70) << 4), qh & 0x80);
    sumi[r] = __dp4a(v1.x, q8[4 * r + 0], __dp4a(v1.y, q8[4 * r + 1], 0));
    sumi[r] = __dp4a(v2.x, q8[4 * r + 2], __dp4a(v2.y, q8[4 * r + 3], sumi[r]));
  }
  const int ls = (bq1->scales & 0xf) * sumi[0] + (bq1->scales >> 4) * sumi[1];
  *result += 0.125f * d * __low2float(bq8_1[ib32].ds) * ls;
}

// Q8_K_R8: a thread takes 32 of the block's int8 values, the scale is the half the block starts
// with. The values sit two bytes into a 258-byte block: read as 16-bit words.
static __device__ __forceinline__ void vec_dot_q8_k_r8_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result) {
  const block_q8_k_r8_row* bq8 = (const block_q8_k_r8_row*)vbq + kbx;

  // iqs is 0...28
  const int ib32 = iqs / 4;
  const int32_t* q8 = (const int*)bq8_1[ib32].qs;
  const uint16_t* v = (const uint16_t*)bq8->qs + 16 * ib32;
  int sumi = 0;
  for (int j = 0; j < 8; ++j) {
    sumi = __dp4a(static_cast<int>(v[2 * j + 0] | (uint32_t(v[2 * j + 1]) << 16)), q8[j], sumi);
  }
  *result += __half2float(bq8->d) * __low2float(bq8_1[ib32].ds) * sumi;
}

// IQ2_BN: a thread takes 32 values, half a block of 64: two of its quarters of 16.
static __device__ __forceinline__ void vec_dot_iq2_bn_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result) {
  const float scale = *(const float*)vbq;

  // iqs is 0...28
  const int ib32 = iqs / 4;
  const block_iq2_bn* bq2 = ((const block_iq2_bn_x4*)((const char*)vbq + IQ2_BN_ROW_META) + kbx)->b + ib32 / 2;
  const int q = 2 * (ib32 % 2);
  const int32_t* q8 = (const int*)bq8_1[ib32].qs;
  int sumi = 0;
  for (int j = 0; j < 4; ++j) {
    sumi = __dp4a(iqk_iq2_bn_values(bq2, q + 0, j), q8[j + 0], sumi);
    sumi = __dp4a(iqk_iq2_bn_values(bq2, q + 1, j), q8[j + 4], sumi);
  }
  *result += scale * __low2float(bq8_1[ib32].ds) * sumi;
}

// IQ1_BN: a thread takes 32 values, half a block of 64: two of its runs of 16.
static __device__ __forceinline__ void vec_dot_iq1_bn_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result) {
  const float scale = __half2float(*(const half*)vbq);

  // iqs is 0...28
  const int ib32 = iqs / 4;
  const block_iq1_bn* bq1 = ((const block_iq1_bn_x4*)((const char*)vbq + IQ1_BN_ROW_META) + kbx)->b + ib32 / 2;
  const int32_t* q8 = (const int*)bq8_1[ib32].qs;
  int sumi = 0;
  for (int l = 0; l < 2; ++l) {
    int val[4];
    iqk_iq1_bn_values(bq1, 2 * (ib32 % 2) + l, val);
    for (int j = 0; j < 4; ++j) {
      sumi = __dp4a(val[j], q8[4 * l + j], sumi);
    }
  }
  *result += scale * __low2float(bq8_1[ib32].ds) * sumi;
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
    const int token_stride,
    const int expert_lo,
    const int expert_hi) {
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
  // a route of another cold group (outside [expert_lo, expert_hi)) is left as it is
  if (expert < expert_lo || expert >= expert_hi) {
    return;
  }

  const int blocks_per_row = ncols / QK_K;
  const int blocks_per_warp = vdr * WARP_SIZE / qi;
  const int64_t row_size = row_meta + (int64_t)blocks_per_row * sizeof(block_q_t);
  const void* x = (const char*)vx + ((int64_t)(expert - expert_lo) * nrows + row) * row_size;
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

#define SGLANG_MOE_VEC_IQK_LAUNCHER(name, block, meta, dot)                              \
  template <typename scalar_t>                                                           \
  static void name(                                                                      \
      const void* vx,                                                                    \
      const void* vy,                                                                    \
      scalar_t* dst,                                                                     \
      const int* topk_ids,                                                               \
      const int top_k,                                                                   \
      const int tokens,                                                                  \
      const int ncols,                                                                   \
      const int nrows,                                                                   \
      const int token_stride,                                                            \
      cudaStream_t stream,                                                               \
      const int expert_lo,                                                               \
      const int expert_hi) {                                                             \
    const int block_num_y = (nrows + GGML_CUDA_MMV_Y - 1) / GGML_CUDA_MMV_Y;             \
    const dim3 block_nums(block_num_y, 1, tokens * top_k);                               \
    const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);                                \
    moe_vec_iqk<scalar_t, block, meta, 4, dot><<<block_nums, block_dims, 0, stream>>>(   \
        vx, vy, dst, topk_ids, top_k, ncols, nrows, token_stride, expert_lo, expert_hi); \
  }

SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_iq4_ks_q8_1_cuda, block_iq4_ks, IQ4_KS_ROW_META, vec_dot_iq4_ks_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_iq2_ks_q8_1_cuda, block_iq2_ks, IQ2_KS_ROW_META, vec_dot_iq2_ks_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_iq4_kss_q8_1_cuda, block_iq4_kss, IQ4_KSS_ROW_META, vec_dot_iq4_kss_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_iq5_ks_q8_1_cuda, block_iq5_ks, IQ5_KS_ROW_META, vec_dot_iq5_ks_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_iq4_kt_q8_1_cuda, block_iq4_kt, IQK_KT_ROW_META, vec_dot_iq4_kt_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_iq3_ks_q8_1_cuda, block_iq3_ks, IQ3_KS_ROW_META, vec_dot_iq3_ks_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_iq2_kl_q8_1_cuda, block_iq2_kl, IQ2_KL_ROW_META, vec_dot_iq2_kl_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_iq2_k_q8_1_cuda, block_iq2_k, IQ2_K_ROW_META, vec_dot_iq2_k_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_iq3_k_q8_1_cuda, block_iq3_k, IQ3_K_ROW_META, vec_dot_iq3_k_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_iq4_k_q8_1_cuda, block_iq4_k, IQ4_K_ROW_META, vec_dot_iq4_k_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_iq5_k_q8_1_cuda, block_iq5_k, IQ5_K_ROW_META, vec_dot_iq5_k_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_iq6_k_q8_1_cuda, block_iq6_k, IQ6_K_ROW_META, vec_dot_iq6_k_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_iq1_kt_q8_1_cuda, block_iq1_kt, IQK_KT_ROW_META, vec_dot_iq1_kt_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_iq2_kt_q8_1_cuda, block_iq2_kt, IQK_KT_ROW_META, vec_dot_iq2_kt_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_iq3_kt_q8_1_cuda, block_iq3_kt, IQK_KT_ROW_META, vec_dot_iq3_kt_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_q6_0_q8_1_cuda, block_q6_0_x8, Q6_0_ROW_META, vec_dot_q6_0_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_q8_kv_q8_1_cuda, block_q8_kv, Q8_KV_ROW_META, vec_dot_q8_kv_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_iq1_s_r4_q8_1_cuda, block_iq1_s_r4_x8, IQ1_S_R4_ROW_META, vec_dot_iq1_s_r4_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_iq1_m_r4_q8_1_cuda, block_iq1_m_r4_x8, IQ1_M_R4_ROW_META, vec_dot_iq1_m_r4_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_q8_k_r8_q8_1_cuda, block_q8_k_r8_row, Q8_K_R8_ROW_META, vec_dot_q8_k_r8_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_iq2_bn_q8_1_cuda, block_iq2_bn_x4, IQ2_BN_ROW_META, vec_dot_iq2_bn_q8_1)
SGLANG_MOE_VEC_IQK_LAUNCHER(moe_vec_iq1_bn_q8_1_cuda, block_iq1_bn_x4, IQ1_BN_ROW_META, vec_dot_iq1_bn_q8_1)

#undef SGLANG_MOE_VEC_IQK_LAUNCHER
