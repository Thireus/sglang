// SPDX-License-Identifier: MIT
//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// The dot products of the rows of r16_types.cuh with a Q8_1 activation row, for the GGUF vector
// kernels (moe_vec_iqk.cuh and vec_rows.cuh, whose thread layout they follow: a thread takes 32
// of a block's 256 values, its first word is iqs of 32).
#pragma once

#include "moe_vec_iqk.cuh"
#include "r16_types.cuh"

namespace sglang {
namespace gguf {

// Q8_K_R16: Q8_K_R8's product with a float scale and the codes' top bits flipped.
static __device__ __forceinline__ void vec_dot_q8_k_r16_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result) {
  const block_q8_k_r16_row* bq8 = (const block_q8_k_r16_row*)vbq + kbx;

  // iqs is 0...28
  const int ib32 = iqs / 4;
  const int32_t* q8 = (const int*)bq8_1[ib32].qs;
  int sumi = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    sumi = __dp4a(q8_k_r16_values(bq8, 8 * ib32 + j), q8[j], sumi);
  }
  *result += bq8->d * __low2float(bq8_1[ib32].ds) * sumi;
}

// IQ3_KS_R16: vec_dot_iq3_ks_q8_1 with the float row scale (the same integer sums, the same
// float expression): a thread takes 8 values of each of four 32-value sub-blocks.
static __device__ __forceinline__ void vec_dot_iq3_ks_r16_q8_1(
    const void* __restrict__ vbq,
    const block_q8_1* __restrict__ bq8_1,
    const int& kbx,
    const int& iiqs,
    float* result) {
  const float d = iq3_ks_r16_row_scale(vbq);
  const block_iq3_ks* bq3 = (const block_iq3_ks*)((const char*)vbq + IQ3_KS_R16_ROW_META) + kbx;

  const int iqs = iiqs / 4;
  const int ib128 = iqs / 4;  // 0 or 1: values 0...127 or 128...255
  const int il8 = iqs % 4;    // 0...3: values 8 * il8 ... 8 * il8 + 7 of each 32-value sub-block

  const uint16_t* ql = (const uint16_t*)bq3->qs + 16 * ib128 + 4 * il8;
  const uint16_t* qh = (const uint16_t*)bq3->qh + 4 * il8;

  // the codebook pages of the four sub-blocks at bits 3 and 7 of the codes' bytes
  const uint16_t extra = bq3->extra >> 4 * ib128;
  const uint32_t extra_v = uint32_t(extra >> 8) * 0x01010101;
  const uint32_t extra32_1 = ((extra_v << 3) & 0x08080808) | ((extra_v << 5) & 0x80808080);
  const uint32_t extra32_2 = ((extra_v << 2) & 0x08080808) | ((extra_v << 4) & 0x80808080);

  int sumi[4] = {0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint32_t vl = ql[2 * i + 0] | (uint32_t(ql[2 * i + 1]) << 16);
    const uint32_t vh = (qh[2 * i + 0] | (uint32_t(qh[2 * i + 1]) << 16)) >> 4 * ib128;

    const uint32_t val1 = ((vl >> 0) & 0x33333333) | extra32_1 | ((vh << 2) & 0x04040404) | ((vh << 4) & 0x40404040);
    const uint32_t val2 = ((vl >> 2) & 0x33333333) | extra32_2 | ((vh << 1) & 0x04040404) | ((vh << 3) & 0x40404040);
    const int2 v1 = iqk_get_int_from_table_16(val1, iqk_iq3nl_values);
    const int2 v2 = iqk_get_int_from_table_16(val2, iqk_iq3nl_values);

    const int* q8 = (const int*)bq8_1[4 * ib128 + 0].qs + 2 * il8 + i;
    constexpr int kNext = sizeof(block_q8_1) / 4;
    sumi[0] = __dp4a(v1.x, q8[0 * kNext], sumi[0]);
    sumi[1] = __dp4a(v2.x, q8[1 * kNext], sumi[1]);
    sumi[2] = __dp4a(v1.y, q8[2 * kNext], sumi[2]);
    sumi[3] = __dp4a(v2.y, q8[3 * kNext], sumi[3]);
  }
  const uint16_t* sl16 = (const uint16_t*)bq3->scales;
  const int32_t aux32 = __vsub4(((sl16[0] | (uint32_t(sl16[1]) << 16)) >> 4 * ib128) & 0x0f0f0f0f, 0x10101010);
  const int8_t* a8 = (const int8_t*)&aux32;
  *result += d * (__low2float(bq8_1[4 * ib128 + 0].ds) * (a8[0] + ((extra << 4) & 0x10)) * sumi[0] +
                  __low2float(bq8_1[4 * ib128 + 1].ds) * (a8[1] + ((extra << 3) & 0x10)) * sumi[1] +
                  __low2float(bq8_1[4 * ib128 + 2].ds) * (a8[2] + ((extra << 2) & 0x10)) * sumi[2] +
                  __low2float(bq8_1[4 * ib128 + 3].ds) * (a8[3] + ((extra << 1) & 0x10)) * sumi[3]);
}

}  // namespace gguf
}  // namespace sglang
