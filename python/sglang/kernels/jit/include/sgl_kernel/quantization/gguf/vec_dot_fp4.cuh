// SPDX-License-Identifier: MIT
//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// The dot products of the FP4 types MXFP4 (39) and NVFP4_KS (168) with Q8_1 activations in the GGUF
// vector kernels, after ik_llama.cpp's vec_dot_mxfp4_q8_1 (ggml-cuda/vecdotq.cuh) and
// vec_dot_nvfp4_ks_q8_1 (template-instances/mmvq-instance-nvfp4_ks.cu): integer sums of the codes'
// int8 values with the 8-bit activations, one a scale. A thread takes 32 values of a 256-value step.
#pragma once

#include "fp4_codes.cuh"
#include "moe_vec.cuh"

static __device__ __forceinline__ void vec_dot_mxfp4_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result) {
  const char* step = (const char*)vbq + (int64_t)kbx * sizeof(block_mxfp4_x8);

  // iqs is 0...28
  const int ib32 = iqs / 4;
  const int32_t* q8 = (const int*)bq8_1[ib32].qs;
  uint32_t q4[4];
  mxfp4_code_words(step, ib32, q4);
  int sumi = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int2 v = fp4_int8_values(q4[j]);
    sumi = __dp4a(v.x, q8[j + 0], sumi);
    sumi = __dp4a(v.y, q8[j + 4], sumi);
  }
  const float d = fp4_e8m0_half(((const uint8_t*)step)[17 * ib32]);
  *result += d * __low2float(bq8_1[ib32].ds) * sumi;
}

static __device__ __forceinline__ void vec_dot_nvfp4_ks_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result) {
  const float* row_scale = (const float*)vbq;

  // iqs is 0...28
  const int ib32 = iqs / 4;
  const block_nvfp4* bq4 = ((const block_nvfp4_x4*)(row_scale + 1) + kbx)->b + ib32 / 2;
  const int half = ib32 % 2;
  const int32_t* q8 = (const int*)bq8_1[ib32].qs;
  const uint32_t* q4 = bq4->qs + 4 * half;
  const uint32_t scales = bq4->d >> (16 * half);
  float sumf = 0;
#pragma unroll
  for (int l = 0; l < 2; ++l) {
    const int2 v1 = fp4_int8_values(q4[2 * l + 0]);
    const int2 v2 = fp4_int8_values(q4[2 * l + 1]);
    int sumi = __dp4a(v1.x, q8[4 * l + 0], 0);
    sumi = __dp4a(v2.x, q8[4 * l + 1], sumi);
    sumi = __dp4a(v1.y, q8[4 * l + 2], sumi);
    sumi = __dp4a(v2.y, q8[4 * l + 3], sumi);
    sumf += fp4_ue4m3(scales >> (8 * l)) * sumi;
  }
  *result += (row_scale[0] * (0.5f * __low2float(bq8_1[ib32].ds))) * sumf;
}
