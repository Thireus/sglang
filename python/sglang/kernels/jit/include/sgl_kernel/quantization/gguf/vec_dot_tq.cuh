// SPDX-License-Identifier: MIT
//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// The dot product of a row of a Gyro trellis type (tq_types.cuh) with a Q8_1 activation row, for the
// GGUF vector kernels (moe_vec_iqk.cuh and vec_rows.cuh, whose thread layout it follows: a thread
// takes 32 of a step's 256 values, its first word is iqs of 32). After vec_dot_tq_q8_1 of
// ik_llama.cpp 789e8921 (ggml-cuda/tq.cuh): the same int8 values and scales; a thread there takes 16
// values, so the integer sum of 32 values is two fp32 terms there and one here.
#pragma once

#include "moe_vec_iqk.cuh"
#include "tq_types.cuh"

namespace sglang {
namespace gguf {

template <int kQuantType>
static __device__ __forceinline__ void vec_dot_tq_q8_1(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result) {
  const TqStepOf<kQuantType>* step = (const TqStepOf<kQuantType>*)vbq + kbx;

  // iqs is 0...28
  const int ib32 = iqs / 4;
  const int32_t* q8 = (const int*)bq8_1[ib32].qs;
  int v[8];
  step->values(ib32, tq_codebook_i8, v);
  int sumi = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    sumi = __dp4a(v[j], q8[j], sumi);
  }
  *result += step->scale(ib32 / 4) * (__low2float(bq8_1[ib32].ds) * kTqI8Scale) * (float)sumi;
}

}  // namespace gguf
}  // namespace sglang
