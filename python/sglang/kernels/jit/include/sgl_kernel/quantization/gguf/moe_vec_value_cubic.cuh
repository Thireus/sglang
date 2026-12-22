// SPDX-License-Identifier: MIT
//
// The dot products of the vector kernels for IQ5_K, IQ6_K and IQ5_KS (vec_dot_iq5_k_q8_1,
// vec_dot_iq6_k_q8_1 and vec_dot_iq5_ks_q8_1 of moe_vec_iqk.cuh, ported from ik_llama.cpp) with
// the int8 values computed (iqk_value_cubic.cuh) where those read a table in global memory. The
// values a thread takes, the integer sums and the float expression are those of moe_vec_iqk.cuh,
// so the results are the same bits.
//
// The build of a module of one of the three types lists this header in front of the module's own
// source (kernels/ops/moe/gguf_value_cubic.py): from here on the names of the three products, and
// of the single-route launchers that carry them, stand for the ones below. No other module
// includes this file, so the cached builds of the other types stay valid.
#pragma once

#include <sgl_kernel/quantization/gguf/ggml-common.h>
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/quantization/gguf/iqk_value_cubic.cuh>
#include <sgl_kernel/quantization/gguf/moe_vec_iqk.cuh>

#include <cstdint>

namespace sglang {
namespace gguf {

static __device__ __forceinline__ void vec_dot_iq5_ks_q8_1_cubic(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result) {
  const float scale = *(const float*)vbq;
  const block_iq5_ks* bq5 = (const block_iq5_ks*)((const char*)vbq + sizeof(float)) + kbx;

  const int i4 = iqs / 4;  // 0...7: sub-blocks 2 * (i4 / 2) and 2 * (i4 / 2) + 1, their half i4 % 2

  const int32_t* q8_1 = (const int*)bq8_1[2 * (i4 / 2) + 0].qs + 4 * (i4 % 2);
  const int32_t* q8_2 = (const int*)bq8_1[2 * (i4 / 2) + 1].qs + 4 * (i4 % 2);
  const uint32_t* q4 = (const uint32_t*)bq5->qs + 8 * (i4 / 2) + 4 * (i4 % 2);
  const uint32_t* qh = (const uint32_t*)bq5->qh + 4 * (i4 % 2);
  const uint8_t s1 = bq5->scales[2 * (i4 / 2) + 0];
  const uint8_t s2 = bq5->scales[2 * (i4 / 2) + 1];
  int sumi1 = 0, sumi2 = 0;
  for (int j = 0; j < 4; ++j) {
    const int2 v = iqk_iq5_values(q4[j], qh[j] >> 2 * (i4 / 2), s1 & 1, s2 & 1);
    sumi1 = __dp4a(v.x, q8_1[j], sumi1);
    sumi2 = __dp4a(v.y, q8_2[j], sumi2);
  }
  const int ls1 = (s1 & 254) - 127;
  const int ls2 = (s2 & 254) - 127;
  *result += scale * (__low2float(bq8_1[2 * (i4 / 2) + 0].ds) * sumi1 * ls1 +
                      __low2float(bq8_1[2 * (i4 / 2) + 1].ds) * sumi2 * ls2);
}

static __device__ __forceinline__ void vec_dot_iq5_k_q8_1_cubic(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result) {
  const block_iq5_k* bq5 = (const block_iq5_k*)vbq + kbx;

  const int i4 = iqs / 4;  // 0...7: 16-value sub-blocks 4 * (i4 / 2) + i4 % 2 and that plus 2

  const int32_t* q8_1 = (const int*)bq8_1[2 * (i4 / 2) + 0].qs + 4 * (i4 % 2);
  const int32_t* q8_2 = (const int*)bq8_1[2 * (i4 / 2) + 1].qs + 4 * (i4 % 2);
  const uint32_t* q4 = (const uint32_t*)bq5->qs + 8 * (i4 / 2) + 4 * (i4 % 2);
  const uint32_t* qh = (const uint32_t*)bq5->qh + 4 * (i4 % 2);
  const uint32_t extra = bq5->extra >> (4 * (i4 / 2) + (i4 % 2));
  int sumi1 = 0, sumi2 = 0;
  for (int j = 0; j < 4; ++j) {
    const int2 v = iqk_iq5_values(q4[j], qh[j] >> 2 * (i4 / 2), extra & 1, (extra >> 2) & 1);
    sumi1 = __dp4a(v.x, q8_1[j], sumi1);
    sumi2 = __dp4a(v.y, q8_2[j], sumi2);
  }
  const float d5 = __half2float(bq5->d);
  const uint8_t sh = bq5->scales_h[i4 / 2] >> 2 * (i4 % 2);
  const int ls1 = (((bq5->scales_l[2 * (i4 / 2) + 0] >> 4 * (i4 % 2)) & 0xf) | ((sh << 4) & 0x30)) - 32;
  const int ls2 = (((bq5->scales_l[2 * (i4 / 2) + 1] >> 4 * (i4 % 2)) & 0xf) | ((sh << 0) & 0x30)) - 32;
  *result += d5 * (__low2float(bq8_1[2 * (i4 / 2) + 0].ds) * sumi1 * ls1 +
                   __low2float(bq8_1[2 * (i4 / 2) + 1].ds) * sumi2 * ls2);
}

static __device__ __forceinline__ void vec_dot_iq6_k_q8_1_cubic(
    const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1, const int& kbx, const int& iqs, float* result) {
  const block_iq6_k* bq6 = (const block_iq6_k*)vbq + kbx;

  const int i4 = iqs / 4;  // 0...7: 16-value sub-blocks 4 * (i4 / 2) + i4 % 2 and that plus 2

  const int32_t* q8_1 = (const int*)bq8_1[2 * (i4 / 2) + 0].qs + 4 * (i4 % 2);
  const int32_t* q8_2 = (const int*)bq8_1[2 * (i4 / 2) + 1].qs + 4 * (i4 % 2);
  const uint32_t* q4 = (const uint32_t*)bq6->qs + 8 * (i4 / 2) + 4 * (i4 % 2);
  const uint32_t* qh = (const uint32_t*)bq6->qh + 8 * (i4 / 4) + 4 * (i4 % 2);
  const uint32_t extra = bq6->extra >> (4 * (i4 / 2) + (i4 % 2));
  int sumi1 = 0, sumi2 = 0;
  for (int j = 0; j < 4; ++j) {
    const int2 v = iqk_iq6_values(q4[j], qh[j] >> 4 * ((i4 / 2) % 2), extra & 1, (extra >> 2) & 1);
    sumi1 = __dp4a(v.x, q8_1[j], sumi1);
    sumi2 = __dp4a(v.y, q8_2[j], sumi2);
  }
  const float d6 = __half2float(bq6->d);
  *result += d6 * (__low2float(bq8_1[2 * (i4 / 2) + 0].ds) * sumi1 * bq6->scales[4 * (i4 / 2) + (i4 % 2)] +
                   __low2float(bq8_1[2 * (i4 / 2) + 1].ds) * sumi2 * bq6->scales[4 * (i4 / 2) + (i4 % 2) + 2]);
}

// The single-route launchers of moe_vec_iqk.cuh on the products above.
#define SGLANG_MOE_VEC_CUBIC_LAUNCHER(name, block, meta, dot)                            \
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

SGLANG_MOE_VEC_CUBIC_LAUNCHER(moe_vec_iq5_ks_q8_1_cubic_cuda, block_iq5_ks, IQ5_KS_ROW_META, vec_dot_iq5_ks_q8_1_cubic)
SGLANG_MOE_VEC_CUBIC_LAUNCHER(moe_vec_iq5_k_q8_1_cubic_cuda, block_iq5_k, IQ5_K_ROW_META, vec_dot_iq5_k_q8_1_cubic)
SGLANG_MOE_VEC_CUBIC_LAUNCHER(moe_vec_iq6_k_q8_1_cubic_cuda, block_iq6_k, IQ6_K_ROW_META, vec_dot_iq6_k_q8_1_cubic)

#undef SGLANG_MOE_VEC_CUBIC_LAUNCHER

}  // namespace gguf
}  // namespace sglang

#define vec_dot_iq5_ks_q8_1 vec_dot_iq5_ks_q8_1_cubic
#define vec_dot_iq5_k_q8_1 vec_dot_iq5_k_q8_1_cubic
#define vec_dot_iq6_k_q8_1 vec_dot_iq6_k_q8_1_cubic
#define moe_vec_iq5_ks_q8_1_cuda moe_vec_iq5_ks_q8_1_cubic_cuda
#define moe_vec_iq5_k_q8_1_cuda moe_vec_iq5_k_q8_1_cubic_cuda
#define moe_vec_iq6_k_q8_1_cuda moe_vec_iq6_k_q8_1_cubic_cuda
