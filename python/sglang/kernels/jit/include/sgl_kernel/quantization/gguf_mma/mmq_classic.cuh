// SPDX-License-Identifier: MIT
//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// int8 tensor-core matmul (MMQ) for ggml's classic types, on the kernel of mmq_id.cuh: tile
// loaders and MmqTraits for Q4_0 (2), Q4_1 (3), Q5_0 (6), Q5_1 (7), Q8_0 (8), Q2_K (10),
// Q3_K (11), Q4_K (12), Q5_K (13), Q6_K (14), IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ1_S (19),
// IQ4_NL (20), IQ3_S (21), IQ4_XS (23) and IQ1_M (29).
// Ported from ik_llama.cpp 77183881 ggml/src/ggml-cuda/mmq.cuh (the int8-MMA branches of
// load_tiles_q4_0 ... load_tiles_iq4_xs, vec_dot_q8_1_q8_1_mma, vec_dot_q2_K_q8_1_mma) and
// quantize.cu (quantize_mmq_q8_1_row, the block sums of the DS4 layout).
//
// Changes from ik:
//   - a tile is one step of 256 values a row, as in mmq_id.cuh: a type with blocks of 32 values
//     reads eight of them a step;
//   - the scales are fp32 in the tile. ik multiplies a K-quant's block scale by its sub-block
//     scale (and min) in fp16 (Q2_K, Q4_K, Q5_K, IQ1_S), which rounds a 17-bit product to 11
//     bits; here the product is the fp32 one the dequantiser computes;
//   - Q6_K takes the block-16 tile and product of IQ2_S (16 fp32 scales a row, the block scale
//     times the int8 sub-block scale) instead of ik's Q6_K tile with integer scales;
//   - the types whose values carry an offset the int8 tile cannot hold (Q4_1, Q5_1, Q4_K, Q5_K:
//     a scale and a min a 32 values) read the sum of the 8-bit activations of the same 32
//     values from the activation block (quantize_mmq_q8_1_ds4: a half scale and the int16 sum
//     where the D4 layout has an fp32 scale; ik stores the scale times the sum as a half). The
//     offset is then applied to the values the products see, never to the unrounded input;
//   - Q2_K (a scale and a min a 16 values) takes the D4 layout and sums the 8-bit activations
//     of each 16 values with a product against a tile of ones (ik does so for a quarter of them
//     and reads the others from its D2S6 layout);
//   - IQ1_S and IQ1_M hold their values in eighths (8 g + 1 or 8 g - 1, g in -1, 0, 1), as the
//     row-group formats do in mmq_id.cuh: no offset is left, and IQ1_M (no MMQ in ik) takes
//     the block-16 tile with a scale a 16 values;
//   - IQ3_S reads its grid values (1, 3, ... 15, ggml's iq3s_grid) from the table of
//     ggml-common.h, which holds four times the value;
//   - IQ2_XS takes the dequant-exact block-16 path only (ik's requant loader
//     load_tiles_iq2_xs_q8 re-rounds the weights and is not ported), as Q3_K does.
#pragma once

#include <sgl_kernel/quantization/gguf_mma/mmq_id.cuh>

#include <cstdint>
#include <type_traits>

#define GGML_TYPE_Q4_0_ID 2
#define GGML_TYPE_Q4_1_ID 3
#define GGML_TYPE_Q5_0_ID 6
#define GGML_TYPE_Q5_1_ID 7
#define GGML_TYPE_Q8_0_ID 8
#define GGML_TYPE_Q2_K_ID 10
#define GGML_TYPE_Q3_K_ID 11
#define GGML_TYPE_Q4_K_ID 12
#define GGML_TYPE_Q5_K_ID 13
#define GGML_TYPE_Q6_K_ID 14
#define GGML_TYPE_IQ2_XXS_ID 16
#define GGML_TYPE_IQ2_XS_ID 17
#define GGML_TYPE_IQ3_XXS_ID 18
#define GGML_TYPE_IQ1_S_ID 19
#define GGML_TYPE_IQ4_NL_ID 20
#define GGML_TYPE_IQ3_S_ID 21
#define GGML_TYPE_IQ4_XS_ID 23
#define GGML_TYPE_IQ1_M_ID 29

namespace sglang {
namespace gguf_mma {

// 64 words of int8 values, 16 (scale, min) fp32 pairs (one a 16 values), 4 words of padding.
constexpr int kTileXK_Q2_K = 2 * kTileNeK + kTileNeK + 4;
static_assert(kTileXK_Q2_K % 8 == 4, "Wrong padding.");

// ----------------------------------------------------------------------------------------------
// The activation block of the types with a min: the 16 header bytes of block_q8_1_mmq hold, a
// 32 values, the scale as a half (the value the D4 layout stores as fp32) and the sum of the 32
// int8 values (at most 32 x 127 in size).

struct mmq_ds {
  half d;
  int16_t s;
};
static_assert(sizeof(mmq_ds) == sizeof(float), "one header word a 32 values");

// x [nrows, k] row-major -> y [k / 128][nrows] block_q8_1_mmq with mmq_ds headers. k % 128 == 0.
// The int8 values and the scale are those of quantize_mmq_q8_1_d4.
template <typename scalar_t>
__global__ void
quantize_mmq_q8_1_ds4(const scalar_t* __restrict__ x, block_q8_1_mmq* __restrict__ y, const int k, const int nrows) {
  const int ix0 = (blockDim.x * blockIdx.y + threadIdx.x) * 4;
  if (ix0 >= k) {
    return;  // k % 128 == 0: whole warps leave together
  }
  const int64_t row = blockIdx.x;  // rows on x: tokens * top_k may exceed 65535
  const scalar_t* xr = x + row * k + ix0;
  const float x0 = static_cast<float>(xr[0]);
  const float x1 = static_cast<float>(xr[1]);
  const float x2 = static_cast<float>(xr[2]);
  const float x3 = static_cast<float>(xr[3]);

  float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
#pragma unroll
  for (int mask = 4; mask > 0; mask >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, mask, 32));
  }

  const float d = amax / 127;
  char4 q;
  q.x = amax == 0.0f ? 0 : roundf(x0 / d);
  q.y = amax == 0.0f ? 0 : roundf(x1 / d);
  q.z = amax == 0.0f ? 0 : roundf(x2 / d);
  q.w = amax == 0.0f ? 0 : roundf(x3 / d);

  int sum_q = int(q.x) + int(q.y) + int(q.z) + int(q.w);
#pragma unroll
  for (int mask = 4; mask > 0; mask >>= 1) {
    sum_q += __shfl_xor_sync(0xFFFFFFFF, sum_q, mask, 32);
  }

  const int64_t ib = (int64_t)(ix0 / 128) * nrows + row;
  const int iqs = ix0 % 128;
  reinterpret_cast<char4*>(y[ib].qs)[iqs / 4] = q;
  if (iqs % 32 == 0) {
    mmq_ds ds;
    ds.d = __float2half(d);
    ds.s = static_cast<int16_t>(sum_q);
    reinterpret_cast<mmq_ds*>(y[ib].d4)[iqs / 32] = ds;
  }
}

template <typename scalar_t>
static void quantize_mmq_q8_1_ds4_cuda(const scalar_t* x, void* y, const int k, const int nrows, cudaStream_t stream) {
  const dim3 grid(nrows, (k / 4 + kQuantizeMmqBlock - 1) / kQuantizeMmqBlock, 1);
  quantize_mmq_q8_1_ds4<scalar_t><<<grid, kQuantizeMmqBlock, 0, stream>>>(x, (block_q8_1_mmq*)y, k, nrows);
}

// ----------------------------------------------------------------------------------------------
// Tile loaders (the contract of mmq_id.cuh: x points at the first row of the tile, stride is the
// row size in bytes, kbx0 the index of the 256-value step along K).

static __device__ __forceinline__ int unpack_scales_q45_K(const int* scales, const int ksc) {
  // ksc 0: sc0 ... sc3, 1: sc4 ... sc7, 2: m0 ... m3, 3: m4 ... m7
  return ((scales[(ksc % 2) + (ksc != 0)] >> (4 * (ksc & (ksc / 2)))) & 0x0F0F0F0F) |  // lower 4 bits
         ((scales[ksc / 2] >> (2 * (ksc % 2))) & 0x30303030);                          // upper 2 bits
}

// Q4_0: eight blocks of 32 values a step, the codes minus 8, the block's half scale.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_q4_0(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kbx = threadIdx.x / 4;
  const int kqsx = threadIdx.x % 4;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps) {
    int i = i0 + threadIdx.y;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_q4_0* bxi = (const block_q4_0*)(x + (int64_t)i * stride) + 8 * kbx0 + kbx;
    const int qs0 = mmq_get_int_b2(bxi->qs, kqsx);

    x_qs[i * kTileXK_Q8_0 + 8 * kbx + kqsx + 0] = __vsubss4((qs0 >> 0) & 0x0F0F0F0F, 0x08080808);
    x_qs[i * kTileXK_Q8_0 + 8 * kbx + kqsx + 4] = __vsubss4((qs0 >> 4) & 0x0F0F0F0F, 0x08080808);
  }

  const int kbxd = threadIdx.x % 8;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * 4) {
    int i = i0 + threadIdx.y * 4 + threadIdx.x / 8;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_q4_0* bxi = (const block_q4_0*)(x + (int64_t)i * stride) + 8 * kbx0 + kbxd;
    x_df[i * kTileXK_Q8_0 + kbxd] = __half2float(bxi->d);
  }
}

// Q5_0: as Q4_0 with the fifth bit from qh, the codes minus 16.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_q5_0(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kbx = threadIdx.x / 4;
  const int kqsx = threadIdx.x % 4;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps) {
    int i = i0 + threadIdx.y;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_q5_0* bxi = (const block_q5_0*)(x + (int64_t)i * stride) + 8 * kbx0 + kbx;
    const int ql = mmq_get_int_b2(bxi->qs, kqsx);
    const int qh = mmq_get_int_b2(bxi->qh, 0) >> (4 * kqsx);

    int qs0 = (ql >> 0) & 0x0F0F0F0F;
    qs0 |= (qh << 4) & 0x00000010;   // 0 ->  4
    qs0 |= (qh << 11) & 0x00001000;  // 1 -> 12
    qs0 |= (qh << 18) & 0x00100000;  // 2 -> 20
    qs0 |= (qh << 25) & 0x10000000;  // 3 -> 28
    qs0 = __vsubss4(qs0, 0x10101010);

    int qs1 = (ql >> 4) & 0x0F0F0F0F;
    qs1 |= (qh >> 12) & 0x00000010;  // 16 ->  4
    qs1 |= (qh >> 5) & 0x00001000;   // 17 -> 12
    qs1 |= (qh << 2) & 0x00100000;   // 18 -> 20
    qs1 |= (qh << 9) & 0x10000000;   // 19 -> 28
    qs1 = __vsubss4(qs1, 0x10101010);

    x_qs[i * kTileXK_Q8_0 + 8 * kbx + kqsx + 0] = qs0;
    x_qs[i * kTileXK_Q8_0 + 8 * kbx + kqsx + 4] = qs1;
  }

  const int kbxd = threadIdx.x % 8;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * 4) {
    int i = i0 + threadIdx.y * 4 + threadIdx.x / 8;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_q5_0* bxi = (const block_q5_0*)(x + (int64_t)i * stride) + 8 * kbx0 + kbxd;
    x_df[i * kTileXK_Q8_0 + kbxd] = __half2float(bxi->d);
  }
}

// Q8_0: the int8 values as they are.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_q8_0(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kbx = threadIdx.x / 8;
  const int kqsx = threadIdx.x % 8;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps) {
    int i = i0 + threadIdx.y;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_q8_0* bxi = (const block_q8_0*)(x + (int64_t)i * stride) + 8 * kbx0 + kbx;
    x_qs[i * kTileXK_Q8_0 + 0 + threadIdx.x] = mmq_get_int_b2(bxi[0].qs, kqsx);
    x_qs[i * kTileXK_Q8_0 + kTileNeK + threadIdx.x] = mmq_get_int_b2(bxi[4].qs, kqsx);
  }

  const int kbxd = threadIdx.x % 8;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * 4) {
    int i = i0 + threadIdx.y * 4 + threadIdx.x / 8;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_q8_0* bxi = (const block_q8_0*)(x + (int64_t)i * stride) + 8 * kbx0 + kbxd;
    x_df[i * kTileXK_Q8_0 + kbxd] = __half2float(bxi->d);
  }
}

// Q4_1: the codes 0 ... 15 and a (scale, min) pair a block of 32 values.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_q4_1(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_dm = (float*)(x_qs + 2 * kTileNeK);

  const int kbx = threadIdx.x / 4;
  const int kqsx = threadIdx.x % 4;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps) {
    int i = i0 + threadIdx.y;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_q4_1* bxi = (const block_q4_1*)(x + (int64_t)i * stride) + 8 * kbx0 + kbx;
    const int qs0 = mmq_get_int_b4(bxi->qs, kqsx);

    x_qs[i * kTileXK_Q3_K + 8 * kbx + kqsx + 0] = (qs0 >> 0) & 0x0F0F0F0F;
    x_qs[i * kTileXK_Q3_K + 8 * kbx + kqsx + 4] = (qs0 >> 4) & 0x0F0F0F0F;
  }

  const int kbxd = threadIdx.x % 8;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * 4) {
    int i = i0 + threadIdx.y * 4 + threadIdx.x / 8;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_q4_1* bxi = (const block_q4_1*)(x + (int64_t)i * stride) + 8 * kbx0 + kbxd;
    x_dm[i * kTileXK_Q3_K + 2 * kbxd + 0] = __low2float(bxi->dm);
    x_dm[i * kTileXK_Q3_K + 2 * kbxd + 1] = __high2float(bxi->dm);
  }
}

// Q5_1: as Q4_1 with the fifth bit from qh.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_q5_1(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_dm = (float*)(x_qs + 2 * kTileNeK);

  const int kbx = threadIdx.x / 4;
  const int kqsx = threadIdx.x % 4;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps) {
    int i = i0 + threadIdx.y;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_q5_1* bxi = (const block_q5_1*)(x + (int64_t)i * stride) + 8 * kbx0 + kbx;
    const int ql = mmq_get_int_b4(bxi->qs, kqsx);
    const int qh = mmq_get_int_b4(bxi->qh, 0) >> (4 * kqsx);

    int qs0 = (ql >> 0) & 0x0F0F0F0F;
    qs0 |= (qh << 4) & 0x00000010;   // 0 ->  4
    qs0 |= (qh << 11) & 0x00001000;  // 1 -> 12
    qs0 |= (qh << 18) & 0x00100000;  // 2 -> 20
    qs0 |= (qh << 25) & 0x10000000;  // 3 -> 28

    int qs1 = (ql >> 4) & 0x0F0F0F0F;
    qs1 |= (qh >> 12) & 0x00000010;  // 16 ->  4
    qs1 |= (qh >> 5) & 0x00001000;   // 17 -> 12
    qs1 |= (qh << 2) & 0x00100000;   // 18 -> 20
    qs1 |= (qh << 9) & 0x10000000;   // 19 -> 28

    x_qs[i * kTileXK_Q3_K + 8 * kbx + kqsx + 0] = qs0;
    x_qs[i * kTileXK_Q3_K + 8 * kbx + kqsx + 4] = qs1;
  }

  const int kbxd = threadIdx.x % 8;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * 4) {
    int i = i0 + threadIdx.y * 4 + threadIdx.x / 8;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_q5_1* bxi = (const block_q5_1*)(x + (int64_t)i * stride) + 8 * kbx0 + kbxd;
    x_dm[i * kTileXK_Q3_K + 2 * kbxd + 0] = __low2float(bxi->dm);
    x_dm[i * kTileXK_Q3_K + 2 * kbxd + 1] = __high2float(bxi->dm);
  }
}

// Q2_K: the codes 0 ... 3, and a 16 values the pair (block scale x 4-bit scale, minus the block
// min x 4-bit min).
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_q2_K(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_dm = (float*)(x_qs + 2 * kTileNeK);

  const int kqsx = threadIdx.x % 16;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * 2) {
    int i = i0 + threadIdx.y * 2 + threadIdx.x / 16;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_q2_K* bxi = (const block_q2_K*)(x + (int64_t)i * stride) + kbx0;
    const int x_ql_0 = mmq_get_int_b2(bxi->qs, kqsx);

#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const int k = (kqsx / 8) * 32 + l * 8 + kqsx % 8;
      x_qs[i * kTileXK_Q2_K + k] = (x_ql_0 >> (2 * l)) & 0x03030303;
    }

    const int sc_m = bxi->scales[kqsx];
    x_dm[i * kTileXK_Q2_K + 2 * kqsx + 0] = __low2float(bxi->dm) * (sc_m & 0x0F);
    x_dm[i * kTileXK_Q2_K + 2 * kqsx + 1] = -(__high2float(bxi->dm) * (sc_m >> 4));
  }
}

// Q3_K: the codes minus 4, the block scale x (6-bit scale - 32) a 16 values (the block-16 tile).
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_q3_K(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kqsx = threadIdx.x % 16;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * 2) {
    int i = i0 + threadIdx.y * 2 + threadIdx.x / 16;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_q3_K* bxi = (const block_q3_K*)(x + (int64_t)i * stride) + kbx0;

    const int x_ql_0 = mmq_get_int_b2(bxi->qs, kqsx);
    const int x_qh_0 = mmq_get_int_b2(bxi->hmask, kqsx % 8) >> (4 * (kqsx / 8));

#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const int k = (kqsx / 8) * 32 + l * 8 + kqsx % 8;

      const int x_ql_k = (x_ql_0 >> (2 * l)) & 0x03030303;
      const int x_qh_k = ((x_qh_0 >> l) << 2) & 0x04040404;

      x_qs[i * kTileXK_Q3_K + k] = __vsubss4(x_ql_k | x_qh_k, 0x04040404);
    }
  }

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * 8) {
    int i = i0 + threadIdx.y * 8 + threadIdx.x / 4;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_q3_K* bxi = (const block_q3_K*)(x + (int64_t)i * stride) + kbx0;

    const int ksc = threadIdx.x % 4;

    const int ksc_low = ksc % 2;
    const int shift_low = 4 * (ksc / 2);
    const int sc_low = (mmq_get_int_b2(bxi->scales, ksc_low) >> shift_low) & 0x0F0F0F0F;

    const int shift_high = 2 * ksc;
    const int sc_high = ((mmq_get_int_b2(bxi->scales, 2) >> shift_high) << 4) & 0x30303030;

    const int sc = __vsubss4(sc_low | sc_high, 0x20202020);
    const int8_t* sc8 = (const int8_t*)&sc;
    const float d = __half2float(bxi->d);

#pragma unroll
    for (int l = 0; l < 4; ++l) {
      x_df[i * kTileXK_Q3_K + 4 * ksc + l] = d * sc8[l];
    }
  }
}

// Q4_K: the codes 0 ... 15, and a 32 values the pair (block scale x 6-bit scale, minus the block
// min x 6-bit min).
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_q4_K(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_dm = (float*)(x_qs + 2 * kTileNeK);

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps) {
    int i = i0 + threadIdx.y;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_q4_K* bxi = (const block_q4_K*)(x + (int64_t)i * stride) + kbx0;
    const int qs0 = mmq_get_int_b4(bxi->qs, threadIdx.x);

    x_qs[i * kTileXK_Q3_K + 16 * (threadIdx.x / 8) + threadIdx.x % 8 + 0] = (qs0 >> 0) & 0x0F0F0F0F;
    x_qs[i * kTileXK_Q3_K + 16 * (threadIdx.x / 8) + threadIdx.x % 8 + 8] = (qs0 >> 4) & 0x0F0F0F0F;
  }

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * 16) {
    int i = i0 + threadIdx.y * 16 + threadIdx.x / 2;

    if (kWarps * 16 > mmq_y && i >= mmq_y) {
      continue;  // more warps than groups of 16 rows: the first mmq_y / 16 warps hold every row
    }
    if (need_check) {
      i = min(i, i_max);
    }

    const block_q4_K* bxi = (const block_q4_K*)(x + (int64_t)i * stride) + kbx0;
    const int* scales = (const int*)bxi->scales;
    const int ksc = threadIdx.x % 2;

    const int sc32 = unpack_scales_q45_K(scales, ksc + 0);
    const int m32 = unpack_scales_q45_K(scales, ksc + 2);
    const uint8_t* sc8 = (const uint8_t*)&sc32;
    const uint8_t* m8 = (const uint8_t*)&m32;
    const float d = __low2float(bxi->dm);
    const float dmin = __high2float(bxi->dm);

#pragma unroll
    for (int l = 0; l < 4; ++l) {
      x_dm[i * kTileXK_Q3_K + 2 * (4 * ksc + l) + 0] = d * sc8[l];
      x_dm[i * kTileXK_Q3_K + 2 * (4 * ksc + l) + 1] = -(dmin * m8[l]);
    }
  }
}

// Q5_K: as Q4_K with the fifth bit from qh.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_q5_K(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_dm = (float*)(x_qs + 2 * kTileNeK);

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps) {
    int i = i0 + threadIdx.y;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_q5_K* bxi = (const block_q5_K*)(x + (int64_t)i * stride) + kbx0;

    const int ql = mmq_get_int_b4(bxi->qs, threadIdx.x);
    const int ql0 = (ql >> 0) & 0x0F0F0F0F;
    const int ql1 = (ql >> 4) & 0x0F0F0F0F;

    const int qh = mmq_get_int_b4(bxi->qh, threadIdx.x % 8);
    const int qh0 = ((qh >> (2 * (threadIdx.x / 8) + 0)) << 4) & 0x10101010;
    const int qh1 = ((qh >> (2 * (threadIdx.x / 8) + 1)) << 4) & 0x10101010;

    x_qs[i * kTileXK_Q3_K + 16 * (threadIdx.x / 8) + threadIdx.x % 8 + 0] = ql0 | qh0;
    x_qs[i * kTileXK_Q3_K + 16 * (threadIdx.x / 8) + threadIdx.x % 8 + 8] = ql1 | qh1;
  }

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * 16) {
    int i = i0 + threadIdx.y * 16 + threadIdx.x / 2;

    if (kWarps * 16 > mmq_y && i >= mmq_y) {
      continue;  // more warps than groups of 16 rows: the first mmq_y / 16 warps hold every row
    }
    if (need_check) {
      i = min(i, i_max);
    }

    const block_q5_K* bxi = (const block_q5_K*)(x + (int64_t)i * stride) + kbx0;
    const int* scales = (const int*)bxi->scales;
    const int ksc = threadIdx.x % 2;

    const int sc32 = unpack_scales_q45_K(scales, ksc + 0);
    const int m32 = unpack_scales_q45_K(scales, ksc + 2);
    const uint8_t* sc8 = (const uint8_t*)&sc32;
    const uint8_t* m8 = (const uint8_t*)&m32;
    const float d = __low2float(bxi->dm);
    const float dmin = __high2float(bxi->dm);

#pragma unroll
    for (int l = 0; l < 4; ++l) {
      x_dm[i * kTileXK_Q3_K + 2 * (4 * ksc + l) + 0] = d * sc8[l];
      x_dm[i * kTileXK_Q3_K + 2 * (4 * ksc + l) + 1] = -(dmin * m8[l]);
    }
  }
}

// Q6_K: the codes minus 32, the block scale x the int8 scale a 16 values (the block-16 tile).
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_q6_K(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps) {
    int i = i0 + threadIdx.y;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_q6_K* bxi = (const block_q6_K*)(x + (int64_t)i * stride) + kbx0;

    const int ql = mmq_get_int_b2(bxi->ql, threadIdx.x);
    const int ql0 = (ql >> 0) & 0x0F0F0F0F;
    const int ql1 = (ql >> 4) & 0x0F0F0F0F;

    const int qh = mmq_get_int_b2(bxi->qh, 8 * (threadIdx.x / 16) + threadIdx.x % 8);
    const int qh0 = ((qh >> ((threadIdx.x & 0x08) >> 2)) << 4) & 0x30303030;
    const int qh1 = (qh >> ((threadIdx.x & 0x08) >> 2)) & 0x30303030;

    const int kq0 = 2 * threadIdx.x - threadIdx.x % 16 + 0;
    const int kq1 = 2 * threadIdx.x - threadIdx.x % 16 + 16;

    x_qs[i * kTileXK_Q3_K + kq0] = __vsubss4(ql0 | qh0, 0x20202020);
    x_qs[i * kTileXK_Q3_K + kq1] = __vsubss4(ql1 | qh1, 0x20202020);
  }

  const int ksc = threadIdx.x % 16;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * 2) {
    int i = i0 + threadIdx.y * 2 + threadIdx.x / 16;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_q6_K* bxi = (const block_q6_K*)(x + (int64_t)i * stride) + kbx0;
    x_df[i * kTileXK_Q3_K + ksc] = __half2float(bxi->d) * bxi->scales[ksc];
  }
}

// IQ4_NL: eight blocks of 32 values a step, the 16 non-linear values, the block's half scale.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq4_nl(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kbx = threadIdx.x / 4;
  const int kqsx = threadIdx.x % 4;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps) {
    int i = i0 + threadIdx.y;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_iq4_nl* bxi = (const block_iq4_nl*)(x + (int64_t)i * stride) + 8 * kbx0 + kbx;
    const int2 v = iqk_get_int_from_table_16(mmq_get_int_b2(bxi->qs, kqsx), iqk_iq4k_values);

    x_qs[i * kTileXK_Q8_0 + 8 * kbx + kqsx + 0] = v.x;
    x_qs[i * kTileXK_Q8_0 + 8 * kbx + kqsx + 4] = v.y;
  }

  const int kbxd = threadIdx.x % 8;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * 4) {
    int i = i0 + threadIdx.y * 4 + threadIdx.x / 8;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_iq4_nl* bxi = (const block_iq4_nl*)(x + (int64_t)i * stride) + 8 * kbx0 + kbxd;
    x_df[i * kTileXK_Q8_0 + kbxd] = __half2float(bxi->d);
  }
}

// IQ4_XS: the values of IQ4_NL, the block scale x (6-bit scale - 32) a 32 values.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq4_xs(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps) {
    int i = i0 + threadIdx.y;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_iq4_xs* bxi = (const block_iq4_xs*)(x + (int64_t)i * stride) + kbx0;
    const int2 v = iqk_get_int_from_table_16(mmq_get_int_b4(bxi->qs, threadIdx.x), iqk_iq4k_values);
    const int k0 = 8 * (threadIdx.x / 4) + threadIdx.x % 4;

    x_qs[i * kTileXK_Q8_0 + k0 + 0] = v.x;
    x_qs[i * kTileXK_Q8_0 + k0 + 4] = v.y;
  }

  const int ib = threadIdx.x % 8;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * 4) {
    int i = i0 + threadIdx.y * 4 + threadIdx.x / 8;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_iq4_xs* bxi = (const block_iq4_xs*)(x + (int64_t)i * stride) + kbx0;
    const float d = __half2float(bxi->d);
    const int ls = ((bxi->scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((bxi->scales_h >> (2 * ib)) & 0x03) << 4);

    x_df[i * kTileXK_Q8_0 + ib] = d * (ls - 32);
  }
}

// IQ2_XXS: 8 values a grid entry with 7 sign bits, a 4-bit scale a 32 values.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq2_xxs(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kqsx = threadIdx.x % 8;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * 4) {
    int i = i0 + threadIdx.y * 4 + threadIdx.x / 8;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_iq2_xxs* bxi = (const block_iq2_xxs*)(x + (int64_t)i * stride) + kbx0;

    const int q2 = mmq_get_int_b2(bxi->qs, 2 * kqsx + 0);
    const uint8_t* aux8 = (const uint8_t*)&q2;
    const uint32_t aux32 = mmq_get_int_b2(bxi->qs, 2 * kqsx + 1);

#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const int* grid_pos = (const int*)(iq2xxs_grid + aux8[l]);
      const int signs_packed = ksigns_iq2xs[(aux32 >> (7 * l)) & 0x7F];

      const int signs0 = __vcmpne4(((signs_packed & 0x03) << 7) | ((signs_packed & 0x0C) << 21), 0x00000000);
      const int grid0 = __vsub4(grid_pos[0] ^ signs0, signs0);

      const int signs1 = __vcmpne4(((signs_packed & 0x30) << 3) | ((signs_packed & 0xC0) << 17), 0x00000000);
      const int grid1 = __vsub4(grid_pos[1] ^ signs1, signs1);

      x_qs[i * kTileXK_Q8_0 + 8 * kqsx + (2 * l + 0)] = grid0;
      x_qs[i * kTileXK_Q8_0 + 8 * kqsx + (2 * l + 1)] = grid1;
    }

    const int ls = aux32 >> 28;
    const float d = __half2float(bxi->d);
    x_df[i * kTileXK_Q8_0 + kqsx] = (ls * d + d / 2) / 4;
  }
}

// IQ2_XS: 8 values a grid entry with 7 sign bits, a 4-bit scale a 16 values (the block-16 tile).
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq2_xs(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kqsx = threadIdx.x % 8;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * 4) {
    int i = i0 + threadIdx.y * 4 + threadIdx.x / 8;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_iq2_xs* bxi = (const block_iq2_xs*)(x + (int64_t)i * stride) + kbx0;

    const int2 q2_packed = make_int2(mmq_get_int_b2(bxi->qs, 2 * kqsx + 0), mmq_get_int_b2(bxi->qs, 2 * kqsx + 1));
    const uint16_t* q2 = (const uint16_t*)&q2_packed;

#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const uint32_t* grid_pos = (const uint32_t*)(iq2xs_grid + (q2[l] & 0x000001FF));
      const uint32_t* signs = (const uint32_t*)(ksigns64 + (q2[l] >> 9));

      const int grid_l = __vsub4(grid_pos[0] ^ signs[0], signs[0]);
      const int grid_h = __vsub4(grid_pos[1] ^ signs[1], signs[1]);

      x_qs[i * kTileXK_Q3_K + 8 * kqsx + (2 * l + 0)] = grid_l;
      x_qs[i * kTileXK_Q3_K + 8 * kqsx + (2 * l + 1)] = grid_h;
    }

    const int ls = bxi->scales[kqsx];
    const float d = __half2float(bxi->d);
    x_df[i * kTileXK_Q3_K + 2 * kqsx + 0] = ((ls & 0x0F) * d + d / 2) / 4;
    x_df[i * kTileXK_Q3_K + 2 * kqsx + 1] = ((ls >> 4) * d + d / 2) / 4;
  }
}

// IQ3_XXS: 4 values a grid entry, 7 sign bits an 8 values, a 4-bit scale a 32 values.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq3_xxs(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kqsx = threadIdx.x % 8;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * 4) {
    int i = i0 + threadIdx.y * 4 + threadIdx.x / 8;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_iq3_xxs* bxi = (const block_iq3_xxs*)(x + (int64_t)i * stride) + kbx0;

    const int2 q3_packed = make_int2(mmq_get_int_b2(bxi->qs, 2 * kqsx + 0), mmq_get_int_b2(bxi->qs, 2 * kqsx + 1));
    const uint8_t* q3 = (const uint8_t*)&q3_packed;
    const uint32_t aux32 = mmq_get_int_b2(bxi->qs, QK_K / 16 + kqsx);

#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const int2 grid_pos = make_int2(iq3xxs_grid[q3[2 * l + 0]], iq3xxs_grid[q3[2 * l + 1]]);

      const int* signs = (const int*)(ksigns64 + ((aux32 >> (7 * l)) & 0x7F));

      const int grid_l = __vsub4(grid_pos.x ^ signs[0], signs[0]);
      const int grid_h = __vsub4(grid_pos.y ^ signs[1], signs[1]);

      x_qs[i * kTileXK_Q8_0 + 8 * kqsx + (2 * l + 0)] = grid_l;
      x_qs[i * kTileXK_Q8_0 + 8 * kqsx + (2 * l + 1)] = grid_h;
    }

    const int ls = aux32 >> 28;
    const float d = __half2float(bxi->d);
    x_df[i * kTileXK_Q8_0 + kqsx] = (ls * d + d / 2) / 2;
  }
}

// Four values of ggml's iq3s_grid (1, 3, ... 15). The table of ggml-common.h holds an earlier
// form of the grid, four times the value with 62 for the top one: a shift by two bits gives the
// values of today's quantiser for both.
static __device__ __forceinline__ int iq3s_grid_values(const int index) {
  return (iq3xs_grid[index] >> 2) & 0x0F0F0F0F;
}

// IQ3_S: 4 values a 9-bit grid entry, a sign bit a value, a 4-bit scale a 32 values.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq3_s(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kqsx = threadIdx.x % 8;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * 4) {
    int i = i0 + threadIdx.y * 4 + threadIdx.x / 8;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_iq3_s* bxi = (const block_iq3_s*)(x + (int64_t)i * stride) + kbx0;

    const int2 qs_packed = make_int2(mmq_get_int_b2(bxi->qs, 2 * kqsx + 0), mmq_get_int_b2(bxi->qs, 2 * kqsx + 1));
    const uint8_t* qs = (const uint8_t*)&qs_packed;

    const int qh = bxi->qh[kqsx];

    const int signs_packed_32 = mmq_get_int_b2(bxi->signs, kqsx);
    const uint8_t* signs_packed_8 = (const uint8_t*)&signs_packed_32;

#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const int2 grid_pos = make_int2(
          iq3s_grid_values(qs[2 * l + 0] | ((qh << (8 - 2 * l)) & 0x100)),
          iq3s_grid_values(qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 0x100)));

      const int signs0 = __vcmpne4(((signs_packed_8[l] & 0x03) << 7) | ((signs_packed_8[l] & 0x0C) << 21), 0x00000000);
      const int signs1 = __vcmpne4(((signs_packed_8[l] & 0x30) << 3) | ((signs_packed_8[l] & 0xC0) << 17), 0x00000000);

      const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
      const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);

      x_qs[i * kTileXK_Q8_0 + 8 * kqsx + (2 * l + 0)] = grid_l;
      x_qs[i * kTileXK_Q8_0 + 8 * kqsx + (2 * l + 1)] = grid_h;
    }

    const int ls = 1 + 2 * ((bxi->scales[kqsx / 2] >> (((2 * kqsx) << 1) & 0x04)) & 0x0F);
    const float d = __half2float(bxi->d);
    x_df[i * kTileXK_Q8_0 + kqsx] = ls * d;
  }
}

// IQ1_S: 8 values a grid entry, in eighths (8 g + 1 or 8 g - 1): the block scale x (2 x (3 bits) + 1)
// / 8 a 32 values.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq1_s(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kqsx = threadIdx.x % 8;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * 4) {
    int i = i0 + threadIdx.y * 4 + threadIdx.x / 8;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_iq1_s* bxi = (const block_iq1_s*)(x + (int64_t)i * stride) + kbx0;
    const uint32_t qh = bxi->qh[kqsx];
    const bool minus = qh & 0x8000;

#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const int2 v = iqk_iq1_r4_values(bxi->qs[4 * kqsx + l] | (((qh >> (3 * l)) & 7) << 8), minus);
      x_qs[i * kTileXK_Q8_0 + 8 * kqsx + (2 * l + 0)] = v.x;
      x_qs[i * kTileXK_Q8_0 + 8 * kqsx + (2 * l + 1)] = v.y;
    }

    x_df[i * kTileXK_Q8_0 + kqsx] = iqk_iq1_s_r4_scale(__half2float(bxi->d), qh);
  }
}

// IQ1_M: the values of IQ1_S with a sign of the eighth an 8 values, the block scale (a half in
// the top nibbles of the four scale words) x (2 x (3 bits) + 1) / 8 a 16 values (the block-16
// tile).
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq1_m(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kqsx = threadIdx.x % 8;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * 4) {
    int i = i0 + threadIdx.y * 4 + threadIdx.x / 8;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_iq1_m* bxi = (const block_iq1_m*)(x + (int64_t)i * stride) + kbx0;
    const uint16_t* sc = (const uint16_t*)bxi->scales;

    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const float d = 0.125f * __half2float(scale.f16);

#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int qh = bxi->qh[2 * kqsx + r];
      const int2 v1 = iqk_iq1_r4_values(bxi->qs[4 * kqsx + 2 * r + 0] | ((qh & 0x07) << 8), qh & 0x08);
      const int2 v2 = iqk_iq1_r4_values(bxi->qs[4 * kqsx + 2 * r + 1] | ((qh & 0x70) << 4), qh & 0x80);
      x_qs[i * kTileXK_Q3_K + 8 * kqsx + 4 * r + 0] = v1.x;
      x_qs[i * kTileXK_Q3_K + 8 * kqsx + 4 * r + 1] = v1.y;
      x_qs[i * kTileXK_Q3_K + 8 * kqsx + 4 * r + 2] = v2.x;
      x_qs[i * kTileXK_Q3_K + 8 * kqsx + 4 * r + 3] = v2.y;
    }

    const int s = sc[kqsx / 2] >> (6 * (kqsx % 2));
    x_df[i * kTileXK_Q3_K + 2 * kqsx + 0] = d * (2 * ((s >> 0) & 7) + 1);
    x_df[i * kTileXK_Q3_K + 2 * kqsx + 1] = d * (2 * ((s >> 3) & 7) + 1);
  }
}

// ----------------------------------------------------------------------------------------------
// Tile products of the types with a min.

// 8 (scale, min) pairs a row, one a 32 values; y: block_q8_1_mmq with mmq_ds headers. An element
// adds dB x (C x scale + sum of the 8-bit activations x min) a 32 values.
template <int mmq_x, int mmq_y>
static __device__ __forceinline__ MmqProductName<MmqProduct::kPair32>
vec_dot_q8_1_q8_1_mma(const int* __restrict__ x, const int* __restrict__ y, float* __restrict__ sum, const int k00) {
  typedef tile<16, 8, int> tile_A;
  typedef tile<8, 8, int> tile_B;
  typedef tile<16, 8, int> tile_C;

  constexpr int granularity = mmq_granularity(mmq_x);
  constexpr int rows_per_warp = 2 * granularity;
  constexpr int ntx = rows_per_warp / tile_C::I;

  y += (threadIdx.y % ntx) * (tile_C::J * kTileYK);

  const int* x_qs = (const int*)x;
  const float* x_dm = (const float*)x_qs + 2 * kTileNeK;
  const int* y_qs = (const int*)y + 4;
  const mmq_ds* y_ds = (const mmq_ds*)y;

  tile_A A[ntx][kTileNeK / kQI8_1];
  float dA[ntx][tile_C::ne / 2][kTileNeK / kQI8_1];
  float mA[ntx][tile_C::ne / 2][kTileNeK / kQI8_1];

  const int i0 = (threadIdx.y / ntx) * rows_per_warp;

#pragma unroll
  for (int n = 0; n < ntx; ++n) {
#pragma unroll
    for (int k01 = 0; k01 < kTileNeK; k01 += kQI8_1) {
      const int k0 = k00 + k01;
      load_ldmatrix(A[n][k01 / kQI8_1], x_qs + (i0 + n * tile_A::I) * kTileXK_Q3_K + k0, kTileXK_Q3_K);
    }

#pragma unroll
    for (int l = 0; l < tile_C::ne / 2; ++l) {
      const int i = i0 + n * tile_A::I + tile_C::get_i(2 * l);
#pragma unroll
      for (int k01 = 0; k01 < kTileNeK; k01 += kQI8_1) {
        const int k0 = k00 + k01;
        dA[n][l][k01 / kQI8_1] = x_dm[i * kTileXK_Q3_K + 2 * (k0 / kQI8_1) + 0];
        mA[n][l][k01 / kQI8_1] = x_dm[i * kTileXK_Q3_K + 2 * (k0 / kQI8_1) + 1];
      }
    }
  }

#pragma unroll
  for (int j0 = 0; j0 < mmq_x; j0 += ntx * tile_C::J) {
#pragma unroll
    for (int k01 = 0; k01 < kTileNeK; k01 += kQI8_1) {
      tile_B B;
      float dB[tile_C::ne / 2];
      float sB[tile_C::ne / 2];

      load_generic(B, y_qs + j0 * kTileYK + k01, kTileYK);  // faster than load_ldmatrix

#pragma unroll
      for (int l = 0; l < tile_C::ne / 2; ++l) {
        const int j = j0 + tile_C::get_j(l);
        const mmq_ds ds = y_ds[j * kTileYK + k01 / kQI8_1];
        dB[l] = __half2float(ds.d);
        sB[l] = static_cast<float>(ds.s);
      }

#pragma unroll
      for (int n = 0; n < ntx; ++n) {
        tile_C C;
        mma(C, A[n][k01 / kQI8_1], B);

#pragma unroll
        for (int l = 0; l < tile_C::ne; ++l) {
          sum[(j0 / tile_C::J + n) * tile_C::ne + l] +=
              dB[l % 2] * (C.x[l] * dA[n][l / 2][k01 / kQI8_1] + sB[l % 2] * mA[n][l / 2][k01 / kQI8_1]);
        }
      }
    }
  }
  return {};
}

// Q2_K: 16 (scale, min) pairs a row, one a 16 values; y: the D4 layout. The sums of the 8-bit
// activations of each 16 values come from products against a tile of ones.
template <int mmq_x, int mmq_y>
static __device__ __forceinline__ MmqProductName<MmqProduct::kPair16>
vec_dot_q2_K_q8_1_mma(const int* __restrict__ x, const int* __restrict__ y, float* __restrict__ sum, const int k00) {
  typedef tile<16, 4, int> tile_A;
  typedef tile<16, 8, int> tile_A_8;
  typedef tile<8, 4, int> tile_B;
  typedef tile<16, 8, int> tile_C;

  constexpr int granularity = mmq_granularity(mmq_x);
  constexpr int rows_per_warp = 2 * granularity;
  constexpr int ntx = rows_per_warp / tile_C::I;

  y += (threadIdx.y % ntx) * (tile_C::J * kTileYK);

  const int* x_qs = (const int*)x;
  const float* x_dm = (const float*)x_qs + 2 * kTileNeK;
  const int* y_qs = (const int*)y + 4;
  const float* y_df = (const float*)y;

  const int i0 = (threadIdx.y / ntx) * (ntx * tile_A::I);

  tile_A A[ntx][8];
  float dA[ntx][tile_C::ne / 2][8];
  float mA[ntx][tile_C::ne / 2][8];

#pragma unroll
  for (int n = 0; n < ntx; ++n) {
#pragma unroll
    for (int k01 = 0; k01 < kTileNeK; k01 += 8) {
      const int k0 = k00 + k01;
      load_ldmatrix(((tile_A_8*)A[n])[k01 / 8], x_qs + (i0 + n * tile_A::I) * kTileXK_Q2_K + k0, kTileXK_Q2_K);
    }

#pragma unroll
    for (int l = 0; l < tile_C::ne / 2; ++l) {
      const int i = i0 + n * tile_C::I + tile_C::get_i(2 * l);
#pragma unroll
      for (int k01 = 0; k01 < kTileNeK; k01 += 4) {
        const int k0 = k00 + k01;
        dA[n][l][k01 / 4] = x_dm[i * kTileXK_Q2_K + 2 * (k0 / 4) + 0];
        mA[n][l][k01 / 4] = x_dm[i * kTileXK_Q2_K + 2 * (k0 / 4) + 1];
      }
    }
  }

#pragma unroll
  for (int j0 = 0; j0 < mmq_x; j0 += ntx * tile_C::J) {
#pragma unroll
    for (int k01 = 0; k01 < kTileNeK; k01 += 8) {
      tile_B B[2];
      float dB[tile_C::ne / 2];

      load_generic(B[0], y_qs + j0 * kTileYK + (k01 + 0), kTileYK);
      load_generic(B[1], y_qs + j0 * kTileYK + (k01 + tile_B::J), kTileYK);

#pragma unroll
      for (int l = 0; l < tile_C::ne / 2; ++l) {
        const int j = j0 + tile_C::get_j(l);
        dB[l] = y_df[j * kTileYK + k01 / kQI8_1];
      }

      tile_A A1;
      A1.x[0] = 0x01010101;
      A1.x[1] = 0x01010101;
      tile_C Cm[2];
      mma(Cm[0], A1, B[0]);
      mma(Cm[1], A1, B[1]);

#pragma unroll
      for (int n = 0; n < ntx; ++n) {
        tile_C C[2];
        mma(C[0], A[n][k01 / 4 + 0], B[0]);
        mma(C[1], A[n][k01 / 4 + 1], B[1]);

#pragma unroll
        for (int l = 0; l < tile_C::ne; ++l) {
          sum[(j0 / tile_C::J + n) * tile_C::ne + l] +=
              dB[l % 2] * (C[0].x[l] * dA[n][l / 2][k01 / 4 + 0] + C[1].x[l] * dA[n][l / 2][k01 / 4 + 1] +
                           Cm[0].x[l] * mA[n][l / 2][k01 / 4 + 0] + Cm[1].x[l] * mA[n][l / 2][k01 / 4 + 1]);
        }
      }
    }
  }
  return {};
}

// ----------------------------------------------------------------------------------------------

// tile: the x tile's words a row; product: its product; sums: whether the product reads the
// activation sums of quantize_mmq_q8_1_ds4.
#define SGLANG_MMQ_TRAITS_CLASSIC(type_id, block, blocks, alignment, tile, loader, product, sums)       \
  template <>                                                                                           \
  struct MmqTraits<type_id> {                                                                           \
    static constexpr int kTileXK = tile;                                                                \
    static constexpr int kRowMeta = 0;                                                                  \
    static constexpr int kBlockBytes = blocks * sizeof(block);                                          \
    static constexpr int kAlignment = alignment;                                                        \
    static constexpr bool kActSums = sums;                                                              \
    template <int mmq_y, bool need_check, int kWarps = kNWarps>                                         \
    static __device__ __forceinline__ void load(const char* x, int* t, int kb, int i_max, int stride) { \
      loader<mmq_y, need_check, kWarps>(x, t, kb, i_max, stride);                                       \
    }                                                                                                   \
    template <int mmq_x, int mmq_y>                                                                     \
    static __device__ __forceinline__ auto dot(const int* x, const int* y, float* sum, int k00)         \
        -> decltype(product<mmq_x, mmq_y>(x, y, sum, k00)) {                                            \
      return product<mmq_x, mmq_y>(x, y, sum, k00);                                                     \
    }                                                                                                   \
  }

// the standard types: eight blocks of 32 values a step
SGLANG_MMQ_TRAITS_CLASSIC(
    GGML_TYPE_Q4_0_ID, block_q4_0, 8, 2, kTileXK_Q8_0, load_tiles_q4_0, vec_dot_q8_0_q8_1_mma, false);
SGLANG_MMQ_TRAITS_CLASSIC(
    GGML_TYPE_Q4_1_ID, block_q4_1, 8, 4, kTileXK_Q3_K, load_tiles_q4_1, vec_dot_q8_1_q8_1_mma, true);
SGLANG_MMQ_TRAITS_CLASSIC(
    GGML_TYPE_Q5_0_ID, block_q5_0, 8, 2, kTileXK_Q8_0, load_tiles_q5_0, vec_dot_q8_0_q8_1_mma, false);
SGLANG_MMQ_TRAITS_CLASSIC(
    GGML_TYPE_Q5_1_ID, block_q5_1, 8, 4, kTileXK_Q3_K, load_tiles_q5_1, vec_dot_q8_1_q8_1_mma, true);
SGLANG_MMQ_TRAITS_CLASSIC(
    GGML_TYPE_Q8_0_ID, block_q8_0, 8, 2, kTileXK_Q8_0, load_tiles_q8_0, vec_dot_q8_0_q8_1_mma, false);
// the K types (Q2_K ends with a half2 (d, dmin): a 4-byte load)
SGLANG_MMQ_TRAITS_CLASSIC(
    GGML_TYPE_Q2_K_ID, block_q2_K, 1, 4, kTileXK_Q2_K, load_tiles_q2_K, vec_dot_q2_K_q8_1_mma, false);
SGLANG_MMQ_TRAITS_CLASSIC(
    GGML_TYPE_Q3_K_ID, block_q3_K, 1, 2, kTileXK_Q3_K, load_tiles_q3_K, vec_dot_q8_0_16_q8_1_mma, false);
SGLANG_MMQ_TRAITS_CLASSIC(
    GGML_TYPE_Q4_K_ID, block_q4_K, 1, 4, kTileXK_Q3_K, load_tiles_q4_K, vec_dot_q8_1_q8_1_mma, true);
SGLANG_MMQ_TRAITS_CLASSIC(
    GGML_TYPE_Q5_K_ID, block_q5_K, 1, 4, kTileXK_Q3_K, load_tiles_q5_K, vec_dot_q8_1_q8_1_mma, true);
SGLANG_MMQ_TRAITS_CLASSIC(
    GGML_TYPE_Q6_K_ID, block_q6_K, 1, 2, kTileXK_Q3_K, load_tiles_q6_K, vec_dot_q8_0_16_q8_1_mma, false);
// the i-quants
SGLANG_MMQ_TRAITS_CLASSIC(
    GGML_TYPE_IQ2_XXS_ID, block_iq2_xxs, 1, 2, kTileXK_Q8_0, load_tiles_iq2_xxs, vec_dot_q8_0_q8_1_mma, false);
SGLANG_MMQ_TRAITS_CLASSIC(
    GGML_TYPE_IQ2_XS_ID, block_iq2_xs, 1, 2, kTileXK_Q3_K, load_tiles_iq2_xs, vec_dot_q8_0_16_q8_1_mma, false);
SGLANG_MMQ_TRAITS_CLASSIC(
    GGML_TYPE_IQ3_XXS_ID, block_iq3_xxs, 1, 2, kTileXK_Q8_0, load_tiles_iq3_xxs, vec_dot_q8_0_q8_1_mma, false);
SGLANG_MMQ_TRAITS_CLASSIC(
    GGML_TYPE_IQ1_S_ID, block_iq1_s, 1, 2, kTileXK_Q8_0, load_tiles_iq1_s, vec_dot_q8_0_q8_1_mma, false);
SGLANG_MMQ_TRAITS_CLASSIC(
    GGML_TYPE_IQ4_NL_ID, block_iq4_nl, 8, 2, kTileXK_Q8_0, load_tiles_iq4_nl, vec_dot_q8_0_q8_1_mma, false);
SGLANG_MMQ_TRAITS_CLASSIC(
    GGML_TYPE_IQ3_S_ID, block_iq3_s, 1, 2, kTileXK_Q8_0, load_tiles_iq3_s, vec_dot_q8_0_q8_1_mma, false);
SGLANG_MMQ_TRAITS_CLASSIC(
    GGML_TYPE_IQ4_XS_ID, block_iq4_xs, 1, 4, kTileXK_Q8_0, load_tiles_iq4_xs, vec_dot_q8_0_q8_1_mma, false);
SGLANG_MMQ_TRAITS_CLASSIC(
    GGML_TYPE_IQ1_M_ID, block_iq1_m, 1, 2, kTileXK_Q3_K, load_tiles_iq1_m, vec_dot_q8_0_16_q8_1_mma, false);

#undef SGLANG_MMQ_TRAITS_CLASSIC

// Whether a type's product reads the activation sums: false for the traits of mmq_id.cuh.
template <int kType, typename = void>
struct mmq_act_sums : std::false_type {};
template <int kType>
struct mmq_act_sums<kType, std::void_t<decltype(MmqTraits<kType>::kActSums)>>
    : std::integral_constant<bool, MmqTraits<kType>::kActSums> {};

// The activations of `x` in the layout the product of `kType` reads: every launcher of a kernel
// on MmqTraits<kType> quantises through this.
template <typename scalar_t, int kType>
static void quantize_mmq_q8_1_cuda(const scalar_t* x, void* y, const int k, const int nrows, cudaStream_t stream) {
  if constexpr (mmq_act_sums<kType>::value) {
    quantize_mmq_q8_1_ds4_cuda<scalar_t>(x, y, k, nrows, stream);
  } else {
    quantize_mmq_q8_1_d4_cuda<scalar_t>(x, y, k, nrows, stream);
  }
}

}  // namespace gguf_mma
}  // namespace sglang
