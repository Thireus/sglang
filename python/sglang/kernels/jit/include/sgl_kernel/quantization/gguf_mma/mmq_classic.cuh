// SPDX-License-Identifier: MIT
//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// int8 tensor-core matmul (MMQ) for ggml's classic types, on the kernel of mmq_id.cuh: tile
// loaders and MmqTraits for Q4_0 (2), Q4_1 (3), Q5_0 (6), Q5_1 (7) and Q8_0 (8).
// Ported from ik_llama.cpp 77183881 ggml/src/ggml-cuda/mmq.cuh (the int8-MMA branches of
// load_tiles_q4_0 ... load_tiles_q8_0, vec_dot_q8_1_q8_1_mma) and
// quantize.cu (quantize_mmq_q8_1_row, the block sums of the DS4 layout).
//
// Changes from ik:
//   - a tile is one step of 256 values a row, as in mmq_id.cuh: a type with blocks of 32 values
//     reads eight of them a step;
//   - the types whose values carry an offset the int8 tile cannot hold (Q4_1, Q5_1:
//     a scale and a min a 32 values) read the sum of the 8-bit activations of the same 32
//     values from the activation block (quantize_mmq_q8_1_ds4: a half scale and the int16 sum
//     where the D4 layout has an fp32 scale; ik stores the scale times the sum as a half). The
//     offset is then applied to the values the products see, never to the unrounded input.
#pragma once

#include <sgl_kernel/quantization/gguf_mma/mmq_id.cuh>

#include <cstdint>
#include <type_traits>

#define GGML_TYPE_Q4_0_ID 2
#define GGML_TYPE_Q4_1_ID 3
#define GGML_TYPE_Q5_0_ID 6
#define GGML_TYPE_Q5_1_ID 7
#define GGML_TYPE_Q8_0_ID 8

namespace sglang {
namespace gguf_mma {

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

// Q4_0: eight blocks of 32 values a step, the codes minus 8, the block's half scale.
template <int mmq_y, bool need_check>
static __device__ __forceinline__ void load_tiles_q4_0(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kbx = threadIdx.x / 4;
  const int kqsx = threadIdx.x % 4;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kNWarps) {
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
  for (int i0 = 0; i0 < mmq_y; i0 += kNWarps * 4) {
    int i = i0 + threadIdx.y * 4 + threadIdx.x / 8;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_q4_0* bxi = (const block_q4_0*)(x + (int64_t)i * stride) + 8 * kbx0 + kbxd;
    x_df[i * kTileXK_Q8_0 + kbxd] = __half2float(bxi->d);
  }
}

// Q5_0: as Q4_0 with the fifth bit from qh, the codes minus 16.
template <int mmq_y, bool need_check>
static __device__ __forceinline__ void load_tiles_q5_0(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kbx = threadIdx.x / 4;
  const int kqsx = threadIdx.x % 4;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kNWarps) {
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
  for (int i0 = 0; i0 < mmq_y; i0 += kNWarps * 4) {
    int i = i0 + threadIdx.y * 4 + threadIdx.x / 8;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_q5_0* bxi = (const block_q5_0*)(x + (int64_t)i * stride) + 8 * kbx0 + kbxd;
    x_df[i * kTileXK_Q8_0 + kbxd] = __half2float(bxi->d);
  }
}

// Q8_0: the int8 values as they are.
template <int mmq_y, bool need_check>
static __device__ __forceinline__ void load_tiles_q8_0(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kbx = threadIdx.x / 8;
  const int kqsx = threadIdx.x % 8;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kNWarps) {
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
  for (int i0 = 0; i0 < mmq_y; i0 += kNWarps * 4) {
    int i = i0 + threadIdx.y * 4 + threadIdx.x / 8;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_q8_0* bxi = (const block_q8_0*)(x + (int64_t)i * stride) + 8 * kbx0 + kbxd;
    x_df[i * kTileXK_Q8_0 + kbxd] = __half2float(bxi->d);
  }
}

// Q4_1: the codes 0 ... 15 and a (scale, min) pair a block of 32 values.
template <int mmq_y, bool need_check>
static __device__ __forceinline__ void load_tiles_q4_1(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_dm = (float*)(x_qs + 2 * kTileNeK);

  const int kbx = threadIdx.x / 4;
  const int kqsx = threadIdx.x % 4;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kNWarps) {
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
  for (int i0 = 0; i0 < mmq_y; i0 += kNWarps * 4) {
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
template <int mmq_y, bool need_check>
static __device__ __forceinline__ void load_tiles_q5_1(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_dm = (float*)(x_qs + 2 * kTileNeK);

  const int kbx = threadIdx.x / 4;
  const int kqsx = threadIdx.x % 4;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kNWarps) {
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
  for (int i0 = 0; i0 < mmq_y; i0 += kNWarps * 4) {
    int i = i0 + threadIdx.y * 4 + threadIdx.x / 8;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_q5_1* bxi = (const block_q5_1*)(x + (int64_t)i * stride) + 8 * kbx0 + kbxd;
    x_dm[i * kTileXK_Q3_K + 2 * kbxd + 0] = __low2float(bxi->dm);
    x_dm[i * kTileXK_Q3_K + 2 * kbxd + 1] = __high2float(bxi->dm);
  }
}

// ----------------------------------------------------------------------------------------------
// Tile products of the types with a min.

// 8 (scale, min) pairs a row, one a 32 values; y: block_q8_1_mmq with mmq_ds headers. An element
// adds dB x (C x scale + sum of the 8-bit activations x min) a 32 values.
template <int mmq_x, int mmq_y>
static __device__ __forceinline__ void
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
    template <int mmq_y, bool need_check>                                                               \
    static __device__ __forceinline__ void load(const char* x, int* t, int kb, int i_max, int stride) { \
      loader<mmq_y, need_check>(x, t, kb, i_max, stride);                                               \
    }                                                                                                   \
    template <int mmq_x, int mmq_y>                                                                     \
    static __device__ __forceinline__ void dot(const int* x, const int* y, float* sum, int k00) {       \
      product<mmq_x, mmq_y>(x, y, sum, k00);                                                            \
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
