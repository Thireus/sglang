// SPDX-License-Identifier: MIT
//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// int8 tensor-core MoE matmul (MMQ) for the GGUF types IQ2_S (22), IQ2_K (137), IQ4_KS (144),
// IQ2_KS (145), IQ2_KT (153), IQ3_KT (154), IQ3_KS (156), IQ2_KL (157) and IQ1_KT (158).
// Ported from ik_llama.cpp 7c1deaf3 (unchanged at 39fc3128):
//   ggml/src/ggml-cuda/mmq_id_common.cuh: tile sizes, vec_dot_q8_0_q8_1_mma (m16n8k32),
//     vec_dot_q8_0_16_q8_1_mma (m16n8k16, Turing+ branch), load_tiles_iq2_s, mmq_write_back_mma_id,
//     mul_mat_q_process_tile_id;
//   ggml/src/ggml-cuda/template-instances/mmq-instance-iq4_ks_id.cu: load_tiles_iq4_ks;
//   ggml/src/ggml-cuda/template-instances/mmq-instance-iq2_ks_id.cu: load_tiles_iq2_ks;
//   ggml/src/ggml-cuda/template-instances/mmq-instance-iq3_ks_id.cu: load_tiles_iq3_ks;
//   ggml/src/ggml-cuda/template-instances/mmq-instance-iq2_kl_id.cu: load_tiles_iq2_kl;
//   ggml/src/ggml-cuda/template-instances/mmq-instance-iq2_k_id.cu: load_tiles_iq2_k;
//   ggml/src/ggml-cuda/template-instances/mmq-instance-iq{3,4,5,6}_k_id.cu: load_tiles_iq3_k,
//     load_tiles_iq4_k, load_tiles_iq5_k, load_tiles_iq6_k;
//   ggml/src/ggml-cuda/template-instances/mmq-instance-iq{1,2,3}_kt_id.cu: load_tiles_iq1_kt,
//     load_tiles_iq2_kt, load_tiles_iq3_kt (whole blocks of 256 only).
//   ggml/src/ggml-cuda/template-instances/mmq-instance-iq4_kss.cu: load_tiles_iq4_kss (146);
//   ggml/src/ggml-cuda/template-instances/mmq-instance-iq5_ks_id.cu: load_tiles_iq5_ks (152);
//   ggml/src/ggml-cuda/template-instances/mmq-instance-iq4_kt_id.cu: load_tiles_iq4_kt (155).
//   ggml/src/ggml-cuda/mmq_id_common.cuh: load_tiles_q6_0 (Q6_0, 133), here on a tile of 256
//     values (eight blocks of 32 a row); Q8_KV (151) has no CUDA kernel in ik: its loader copies
//     the row's int8 values into the Q8_0 tile with the row's float scale.
//   ik_llama.cpp 77183881 ggml/src/ggml-cuda/mmq_id_common.cuh: load_tiles_iq1_s_r4 (IQ1_S_R4, 219),
//     here on the rows the loader regroups (one row after the other) where ik reads groups of four.
//   IQ1_M_R4 (229) has no MMQ loader in ik: its rows are loaded into the block-16 tile here (a
//     scale a 16 values, m16n8k16), with IQ1_S_R4's values.
//   Q8_K_R8 (399) has no CUDA kernel in ik: its loader copies a block's int8 values into the Q8_0
//     tile with the block's half scale, as Q8_KV's does with the row's float.
//   IQ2_BN (135) and IQ1_BN (134) have no MMQ loader in ik: their loaders write the codes minus 1
//     into the Q8_0 tile with the row's scale.
// Only the NVIDIA int8-MMA branches are kept (sm_80+, built for SM120 here).
//
// Changes from ik:
//   - routing comes from SGLang's moe_align_block_size (sorted_token_ids, expert_ids per block of
//     mmq_x sorted rows, num_tokens_post_padded) instead of ik's mmq_ids_helper / expert_bounds;
//     each CTA owns one block of mmq_x sorted rows of one expert and one 128-row tile of N, with
//     plain tiling (no stream-k), and leaves early past num_tokens_post_padded or for expert < 0,
//     so the grid can be sized from the static bound and the launch is graph-capture safe;
//   - the activations are quantised once per source row ([K / 128][rows] block_q8_1_mmq) and the
//     y tile is gathered through the sorted ids, instead of ik's per-route gathered copy;
//   - the output is written as the input dtype at [route, N]; padded and invalid routes are skipped;
//   - IQ2_S and IQ2_K always take the dequant-exact block-16 path (load_tiles_iq2_s / load_tiles_iq2_k
//     + m16n8k16): ik's requant paths (load_tiles_iq2_s_q8 for mmq_x >= 40, load_tiles_iq2_k_q8 for
//     mmq_x >= 48) re-round the weights and are not ported;
//   - IQ3_K (138), IQ4_K (139), IQ5_K (140) and IQ6_K (141) take the same exact block-16 path
//     (16 fp32 scales a row, m16n8k16): ik's requant loaders (load_tiles_iq{3,4,5}_k_q8) are not
//     ported, and IQ6_K's scales are multiplied into fp32 at load instead of ik's Q6_K tile; its
//     values are ik's int8 table, where ik's dequantize_row_iq6_k evaluates the unrounded cubic;
//   - IQ2_KT takes the scale of ik's dequantize_row_iq2_kt (what the dequantise kernel
//     reproduces): ik's matmul kernels multiply this type's row scale by 1.05 more.
#pragma once

#include <sgl_kernel/quantization/gguf/ggml-common.h>

#include <sgl_kernel/quantization/gguf/iqk_types.cuh>
#include <sgl_kernel/quantization/gguf_mma/mma.cuh>
#include <sgl_kernel/quantization/gguf_mma/quantize_mmq.cuh>

#include <cstdint>
#include <type_traits>
#include <utility>

namespace sglang {
namespace gguf_mma {

constexpr int kMmqY = 128;    // rows of N per CTA (get_mmq_y_device, Volta+)
constexpr int kNWarps = 8;    // mmq_get_nwarps_device
constexpr int kTileNeK = 32;  // MMQ_TILE_NE_K
constexpr int kQI8_0 = 8;     // QI8_0
constexpr int kQI8_1 = 8;     // QI8_1
constexpr int kQR2_S = 4;     // ik QR2_S
constexpr int kQI2_S = QK_K / (4 * kQR2_S);
constexpr int kTileXK_Q8_0 = 2 * kTileNeK + 2 * kTileNeK / kQI8_0 + 4;  // MMQ_MMA_TILE_X_K_Q8_0 = 76
constexpr int kTileXK_Q3_K = 2 * kTileNeK + kTileNeK / 2 + 4;           // MMQ_MMA_TILE_X_K_Q3_K = 84
static_assert(kTileXK_Q8_0 % 8 == 4, "Wrong padding.");
static_assert(kTileXK_Q3_K % 8 == 4, "Wrong padding.");

constexpr __host__ __device__ int mmq_granularity(const int mmq_x) {
  return mmq_x >= 48 ? 16 : 8;  // mmq_get_granularity_device, Turing+ MMA
}

constexpr __host__ __device__ int pad_to(const int x, const int n) {
  return (x + n - 1) / n * n;
}

static __device__ __forceinline__ int mmq_get_int_b2(const void* x, const int i32) {
  const uint16_t* x16 = (const uint16_t*)x;  // 2-byte alignment
  return x16[2 * i32 + 0] | (x16[2 * i32 + 1] << 16);
}

static __device__ __forceinline__ int mmq_get_int_b4(const void* x, const int i32) {
  return ((const int*)x)[i32];  // 4-byte alignment
}

// ----------------------------------------------------------------------------------------------
// Tile loaders: one call fills x_tile with mmq_y rows x 256 K values (one QK_K block) of int8
// quants plus fp32 scales. x points at the first row of the tile; stride is the row size in bytes
// (row header included); kbx0 is the QK_K block index along K.

template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq4_ks(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kqsx = threadIdx.x / 4;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += 4 * kWarps) {
    int i = i0 + 4 * threadIdx.y + threadIdx.x % 4;

    if (need_check) {
      i = min(i, i_max);
    }

    const float* dptr = (const float*)(x + (int64_t)i * stride);
    const block_iq4_ks* bxi = (const block_iq4_ks*)(dptr + 1) + kbx0;
    const int ls = (bxi->scales[kqsx] & 254) - 127;

    auto values = iqk_iq4k_values + ((bxi->scales[kqsx] & 1) << 4);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int q4 = mmq_get_int_b4(bxi->qs, 4 * kqsx + j);
      const int2 v = iqk_get_int_from_table_16(q4, values);
      x_qs[i * kTileXK_Q8_0 + 8 * kqsx + j + 0] = v.x;
      x_qs[i * kTileXK_Q8_0 + 8 * kqsx + j + 4] = v.y;
    }
    x_df[i * kTileXK_Q8_0 + kqsx] = dptr[0] * ls;
  }
}

template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq2_ks(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kqsx = threadIdx.x % 16;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += 2 * kWarps) {
    int i = i0 + 2 * threadIdx.y + threadIdx.x / 16;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_iq2_ks* bxi = (const block_iq2_ks*)(x + (int64_t)i * stride + sizeof(half)) + kbx0;

    uint16_t extra = bxi->extra >> 4 * (kqsx / 8);
    int q2 = mmq_get_int_b2(bxi->qs, kqsx);

    uint32_t extra32 = uint32_t(extra & 0xf) * 0x01010101;
    uint32_t val1 = ((q2 >> 0) & 0x33333333) | ((extra32 << 2) & 0x04040404) | ((extra32 << 4) & 0x40404040);
    uint32_t val2 = ((q2 >> 2) & 0x33333333) | ((extra32 << 1) & 0x04040404) | ((extra32 << 3) & 0x40404040);
    int2 v1 = iqk_get_int_from_table_8(val1, iqk_iq2nl_values);
    int2 v2 = iqk_get_int_from_table_8(val2, iqk_iq2nl_values);

    x_qs[i * kTileXK_Q8_0 + kqsx % 8 + 32 * (kqsx / 8) + 0] = v1.x;
    x_qs[i * kTileXK_Q8_0 + kqsx % 8 + 32 * (kqsx / 8) + 8] = v2.x;
    x_qs[i * kTileXK_Q8_0 + kqsx % 8 + 32 * (kqsx / 8) + 16] = v1.y;
    x_qs[i * kTileXK_Q8_0 + kqsx % 8 + 32 * (kqsx / 8) + 24] = v2.y;
  }

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * 8) {
    int i = i0 + threadIdx.y * 8 + threadIdx.x / 4;

    if (need_check) {
      i = min(i, i_max);
    }

    const half* dptr = (const half*)(x + (int64_t)i * stride);
    const float d = __half2float(dptr[0]);
    const block_iq2_ks* bxi = (const block_iq2_ks*)(dptr + 1) + kbx0;
    const int ls1 = ((bxi->scales[threadIdx.x % 4] >> 0) & 0xf) | ((bxi->extra >> (4 + 2 * (threadIdx.x % 4))) & 0x10);
    const int ls2 = ((bxi->scales[threadIdx.x % 4] >> 4) & 0xf) | ((bxi->extra >> (5 + 2 * (threadIdx.x % 4))) & 0x10);

    x_df[i * kTileXK_Q8_0 + 2 * (threadIdx.x % 4) + 0] = d * (ls1 - 16);
    x_df[i * kTileXK_Q8_0 + 2 * (threadIdx.x % 4) + 1] = d * (ls2 - 16);
  }
}

// IQ4_KSS: the tile of IQ4_KS from 16-bit words (block_iq4_kss): 8 fp32 scales a row.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq4_kss(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kqsx = threadIdx.x / 4;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += 4 * kWarps) {
    int i = i0 + 4 * threadIdx.y + threadIdx.x % 4;

    if (need_check) {
      i = min(i, i_max);
    }

    const float* dptr = (const float*)(x + (int64_t)i * stride);
    const block_iq4_kss* bxi = (const block_iq4_kss*)(dptr + 1) + kbx0;
    const uint32_t* q4 = bxi->qs + 4 * kqsx;
    uint32_t s32 =
        (q4[0] & 0x00010001) | ((q4[1] & 0x00010001) << 2) | ((q4[2] & 0x00010001) << 4) | ((q4[3] & 0x00010001) << 6);
    uint8_t ls = (s32 | (s32 >> 15)) & 0xff;

    auto values = iqk_iq4k_values + ((ls & 1) << 4);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t val = q4[j] & 0xfffefffe;
      val = val ^ (val >> 1);
      const int2 v = iqk_get_int_from_table_16(val, values);
      x_qs[i * kTileXK_Q8_0 + 8 * kqsx + j + 0] = v.x;
      x_qs[i * kTileXK_Q8_0 + 8 * kqsx + j + 4] = v.y;
    }
    x_df[i * kTileXK_Q8_0 + kqsx] = dptr[0] * ((ls & 254) - 127);
  }
}

// IQ5_KS: 8 fp32 scales a row (one per 32 values), row scale x ((scale byte & 254) - 127); bit 0
// of the scale byte picks the table half, carried here as the sixth index bit.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq5_ks(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  constexpr int qstep = 8;
  const int kqsx = threadIdx.x % qstep;

  const uint8_t* values = (const uint8_t*)iqk_iq5nl_values;

  uint32_t aux32[2];
  const uint8_t* a8 = (const uint8_t*)aux32;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * kWarpSize / qstep) {
    int i = i0 + threadIdx.y * (kWarpSize / qstep) + threadIdx.x / qstep;

    if (need_check) {
      i = min(i, i_max);
    }

    const float* dptr = (const float*)(x + (int64_t)i * stride);
    const float d = dptr[0];
    const block_iq5_ks* bxi = (const block_iq5_ks*)(dptr + 1) + kbx0;

    int qh = mmq_get_int_b4(bxi->qh, kqsx);

#pragma unroll
    for (int l = 0; l < qstep / 2; ++l) {
      const int ql = mmq_get_int_b4(bxi->qs, kqsx + qstep * l);
      aux32[0] = ((ql >> 0) & 0x0f0f0f0f) | ((qh & 0x01010101) << 4) | ((bxi->scales[2 * l + 0] & 1) * 0x20202020);
      aux32[1] = ((ql >> 4) & 0x0f0f0f0f) | ((qh & 0x02020202) << 3) | ((bxi->scales[2 * l + 1] & 1) * 0x20202020);
      qh >>= 2;

      x_qs[i * kTileXK_Q8_0 + kqsx + 16 * l + 0] =
          values[a8[0]] | (values[a8[1]] << 8) | (values[a8[2]] << 16) | (values[a8[3]] << 24);
      x_qs[i * kTileXK_Q8_0 + kqsx + 16 * l + 8] =
          values[a8[4]] | (values[a8[5]] << 8) | (values[a8[6]] << 16) | (values[a8[7]] << 24);
    }

    x_df[i * kTileXK_Q8_0 + kqsx] = d * ((bxi->scales[kqsx] & 254) - 127);
  }
}

// IQ3_KS: 8 fp32 scales a row (one per 32 values), row scale x (5-bit sub-block scale - 16).
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq3_ks(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  constexpr int qstep = 8;
  const int kqsx = threadIdx.x % qstep;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * kWarpSize / qstep) {
    int i = i0 + threadIdx.y * (kWarpSize / qstep) + threadIdx.x / qstep;

    if (need_check) {
      i = min(i, i_max);
    }

    const half* dptr = (const half*)(x + (int64_t)i * stride);
    const float d = __half2float(dptr[0]);
    const block_iq3_ks* bxi = (const block_iq3_ks*)(dptr + 1) + kbx0;

    int qh = mmq_get_int_b2(bxi->qh, kqsx);

    uint32_t extra32 = uint32_t(bxi->extra >> 8) * 0x01010101;

#pragma unroll
    for (int l = 0; l < qstep / 4; ++l) {
      const int ql = mmq_get_int_b2(bxi->qs, kqsx + qstep * l);
      uint32_t val1 = ((ql >> 0) & 0x33333333) | ((qh << 2) & 0x04040404) | ((extra32 << 3) & 0x08080808) |
                      ((qh << 4) & 0x40404040) | ((extra32 << 5) & 0x80808080);
      uint32_t val2 = ((ql >> 2) & 0x33333333) | ((qh << 1) & 0x04040404) | ((extra32 << 2) & 0x08080808) |
                      ((qh << 3) & 0x40404040) | ((extra32 << 4) & 0x80808080);
      int2 v1 = iqk_get_int_from_table_16(val1, iqk_iq3nl_values);
      int2 v2 = iqk_get_int_from_table_16(val2, iqk_iq3nl_values);

      extra32 >>= 4;
      qh >>= 4;

      x_qs[i * kTileXK_Q8_0 + kqsx + 32 * l + 0] = v1.x;
      x_qs[i * kTileXK_Q8_0 + kqsx + 32 * l + 8] = v2.x;
      x_qs[i * kTileXK_Q8_0 + kqsx + 32 * l + 16] = v1.y;
      x_qs[i * kTileXK_Q8_0 + kqsx + 32 * l + 24] = v2.y;
    }

    x_df[i * kTileXK_Q8_0 + kqsx] =
        d * (int(((bxi->scales[kqsx % 4] >> 4 * (kqsx / 4)) & 0xf) | (((bxi->extra >> kqsx) & 1) << 4)) - 16);
  }
}

// IQ2_KL: 8 fp32 scales a row (one per 32 values), row scale x (6-bit sub-block scale - 32).
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq2_kl(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kqsx = threadIdx.x / 4;

  uint32_t aux32[2];
  const uint8_t* a8 = (const uint8_t*)aux32;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += 4 * kWarps) {
    int i = i0 + 4 * threadIdx.y + threadIdx.x % 4;

    if (need_check) {
      i = min(i, i_max);
    }

    const half* dptr = (const half*)(x + (int64_t)i * stride);
    const float d = __half2float(dptr[0]);
    const block_iq2_kl* bxi = (const block_iq2_kl*)(dptr + 1) + kbx0;

#pragma unroll
    for (int j = 0; j < 2; ++j) {
      auto ql = mmq_get_int_b2(bxi->qs, 4 * (kqsx / 2) + 2 * (kqsx % 2) + j);
      auto qh = mmq_get_int_b2(bxi->qh, 2 * (kqsx % 2) + j) >> 2 * (kqsx / 2);
      aux32[0] = ((ql >> 0) & 0x0f0f0f0f) | ((qh << 4) & 0x10101010);
      aux32[1] = ((ql >> 4) & 0x0f0f0f0f) | ((qh << 3) & 0x10101010);
#pragma unroll
      for (int l = 0; l < 2; ++l) {
        int val1 = iqk_iq2kl_values[a8[2 * l + 0]] | (iqk_iq2kl_values[a8[2 * l + 1]] << 16);
        int val2 = iqk_iq2kl_values[a8[2 * l + 4]] | (iqk_iq2kl_values[a8[2 * l + 5]] << 16);
        x_qs[i * kTileXK_Q8_0 + 16 * (kqsx / 2) + 4 * (kqsx % 2) + 2 * j + l + 0] = val1;
        x_qs[i * kTileXK_Q8_0 + 16 * (kqsx / 2) + 4 * (kqsx % 2) + 2 * j + l + 8] = val2;
      }
    }

    int ls = int(((bxi->scales_l[kqsx % 4] >> 4 * (kqsx / 4)) & 0xf) | (((bxi->scales_h >> 2 * kqsx) & 3) << 4)) - 32;

    x_df[i * kTileXK_Q8_0 + kqsx] = d * ls;
  }
}

// IQ2_K: 16 fp32 scales a row (one per 16 values), block scale x (4-bit scale - 8): the block-16
// tile layout and products of IQ2_S.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq2_k(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  constexpr int qstep = 8;
  const int kqsx = threadIdx.x % qstep;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * kWarpSize / qstep) {
    int i = i0 + threadIdx.y * (kWarpSize / qstep) + threadIdx.x / qstep;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_iq2_k* bxi = (const block_iq2_k*)(x + (int64_t)i * stride) + kbx0;

    const float d = __half2float(bxi->d);
    uint16_t extra = bxi->extra >> (kqsx / 4);

    uint32_t extra32[2] = {uint32_t(extra & 0xff) * 0x01010101, uint32_t(extra >> 8) * 0x01010101};
#pragma unroll
    for (int l = 0; l < qstep / 4; ++l) {
      const int ql = mmq_get_int_b4(bxi->qs, kqsx + qstep * l);
      uint32_t val1 = ((ql >> 0) & 0x33333333) | ((extra32[l] << 2) & 0x44444444);
      uint32_t val2 = ((ql >> 2) & 0x33333333) | ((extra32[l] << 0) & 0x44444444);
      int2 v1 = iqk_get_int_from_table_8(val1, iqk_iq2nl_values);
      int2 v2 = iqk_get_int_from_table_8(val2, iqk_iq2nl_values);
      x_qs[i * kTileXK_Q3_K + kqsx + 32 * l + 0] = v1.x;
      x_qs[i * kTileXK_Q3_K + kqsx + 32 * l + 8] = v2.x;
      x_qs[i * kTileXK_Q3_K + kqsx + 32 * l + 16] = v1.y;
      x_qs[i * kTileXK_Q3_K + kqsx + 32 * l + 24] = v2.y;
    }

    x_df[i * kTileXK_Q3_K + 2 * kqsx + 0] = d * (((bxi->scales[kqsx] >> 0) & 0xf) - 8);
    x_df[i * kTileXK_Q3_K + 2 * kqsx + 1] = d * (((bxi->scales[kqsx] >> 4) & 0xf) - 8);
  }
}

// IQ3_K: the block-16 tile of IQ2_K; block scale x +-(2 x (4-bit magnitude) + 1). Fields of 16
// bits: a 110-byte block keeps a 2-byte address only.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq3_k(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  constexpr int qstep = 8;
  const int kqsx = threadIdx.x % qstep;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * kWarpSize / qstep) {
    int i = i0 + threadIdx.y * (kWarpSize / qstep) + threadIdx.x / qstep;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_iq3_k* bxi = (const block_iq3_k*)(x + (int64_t)i * stride) + kbx0;

    const float d = __half2float(bxi->d);

    uint16_t extra = bxi->extra >> (kqsx / 4);
    uint32_t extra32[2] = {uint32_t(extra & 0xff) * 0x01010101, uint32_t(extra >> 8) * 0x01010101};
    int qh = mmq_get_int_b2(bxi->qh, kqsx);

#pragma unroll
    for (int l = 0; l < qstep / 4; ++l) {
      const int ql = mmq_get_int_b2(bxi->qs, kqsx + qstep * l);
      uint32_t val1 = ((ql >> 0) & 0x33333333) | ((extra32[l] << 3) & 0x88888888) | ((qh << 2) & 0x04040404) |
                      ((qh << 4) & 0x40404040);
      uint32_t val2 = ((ql >> 2) & 0x33333333) | ((extra32[l] << 1) & 0x88888888) | ((qh << 1) & 0x04040404) |
                      ((qh << 3) & 0x40404040);
      int2 v1 = iqk_get_int_from_table_16(val1, iqk_iq3nl_values);
      int2 v2 = iqk_get_int_from_table_16(val2, iqk_iq3nl_values);

      qh >>= 4;

      x_qs[i * kTileXK_Q3_K + kqsx + 32 * l + 0] = v1.x;
      x_qs[i * kTileXK_Q3_K + kqsx + 32 * l + 8] = v2.x;
      x_qs[i * kTileXK_Q3_K + kqsx + 32 * l + 16] = v1.y;
      x_qs[i * kTileXK_Q3_K + kqsx + 32 * l + 24] = v2.y;
    }

    const uint16_t sh = bxi->scales_h >> 2 * kqsx;
    x_df[i * kTileXK_Q3_K + 2 * kqsx + 0] = d * ((2 * (bxi->scales_l[kqsx] & 0xf) + 1) * (sh & 1 ? -1 : 1));
    x_df[i * kTileXK_Q3_K + 2 * kqsx + 1] = d * ((2 * (bxi->scales_l[kqsx] >> 4) + 1) * (sh & 2 ? -1 : 1));
  }
}

// IQ4_K: block scale x (6-bit scale - 32); the table bit of a 16 values is a packed byte add
// (the shifted half of the iq4k table is the first half plus 4).
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq4_k(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  constexpr int qstep = 8;
  const int kqsx = threadIdx.x % qstep;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * kWarpSize / qstep) {
    int i = i0 + threadIdx.y * (kWarpSize / qstep) + threadIdx.x / qstep;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_iq4_k* bxi = (const block_iq4_k*)(x + (int64_t)i * stride) + kbx0;
    const uint16_t extra = bxi->extra >> 2 * kqsx;

    const int add_l = 0x04040404 & -(extra & 1);
    const int add_h = 0x04040404 & -((extra >> 1) & 1);

#pragma unroll
    for (int l = 0; l < qstep / 2; ++l) {
      const int q4 = mmq_get_int_b4(bxi->qs, (qstep / 2) * kqsx + l);
      const int2 v = iqk_get_int_from_table_16(q4, iqk_iq4k_values);
      x_qs[i * kTileXK_Q3_K + 8 * kqsx + l + 0] = v.x + add_l;
      x_qs[i * kTileXK_Q3_K + 8 * kqsx + l + 4] = v.y + add_h;
    }

    const uint8_t sh = bxi->scales_h[kqsx / 2] >> 4 * (kqsx % 2);
    const int ls1 = ((bxi->scales_l[kqsx] & 0xf) | ((sh << 4) & 0x30)) - 32;
    const int ls2 = ((bxi->scales_l[kqsx] >> 4) | ((sh << 2) & 0x30)) - 32;

    const float d = __half2float(bxi->d);
    x_df[i * kTileXK_Q3_K + 2 * kqsx + 0] = d * ls1;
    x_df[i * kTileXK_Q3_K + 2 * kqsx + 1] = d * ls2;
  }
}

// IQ5_K: block scale x (6-bit scale - 32); the fifth code bit (qh) and the table bit are part of
// the index into the 64-entry iq5nl table.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq5_k(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  constexpr int qstep = 8;
  const int kqsx = threadIdx.x % qstep;

  uint32_t aux32[2];
  const uint8_t* aux8 = (const uint8_t*)aux32;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * kWarpSize / qstep) {
    int i = i0 + threadIdx.y * (kWarpSize / qstep) + threadIdx.x / qstep;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_iq5_k* bxi = (const block_iq5_k*)(x + (int64_t)i * stride) + kbx0;

    int qh = mmq_get_int_b4(bxi->qh, kqsx);
    uint16_t extra = bxi->extra >> (kqsx / 4);

#pragma unroll
    for (int l = 0; l < qstep / 2; ++l) {
      const int ql = mmq_get_int_b4(bxi->qs, kqsx + qstep * l);
      aux32[0] = ((ql >> 0) & 0x0f0f0f0f) | ((qh & 0x01010101) << 4) | ((extra & 1) * 0x20202020);
      aux32[1] = ((ql >> 4) & 0x0f0f0f0f) | ((qh & 0x02020202) << 3) | ((extra & 4) * 0x08080808);
      qh >>= 2;
      extra >>= 4;

      x_qs[i * kTileXK_Q3_K + kqsx + 16 * l + 0] = iqk_get_int_from_table_bytes(aux8 + 0, iqk_iq5nl_values);
      x_qs[i * kTileXK_Q3_K + kqsx + 16 * l + 8] = iqk_get_int_from_table_bytes(aux8 + 4, iqk_iq5nl_values);
    }

    const uint8_t sh = bxi->scales_h[kqsx / 2] >> 4 * (kqsx % 2);
    const int ls1 = ((bxi->scales_l[kqsx] & 0xf) | ((sh << 4) & 0x30)) - 32;
    const int ls2 = ((bxi->scales_l[kqsx] >> 4) | ((sh << 2) & 0x30)) - 32;

    const float d = __half2float(bxi->d);
    x_df[i * kTileXK_Q3_K + 2 * kqsx + 0] = d * ls1;
    x_df[i * kTileXK_Q3_K + 2 * kqsx + 1] = d * ls2;
  }
}

// IQ6_K: block scale x the int8 scale of a 16 values, multiplied into fp32 here (ik keeps the
// int8 scales for its Q6_K tile product); two high code bits a value (qh), the table bit part of
// the index into the 128-entry int8 table.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq6_k(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  constexpr int qstep = 8;
  const int kqsx = threadIdx.x % qstep;

  int qh[2];
  uint32_t aux32[2];
  const uint8_t* aux8 = (const uint8_t*)aux32;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * kWarpSize / qstep) {
    int i = i0 + threadIdx.y * (kWarpSize / qstep) + threadIdx.x / qstep;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_iq6_k* bxi = (const block_iq6_k*)(x + (int64_t)i * stride) + kbx0;

    const float d = __half2float(bxi->d);
    uint16_t extra = bxi->extra >> (kqsx / 4);

    qh[0] = mmq_get_int_b4(bxi->qh, kqsx + 0);
    qh[1] = mmq_get_int_b4(bxi->qh, kqsx + 8);

#pragma unroll
    for (int l = 0; l < qstep / 2; ++l) {
      const int ql = mmq_get_int_b4(bxi->qs, kqsx + qstep * l);
      aux32[0] = ((ql >> 0) & 0x0f0f0f0f) | ((qh[l / 2] & 0x03030303) << 4) | ((extra & 1) * 0x40404040);
      aux32[1] = ((ql >> 4) & 0x0f0f0f0f) | ((qh[l / 2] & 0x0c0c0c0c) << 2) | ((extra & 4) * 0x10101010);
      qh[l / 2] >>= 4;
      extra >>= 4;

      x_qs[i * kTileXK_Q3_K + kqsx + 16 * l + 0] = iqk_get_int_from_table_bytes(aux8 + 0, iqk_iq6nl_values);
      x_qs[i * kTileXK_Q3_K + kqsx + 16 * l + 8] = iqk_get_int_from_table_bytes(aux8 + 4, iqk_iq6nl_values);
    }

    x_df[i * kTileXK_Q3_K + 2 * kqsx + 0] = d * bxi->scales[2 * kqsx + 0];
    x_df[i * kTileXK_Q3_K + 2 * kqsx + 1] = d * bxi->scales[2 * kqsx + 1];
  }
}

// The trellis types: a thread makes one group of 8 values of a row with the generator of
// iqk_types.cuh; 8 fp32 scales a row (one per 32 values).
//
// IQ1_KT: row scale x iq4k[4 bits of sh]. Here a thread makes a whole 32-value sub-block of a
// row (four groups) and its scale: the sub-block's index bits are one word of ql, one word of qh
// and one byte of sh, three loads for 32 values. (With one group a thread the three were byte
// loads for 8 values, and the 128-row builds kept the addresses of 16 rows of them on the stack.)
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq1_kt(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);
  static_assert(mmq_y % (4 * kWarps) == 0, "four rows a warp and pass");

  const int ib32 = threadIdx.x % 8;
  const int nibble = 4 * (ib32 / 4);

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * 4) {
    int i = i0 + threadIdx.y * 4 + threadIdx.x / (kWarpSize / 4);

    if (need_check) {
      i = min(i, i_max);
    }

    const float* dptr = (const float*)(x + (int64_t)i * stride);
    const block_iq1_kt* bxi = (const block_iq1_kt*)(dptr + 1) + kbx0;
    // the 4-bit scale and the 13th index bits; the low bytes and the 4-bit middles of the four
    // groups (a block is whole words behind a float: both words are aligned)
    const uint32_t sh = bxi->sh[ib32];
    const uint32_t ql = *(const uint32_t*)(bxi->ql + 4 * ib32);
    const uint32_t qh = *(const uint32_t*)(bxi->qh + 4 * (ib32 % 4));

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t val =
          ((ql >> 8 * j) & 0xff) + (((qh >> (8 * j + nibble)) & 0xf) << 8) + (((sh >> (4 + j)) & 1) << 12) + 4096;
      const int v0 = iqk_trellis4(val);
      const int v1 = iqk_trellis4(val);
      x_qs[i * kTileXK_Q8_0 + 8 * ib32 + 2 * j + 0] = v0;
      x_qs[i * kTileXK_Q8_0 + 8 * ib32 + 2 * j + 1] = v1;
    }

    const int ls = iqk_iq4k_values[sh & 0xf];
    x_df[i * kTileXK_Q8_0 + ib32] = dptr[0] * ls;
  }
}

// IQ2_KT: row scale x iq4k[4 bits]; no further factor (see the note at the top).
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq2_kt(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kqsx = threadIdx.x;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps) {
    int i = i0 + threadIdx.y;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_iq2_kt* bxi = (const block_iq2_kt*)(x + (int64_t)i * stride + sizeof(float)) + kbx0;

    const int ib32 = kqsx / 4;
    const int j = kqsx % 4;
    const auto ql = (const uint16_t*)bxi->ql;
    uint32_t val = ql[4 * ib32 + j] + 4096;
    const int v0 = iqk_trellis4(val);
    const int v1 = iqk_trellis4(val);
    x_qs[i * kTileXK_Q8_0 + 8 * ib32 + 2 * j + 0] = v0;
    x_qs[i * kTileXK_Q8_0 + 8 * ib32 + 2 * j + 1] = v1;
  }

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * 4) {
    int i = i0 + threadIdx.y * 4 + threadIdx.x / (kWarpSize / 4);

    if (need_check) {
      i = min(i, i_max);
    }

    const float* dptr = (const float*)(x + (int64_t)i * stride);
    const float d = dptr[0];
    const block_iq2_kt* bxi = (const block_iq2_kt*)(dptr + 1) + kbx0;
    const int ib32 = threadIdx.x % 8;
    const int ls = iqk_iq4k_values[(bxi->scales[ib32 % 4] >> 4 * (ib32 / 4)) & 0xf];

    x_df[i * kTileXK_Q8_0 + threadIdx.x % 8] = d * ls;
  }
}

// IQ3_KT: (row scale x 1.01) x the 4-bit scale; magnitudes with one sign bit a weight.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq3_kt(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kqsx = threadIdx.x;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps) {
    int i = i0 + threadIdx.y;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_iq3_kt* bxi = (const block_iq3_kt*)(x + (int64_t)i * stride + sizeof(float)) + kbx0;

    const int ib32 = kqsx / 4;
    const int j = kqsx % 4;
    const auto ql = (const uint16_t*)bxi->ql;
    const auto qh = (const uint32_t*)bxi->qh;
    const uint32_t mask = 0x01010101u << ib32;
    uint32_t val = ql[4 * ib32 + j] + 4096;
    const int v0 = iqk_trellis4_signed(val, __vcmpne4(qh[2 * j + 0] & mask, 0));
    const int v1 = iqk_trellis4_signed(val, __vcmpne4(qh[2 * j + 1] & mask, 0));
    x_qs[i * kTileXK_Q8_0 + 8 * ib32 + 2 * j + 0] = v0;
    x_qs[i * kTileXK_Q8_0 + 8 * ib32 + 2 * j + 1] = v1;
  }

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * 4) {
    int i = i0 + threadIdx.y * 4 + threadIdx.x / (kWarpSize / 4);

    if (need_check) {
      i = min(i, i_max);
    }

    const float* dptr = (const float*)(x + (int64_t)i * stride);
    const float d = dptr[0] * 1.01f;
    const block_iq3_kt* bxi = (const block_iq3_kt*)(dptr + 1) + kbx0;
    const int ib32 = threadIdx.x % 8;
    const int ls = (bxi->scales[ib32 % 4] >> 4 * (ib32 / 4)) & 0xf;

    x_df[i * kTileXK_Q8_0 + threadIdx.x % 8] = d * ls;
  }
}

// IQ4_KT: a thread makes two groups of 4 values of a row; row scale x (7-bit scale - 64).
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq4_kt(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kqsx = threadIdx.x;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps) {
    int i = i0 + threadIdx.y;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_iq4_kt* bxi = (const block_iq4_kt*)(x + (int64_t)i * stride + sizeof(float)) + kbx0;

    const int ib32 = kqsx / 4;
    const int j = kqsx % 4;
    const auto shb = bxi->qs;
    const auto ql = (const uint8_t*)(shb + 8);
    const auto qh = ql + 64;
    const uint32_t sh = shb[ib32] >> (8 + 6 * j);
    const uint32_t offset = 4096 + ((shb[ib32] & 1) << 15);
    const int shift = 8 - 4 * (ib32 / 4);
    uint32_t val1 =
        offset + ql[8 * ib32 + 2 * j + 0] + ((qh[8 * (ib32 % 4) + 2 * j + 0] << shift) & 0xf00) + ((sh & 7) << 12);
    uint32_t val2 =
        offset + ql[8 * ib32 + 2 * j + 1] + ((qh[8 * (ib32 % 4) + 2 * j + 1] << shift) & 0xf00) + ((sh & 56) << 9);
    x_qs[i * kTileXK_Q8_0 + 8 * ib32 + 2 * j + 0] = iqk_trellis4(val1);
    x_qs[i * kTileXK_Q8_0 + 8 * ib32 + 2 * j + 1] = iqk_trellis4(val2);
  }

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * 4) {
    int i = i0 + threadIdx.y * 4 + threadIdx.x / (kWarpSize / 4);

    if (need_check) {
      i = min(i, i_max);
    }

    const float* dptr = (const float*)(x + (int64_t)i * stride);
    const block_iq4_kt* bxi = (const block_iq4_kt*)(dptr + 1) + kbx0;
    const int ls = (bxi->qs[threadIdx.x % 8] & 0xff) >> 1;

    x_df[i * kTileXK_Q8_0 + threadIdx.x % 8] = dptr[0] * (ls - 64);
  }
}

// Q6_0: eight blocks of 32 values a tile row, each with its own half scale: 8 fp32 scales a row,
// the codes minus 32 (iqk_q6_0_values, as the vector kernel).
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_q6_0(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kqsx = threadIdx.x / 4;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += 4 * kWarps) {
    int i = i0 + 4 * threadIdx.y + threadIdx.x % 4;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_q6_0* bxi = ((const block_q6_0_x8*)(x + (int64_t)i * stride) + kbx0)->b + kqsx;

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int2 v = iqk_q6_0_values(bxi, j);
      x_qs[i * kTileXK_Q8_0 + 8 * kqsx + j + 0] = v.x;
      x_qs[i * kTileXK_Q8_0 + 8 * kqsx + j + 4] = v.y;
    }
    x_df[i * kTileXK_Q8_0 + kqsx] = __half2float(bxi->d);
  }
}

// Q8_KV: the row's int8 values as they are, the row's float scale for each of the 8 runs of 32.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_q8_kv(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kqsx = threadIdx.x / 4;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += 4 * kWarps) {
    int i = i0 + 4 * threadIdx.y + threadIdx.x % 4;

    if (need_check) {
      i = min(i, i_max);
    }

    const float* dptr = (const float*)(x + (int64_t)i * stride);
    const block_q8_kv* bxi = (const block_q8_kv*)((const char*)dptr + Q8_KV_ROW_META) + kbx0;

#pragma unroll
    for (int j = 0; j < 8; ++j) {
      x_qs[i * kTileXK_Q8_0 + 8 * kqsx + j] = mmq_get_int_b4(bxi->qs, 8 * kqsx + j);
    }
    x_df[i * kTileXK_Q8_0 + kqsx] = dptr[0];
  }
}

// IQ1_S_R4, as rows: eight blocks of 32 values a tile row, the values in eighths (8 g +- 1,
// iqk_iq1_r4_values, as the vector kernel) and the block's scale: 8 fp32 scales a row.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq1_s_r4(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kqsx = threadIdx.x / 4;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += 4 * kWarps) {
    int i = i0 + 4 * threadIdx.y + threadIdx.x % 4;

    if (need_check) {
      i = min(i, i_max);
    }

    const char* row = x + (int64_t)i * stride;
    const block_iq1_s_r4_row* bxi = ((const block_iq1_s_r4_x8*)(row + IQ1_S_R4_ROW_META) + kbx0)->b + kqsx;
    const uint32_t qh = bxi->qh;
    const bool minus = qh & 0x8000;

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int2 v = iqk_iq1_r4_values(bxi->qs[j] | (((qh >> 3 * j) & 7) << 8), minus);
      x_qs[i * kTileXK_Q8_0 + 8 * kqsx + 2 * j + 0] = v.x;
      x_qs[i * kTileXK_Q8_0 + 8 * kqsx + 2 * j + 1] = v.y;
    }
    x_df[i * kTileXK_Q8_0 + kqsx] = iqk_iq1_s_r4_scale(__half2float(*(const half*)row), qh);
  }
}

// IQ1_M_R4, as rows: the block-16 tile (16 fp32 scales a row): a thread takes one block of 32
// values, two runs of 16 with their 4-bit scale; the values in eighths as IQ1_S_R4's.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq1_m_r4(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  constexpr int qstep = 8;
  const int kqsx = threadIdx.x % qstep;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * kWarpSize / qstep) {
    int i = i0 + threadIdx.y * (kWarpSize / qstep) + threadIdx.x / qstep;

    if (need_check) {
      i = min(i, i_max);
    }

    const char* row = x + (int64_t)i * stride;
    const block_iq1_m_r4_row* bxi = ((const block_iq1_m_r4_x8*)(row + IQ1_M_R4_ROW_META) + kbx0)->b + kqsx;

#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int qh = bxi->qh[r];
      const int2 v1 = iqk_iq1_r4_values(bxi->qs[2 * r + 0] | ((qh & 0x07) << 8), qh & 0x08);
      const int2 v2 = iqk_iq1_r4_values(bxi->qs[2 * r + 1] | ((qh & 0x70) << 4), qh & 0x80);
      x_qs[i * kTileXK_Q3_K + 8 * kqsx + 4 * r + 0] = v1.x;
      x_qs[i * kTileXK_Q3_K + 8 * kqsx + 4 * r + 1] = v1.y;
      x_qs[i * kTileXK_Q3_K + 8 * kqsx + 4 * r + 2] = v2.x;
      x_qs[i * kTileXK_Q3_K + 8 * kqsx + 4 * r + 3] = v2.y;
    }

    const float d = 0.125f * __half2float(*(const half*)row);
    x_df[i * kTileXK_Q3_K + 2 * kqsx + 0] = d * (bxi->scales & 0xf);
    x_df[i * kTileXK_Q3_K + 2 * kqsx + 1] = d * (bxi->scales >> 4);
  }
}

// Q8_K_R8, as rows: the block's int8 values as they are, its half scale for each of the 8 runs
// of 32.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_q8_k_r8(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kqsx = threadIdx.x / 4;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += 4 * kWarps) {
    int i = i0 + 4 * threadIdx.y + threadIdx.x % 4;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_q8_k_r8_row* bxi = (const block_q8_k_r8_row*)(x + (int64_t)i * stride) + kbx0;

#pragma unroll
    for (int j = 0; j < 8; ++j) {
      x_qs[i * kTileXK_Q8_0 + 8 * kqsx + j] = mmq_get_int_b2(bxi->qs, 8 * kqsx + j);
    }
    x_df[i * kTileXK_Q8_0 + kqsx] = __half2float(bxi->d);
  }
}

// IQ2_BN: a thread takes a run of 32 values (two quarters of a block of 64); the row's float
// scale for each of the 8 runs.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq2_bn(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kqsx = threadIdx.x / 4;
  const int q = 2 * (kqsx % 2);

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += 4 * kWarps) {
    int i = i0 + 4 * threadIdx.y + threadIdx.x % 4;

    if (need_check) {
      i = min(i, i_max);
    }

    const float* dptr = (const float*)(x + (int64_t)i * stride);
    const block_iq2_bn* bxi = ((const block_iq2_bn_x4*)(dptr + 1) + kbx0)->b + kqsx / 2;

#pragma unroll
    for (int j = 0; j < 4; ++j) {
      x_qs[i * kTileXK_Q8_0 + 8 * kqsx + j + 0] = iqk_iq2_bn_values(bxi, q + 0, j);
      x_qs[i * kTileXK_Q8_0 + 8 * kqsx + j + 4] = iqk_iq2_bn_values(bxi, q + 1, j);
    }
    x_df[i * kTileXK_Q8_0 + kqsx] = dptr[0];
  }
}

// IQ1_BN: a thread takes a run of 32 values (two runs of 16 of a block of 64); the row's half
// scale for each of the 8 runs.
template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq1_bn(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kqsx = threadIdx.x / 4;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += 4 * kWarps) {
    int i = i0 + 4 * threadIdx.y + threadIdx.x % 4;

    if (need_check) {
      i = min(i, i_max);
    }

    const char* row = x + (int64_t)i * stride;
    const block_iq1_bn* bxi = ((const block_iq1_bn_x4*)(row + IQ1_BN_ROW_META) + kbx0)->b + kqsx / 2;

#pragma unroll
    for (int l = 0; l < 2; ++l) {
      int val[4];
      iqk_iq1_bn_values(bxi, 2 * (kqsx % 2) + l, val);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        x_qs[i * kTileXK_Q8_0 + 8 * kqsx + 4 * l + j] = val[j];
      }
    }
    x_df[i * kTileXK_Q8_0 + kqsx] = __half2float(*(const half*)row);
  }
}

template <int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void load_tiles_iq2_s(
    const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + kTileNeK * 2);

  constexpr int threads_per_row = (256 / (4 * kQR2_S)) / 2;
  constexpr int nrows = kWarpSize / threads_per_row;
  const int kqsx = threadIdx.x % threads_per_row;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * nrows) {
    int i = i0 + threadIdx.y * nrows + threadIdx.x / threads_per_row;

    if (need_check) {
      i = min(i, i_max);
    }

    const block_iq2_s* bxi = (const block_iq2_s*)(x + (int64_t)i * stride) + kbx0;

    const int qs_packed = mmq_get_int_b2(bxi->qs, kqsx);
    const uint8_t* qs = (const uint8_t*)&qs_packed;

    const int qh = bxi->qh[kqsx];

    const int signs_packed_32 = mmq_get_int_b2(bxi->qs, QK_K / 32 + kqsx);
    const uint8_t* signs_packed_8 = (const uint8_t*)&signs_packed_32;

#pragma unroll
    for (int l = 0; l < kQR2_S; ++l) {
      const int* grid_pos = (const int*)(iq2s_grid + (qs[l] | ((qh << (8 - 2 * l)) & 0x300)));

      const int signs0 = __vcmpne4(((signs_packed_8[l] & 0x03) << 7) | ((signs_packed_8[l] & 0x0C) << 21), 0x00000000);
      const int signs1 = __vcmpne4(((signs_packed_8[l] & 0x30) << 3) | ((signs_packed_8[l] & 0xC0) << 17), 0x00000000);

      const int grid_l = __vsub4(grid_pos[0] ^ signs0, signs0);
      const int grid_h = __vsub4(grid_pos[1] ^ signs1, signs1);

      x_qs[i * kTileXK_Q3_K + 8 * kqsx + (2 * l + 0)] = grid_l;
      x_qs[i * kTileXK_Q3_K + 8 * kqsx + (2 * l + 1)] = grid_h;
    }

    const int ls = bxi->scales[kqsx];
    const float d = __half2float(bxi->d);
    x_df[i * kTileXK_Q3_K + 2 * kqsx + 0] = ((ls & 0x0F) * d + d / 2) / 4;
    x_df[i * kTileXK_Q3_K + 2 * kqsx + 1] = ((ls >> 4) * d + d / 2) / 4;
  }
}

// ----------------------------------------------------------------------------------------------
// Tile products. x: the loaded x tile; y: mmq_x columns of one block_q8_1_mmq (36 words each);
// k00: 0 or 32, the half of the 64-word x tile that this y block covers.

// The products, by the float parameters of a row. kScale32, kScale16: a scale a 32 or a 16 values
// on the D4 activation layout. kPair32: a scale and a min a 32 values, the block sums of
// quantize_mmq_q8_1_ds4 (Q4_1, Q5_1, Q4_K, Q5_K). kPair16: a scale and a min a 16 values on the D4
// layout (Q2_K).
enum class MmqProduct { kScale32, kScale16, kPair32, kPair16, kOther };

// What a product returns: its name and no value. MmqTraits<kType>::dot returns what its product
// does, so a kernel with a form of its own of the products (mmq_staged.cuh) can check at compile
// time that it runs the form of the one the type's traits call.
template <MmqProduct kProduct>
struct MmqProductName {};

template <int mmq_x, int mmq_y>
static __device__ __forceinline__ MmqProductName<MmqProduct::kScale32>
vec_dot_q8_0_q8_1_mma(const int* __restrict__ x, const int* __restrict__ y, float* __restrict__ sum, const int k00) {
  typedef tile<16, 8, int> tile_A;
  typedef tile<8, 8, int> tile_B;
  typedef tile<16, 8, int> tile_C;

  constexpr int granularity = mmq_granularity(mmq_x);
  constexpr int rows_per_warp = 2 * granularity;
  constexpr int ntx = rows_per_warp / tile_C::I;

  y += (threadIdx.y % ntx) * (tile_C::J * kTileYK);

  const int* x_qs = (const int*)x;
  const float* x_df = (const float*)x_qs + 2 * kTileNeK;
  const int* y_qs = (const int*)y + 4;
  const float* y_df = (const float*)y;

  tile_A A[ntx][kTileNeK / kQI8_0];
  float dA[ntx][tile_C::ne / 2][kTileNeK / kQI8_0];

  const int i0 = (threadIdx.y / ntx) * rows_per_warp;

#pragma unroll
  for (int n = 0; n < ntx; ++n) {
#pragma unroll
    for (int k01 = 0; k01 < kTileNeK; k01 += kQI8_0) {
      const int k0 = k00 + k01;
      load_ldmatrix(A[n][k01 / kQI8_0], x_qs + (i0 + n * tile_A::I) * kTileXK_Q8_0 + k0, kTileXK_Q8_0);
    }

#pragma unroll
    for (int l = 0; l < tile_C::ne / 2; ++l) {
      const int i = i0 + n * tile_A::I + tile_C::get_i(2 * l);
#pragma unroll
      for (int k01 = 0; k01 < kTileNeK; k01 += kQI8_0) {
        const int k0 = k00 + k01;
        dA[n][l][k01 / kQI8_0] = x_df[i * kTileXK_Q8_0 + k0 / kQI8_0];
      }
    }
  }

#pragma unroll
  for (int j0 = 0; j0 < mmq_x; j0 += ntx * tile_C::J) {
#pragma unroll
    for (int k01 = 0; k01 < kTileNeK; k01 += kQI8_0) {
      tile_B B;
      float dB[tile_C::ne / 2];

      load_generic(B, y_qs + j0 * kTileYK + k01, kTileYK);  // faster than load_ldmatrix

#pragma unroll
      for (int l = 0; l < tile_C::ne / 2; ++l) {
        const int j = j0 + tile_C::get_j(l);
        dB[l] = y_df[j * kTileYK + k01 / kQI8_1];
      }

#pragma unroll
      for (int n = 0; n < ntx; ++n) {
        tile_C C;
        mma(C, A[n][k01 / kQI8_0], B);

#pragma unroll
        for (int l = 0; l < tile_C::ne; ++l) {
          sum[(j0 / tile_C::J + n) * tile_C::ne + l] += C.x[l] * dA[n][l / 2][k01 / kQI8_0] * dB[l % 2];
        }
      }
    }
  }
  return {};
}

template <int mmq_x, int mmq_y>
static __device__ __forceinline__ MmqProductName<MmqProduct::kScale16>
vec_dot_q8_0_16_q8_1_mma(const int* __restrict__ x, const int* __restrict__ y, float* __restrict__ sum, const int k00) {
  typedef tile<16, 4, int> tile_A;
  typedef tile<16, 8, int> tile_A_8;
  typedef tile<8, 4, int> tile_B;
  typedef tile<16, 8, int> tile_C;

  constexpr int granularity = mmq_granularity(mmq_x);
  constexpr int rows_per_warp = 2 * granularity;
  constexpr int ntx = rows_per_warp / tile_C::I;

  y += (threadIdx.y % ntx) * (tile_C::J * kTileYK);

  const int* x_qs = (const int*)x;
  const float* x_df = (const float*)x_qs + kTileNeK * 2;
  const int* y_qs = (const int*)y + 4;
  const float* y_df = (const float*)y;

  const int i0 = (threadIdx.y / ntx) * (ntx * tile_A::I);

  tile_A A[ntx][8];
  float dA[ntx][tile_C::ne / 2][8];

#pragma unroll
  for (int n = 0; n < ntx; ++n) {
#pragma unroll
    for (int k01 = 0; k01 < kTileNeK; k01 += 8) {
      const int k0 = k00 + k01;
      load_ldmatrix(((tile_A_8*)A[n])[k01 / 8], x_qs + (i0 + n * tile_A::I) * kTileXK_Q3_K + k0, kTileXK_Q3_K);
    }

#pragma unroll
    for (int l = 0; l < tile_C::ne / 2; ++l) {
      const int i = i0 + n * tile_C::I + tile_C::get_i(2 * l);
#pragma unroll
      for (int k01 = 0; k01 < kTileNeK; k01 += 4) {
        const int k0 = k00 + k01;
        dA[n][l][k01 / 4] = x_df[i * kTileXK_Q3_K + k0 / 4];
      }
    }
  }

#pragma unroll
  for (int j0 = 0; j0 < mmq_x; j0 += ntx * tile_C::J) {
#pragma unroll
    for (int k01 = 0; k01 < kTileNeK; k01 += 8) {  // QR3_K * VDR_Q3_K_Q8_1_MMQ
      tile_B B[2];
      float dB[tile_C::ne / 2];

      load_generic(B[0], y_qs + j0 * kTileYK + (k01 + 0), kTileYK);
      load_generic(B[1], y_qs + j0 * kTileYK + (k01 + tile_B::J), kTileYK);

#pragma unroll
      for (int l = 0; l < tile_C::ne / 2; ++l) {
        const int j = j0 + tile_C::get_j(l);
        dB[l] = y_df[j * kTileYK + k01 / kQI8_1];
      }

#pragma unroll
      for (int n = 0; n < ntx; ++n) {
        tile_C C[2];
        mma(C[0], A[n][k01 / 4 + 0], B[0]);
        mma(C[1], A[n][k01 / 4 + 1], B[1]);

#pragma unroll
        for (int l = 0; l < tile_C::ne; ++l) {
          sum[(j0 / tile_C::J + n) * tile_C::ne + l] +=
              dB[l % 2] * (C[0].x[l] * dA[n][l / 2][k01 / 4 + 0] + C[1].x[l] * dA[n][l / 2][k01 / 4 + 1]);
        }
      }
    }
  }
  return {};
}

// ----------------------------------------------------------------------------------------------

template <int kType>
struct MmqTraits;

template <>
struct MmqTraits<GGML_TYPE_IQ2_S_ID> {
  static constexpr int kTileXK = kTileXK_Q3_K;
  static constexpr int kRowMeta = 0;
  static constexpr int kBlockBytes = sizeof(block_iq2_s);
  static constexpr int kAlignment = 2;
  template <int mmq_y, bool need_check, int kWarps = kNWarps>
  static __device__ __forceinline__ void load(const char* x, int* t, int kb, int i_max, int stride) {
    load_tiles_iq2_s<mmq_y, need_check, kWarps>(x, t, kb, i_max, stride);
  }
  template <int mmq_x, int mmq_y>
  static __device__ __forceinline__ MmqProductName<MmqProduct::kScale16>
  dot(const int* x, const int* y, float* sum, int k00) {
    return vec_dot_q8_0_16_q8_1_mma<mmq_x, mmq_y>(x, y, sum, k00);
  }
};

template <>
struct MmqTraits<GGML_TYPE_IQ4_KS_ID> {
  static constexpr int kTileXK = kTileXK_Q8_0;
  static constexpr int kRowMeta = IQ4_KS_ROW_META;
  static constexpr int kBlockBytes = sizeof(block_iq4_ks);
  static constexpr int kAlignment = 4;
  template <int mmq_y, bool need_check, int kWarps = kNWarps>
  static __device__ __forceinline__ void load(const char* x, int* t, int kb, int i_max, int stride) {
    load_tiles_iq4_ks<mmq_y, need_check, kWarps>(x, t, kb, i_max, stride);
  }
  template <int mmq_x, int mmq_y>
  static __device__ __forceinline__ MmqProductName<MmqProduct::kScale32>
  dot(const int* x, const int* y, float* sum, int k00) {
    return vec_dot_q8_0_q8_1_mma<mmq_x, mmq_y>(x, y, sum, k00);
  }
};

template <>
struct MmqTraits<GGML_TYPE_IQ2_KS_ID> {
  static constexpr int kTileXK = kTileXK_Q8_0;
  static constexpr int kRowMeta = IQ2_KS_ROW_META;
  static constexpr int kBlockBytes = sizeof(block_iq2_ks);
  static constexpr int kAlignment = 2;
  template <int mmq_y, bool need_check, int kWarps = kNWarps>
  static __device__ __forceinline__ void load(const char* x, int* t, int kb, int i_max, int stride) {
    load_tiles_iq2_ks<mmq_y, need_check, kWarps>(x, t, kb, i_max, stride);
  }
  template <int mmq_x, int mmq_y>
  static __device__ __forceinline__ MmqProductName<MmqProduct::kScale32>
  dot(const int* x, const int* y, float* sum, int k00) {
    return vec_dot_q8_0_q8_1_mma<mmq_x, mmq_y>(x, y, sum, k00);
  }
};

template <>
struct MmqTraits<GGML_TYPE_IQ4_KSS_ID> {
  static constexpr int kTileXK = kTileXK_Q8_0;
  static constexpr int kRowMeta = IQ4_KSS_ROW_META;
  static constexpr int kBlockBytes = sizeof(block_iq4_kss);
  static constexpr int kAlignment = 4;
  template <int mmq_y, bool need_check, int kWarps = kNWarps>
  static __device__ __forceinline__ void load(const char* x, int* t, int kb, int i_max, int stride) {
    load_tiles_iq4_kss<mmq_y, need_check, kWarps>(x, t, kb, i_max, stride);
  }
  template <int mmq_x, int mmq_y>
  static __device__ __forceinline__ MmqProductName<MmqProduct::kScale32>
  dot(const int* x, const int* y, float* sum, int k00) {
    return vec_dot_q8_0_q8_1_mma<mmq_x, mmq_y>(x, y, sum, k00);
  }
};

template <>
struct MmqTraits<GGML_TYPE_IQ5_KS_ID> {
  static constexpr int kTileXK = kTileXK_Q8_0;
  static constexpr int kRowMeta = IQ5_KS_ROW_META;
  static constexpr int kBlockBytes = sizeof(block_iq5_ks);
  static constexpr int kAlignment = 4;
  template <int mmq_y, bool need_check, int kWarps = kNWarps>
  static __device__ __forceinline__ void load(const char* x, int* t, int kb, int i_max, int stride) {
    load_tiles_iq5_ks<mmq_y, need_check, kWarps>(x, t, kb, i_max, stride);
  }
  template <int mmq_x, int mmq_y>
  static __device__ __forceinline__ MmqProductName<MmqProduct::kScale32>
  dot(const int* x, const int* y, float* sum, int k00) {
    return vec_dot_q8_0_q8_1_mma<mmq_x, mmq_y>(x, y, sum, k00);
  }
};

template <>
struct MmqTraits<GGML_TYPE_IQ3_KS_ID> {
  static constexpr int kTileXK = kTileXK_Q8_0;
  static constexpr int kRowMeta = IQ3_KS_ROW_META;
  static constexpr int kBlockBytes = sizeof(block_iq3_ks);
  static constexpr int kAlignment = 2;
  template <int mmq_y, bool need_check, int kWarps = kNWarps>
  static __device__ __forceinline__ void load(const char* x, int* t, int kb, int i_max, int stride) {
    load_tiles_iq3_ks<mmq_y, need_check, kWarps>(x, t, kb, i_max, stride);
  }
  template <int mmq_x, int mmq_y>
  static __device__ __forceinline__ MmqProductName<MmqProduct::kScale32>
  dot(const int* x, const int* y, float* sum, int k00) {
    return vec_dot_q8_0_q8_1_mma<mmq_x, mmq_y>(x, y, sum, k00);
  }
};

template <>
struct MmqTraits<GGML_TYPE_IQ2_KL_ID> {
  static constexpr int kTileXK = kTileXK_Q8_0;
  static constexpr int kRowMeta = IQ2_KL_ROW_META;
  static constexpr int kBlockBytes = sizeof(block_iq2_kl);
  static constexpr int kAlignment = 2;
  template <int mmq_y, bool need_check, int kWarps = kNWarps>
  static __device__ __forceinline__ void load(const char* x, int* t, int kb, int i_max, int stride) {
    load_tiles_iq2_kl<mmq_y, need_check, kWarps>(x, t, kb, i_max, stride);
  }
  template <int mmq_x, int mmq_y>
  static __device__ __forceinline__ MmqProductName<MmqProduct::kScale32>
  dot(const int* x, const int* y, float* sum, int k00) {
    return vec_dot_q8_0_q8_1_mma<mmq_x, mmq_y>(x, y, sum, k00);
  }
};

template <>
struct MmqTraits<GGML_TYPE_IQ2_K_ID> {
  static constexpr int kTileXK = kTileXK_Q3_K;
  static constexpr int kRowMeta = IQ2_K_ROW_META;
  static constexpr int kBlockBytes = sizeof(block_iq2_k);
  static constexpr int kAlignment = IQ2_K_ALIGNMENT;
  template <int mmq_y, bool need_check, int kWarps = kNWarps>
  static __device__ __forceinline__ void load(const char* x, int* t, int kb, int i_max, int stride) {
    load_tiles_iq2_k<mmq_y, need_check, kWarps>(x, t, kb, i_max, stride);
  }
  template <int mmq_x, int mmq_y>
  static __device__ __forceinline__ MmqProductName<MmqProduct::kScale16>
  dot(const int* x, const int* y, float* sum, int k00) {
    return vec_dot_q8_0_16_q8_1_mma<mmq_x, mmq_y>(x, y, sum, k00);
  }
};

// The wider K family: the block-16 tile and products of IQ2_K.
#define SGLANG_MMQ_TRAITS_K16(type_id, block, alignment, loader)                                        \
  template <>                                                                                           \
  struct MmqTraits<type_id> {                                                                           \
    static constexpr int kTileXK = kTileXK_Q3_K;                                                        \
    static constexpr int kRowMeta = 0;                                                                  \
    static constexpr int kBlockBytes = sizeof(block);                                                   \
    static constexpr int kAlignment = alignment;                                                        \
    template <int mmq_y, bool need_check, int kWarps = kNWarps>                                         \
    static __device__ __forceinline__ void load(const char* x, int* t, int kb, int i_max, int stride) { \
      loader<mmq_y, need_check, kWarps>(x, t, kb, i_max, stride);                                       \
    }                                                                                                   \
    template <int mmq_x, int mmq_y>                                                                     \
    static __device__ __forceinline__ auto dot(const int* x, const int* y, float* sum, int k00)         \
        -> decltype(vec_dot_q8_0_16_q8_1_mma<mmq_x, mmq_y>(x, y, sum, k00)) {                           \
      return vec_dot_q8_0_16_q8_1_mma<mmq_x, mmq_y>(x, y, sum, k00);                                    \
    }                                                                                                   \
  }

SGLANG_MMQ_TRAITS_K16(GGML_TYPE_IQ3_K_ID, block_iq3_k, IQ3_K_ALIGNMENT, load_tiles_iq3_k);
SGLANG_MMQ_TRAITS_K16(GGML_TYPE_IQ4_K_ID, block_iq4_k, IQ4_K_ALIGNMENT, load_tiles_iq4_k);
SGLANG_MMQ_TRAITS_K16(GGML_TYPE_IQ5_K_ID, block_iq5_k, IQ5_K_ALIGNMENT, load_tiles_iq5_k);
SGLANG_MMQ_TRAITS_K16(GGML_TYPE_IQ6_K_ID, block_iq6_k, IQ6_K_ALIGNMENT, load_tiles_iq6_k);

#undef SGLANG_MMQ_TRAITS_K16

#define SGLANG_MMQ_TRAITS_KT(type_id, block, loader)                                                    \
  template <>                                                                                           \
  struct MmqTraits<type_id> {                                                                           \
    static constexpr int kTileXK = kTileXK_Q8_0;                                                        \
    static constexpr int kRowMeta = IQK_KT_ROW_META;                                                    \
    static constexpr int kBlockBytes = sizeof(block);                                                   \
    static constexpr int kAlignment = 4;                                                                \
    template <int mmq_y, bool need_check, int kWarps = kNWarps>                                         \
    static __device__ __forceinline__ void load(const char* x, int* t, int kb, int i_max, int stride) { \
      loader<mmq_y, need_check, kWarps>(x, t, kb, i_max, stride);                                       \
    }                                                                                                   \
    template <int mmq_x, int mmq_y>                                                                     \
    static __device__ __forceinline__ auto dot(const int* x, const int* y, float* sum, int k00)         \
        -> decltype(vec_dot_q8_0_q8_1_mma<mmq_x, mmq_y>(x, y, sum, k00)) {                              \
      return vec_dot_q8_0_q8_1_mma<mmq_x, mmq_y>(x, y, sum, k00);                                       \
    }                                                                                                   \
  }

SGLANG_MMQ_TRAITS_KT(GGML_TYPE_IQ1_KT_ID, block_iq1_kt, load_tiles_iq1_kt);
SGLANG_MMQ_TRAITS_KT(GGML_TYPE_IQ2_KT_ID, block_iq2_kt, load_tiles_iq2_kt);
SGLANG_MMQ_TRAITS_KT(GGML_TYPE_IQ3_KT_ID, block_iq3_kt, load_tiles_iq3_kt);
SGLANG_MMQ_TRAITS_KT(GGML_TYPE_IQ4_KT_ID, block_iq4_kt, load_tiles_iq4_kt);

#undef SGLANG_MMQ_TRAITS_KT

// The scalar types: the Q8_0 tile (8 fp32 scales a row) and its product.
#define SGLANG_MMQ_TRAITS_SCALAR(type_id, block, meta, alignment, loader)                               \
  template <>                                                                                           \
  struct MmqTraits<type_id> {                                                                           \
    static constexpr int kTileXK = kTileXK_Q8_0;                                                        \
    static constexpr int kRowMeta = meta;                                                               \
    static constexpr int kBlockBytes = sizeof(block);                                                   \
    static constexpr int kAlignment = alignment;                                                        \
    template <int mmq_y, bool need_check, int kWarps = kNWarps>                                         \
    static __device__ __forceinline__ void load(const char* x, int* t, int kb, int i_max, int stride) { \
      loader<mmq_y, need_check, kWarps>(x, t, kb, i_max, stride);                                       \
    }                                                                                                   \
    template <int mmq_x, int mmq_y>                                                                     \
    static __device__ __forceinline__ auto dot(const int* x, const int* y, float* sum, int k00)         \
        -> decltype(vec_dot_q8_0_q8_1_mma<mmq_x, mmq_y>(x, y, sum, k00)) {                              \
      return vec_dot_q8_0_q8_1_mma<mmq_x, mmq_y>(x, y, sum, k00);                                       \
    }                                                                                                   \
  }

SGLANG_MMQ_TRAITS_SCALAR(GGML_TYPE_Q6_0_ID, block_q6_0_x8, Q6_0_ROW_META, Q6_0_ALIGNMENT, load_tiles_q6_0);
SGLANG_MMQ_TRAITS_SCALAR(GGML_TYPE_Q8_KV_ID, block_q8_kv, Q8_KV_ROW_META, Q8_KV_ALIGNMENT, load_tiles_q8_kv);

#undef SGLANG_MMQ_TRAITS_SCALAR

// The types read as rows of another layout (the row-group formats as the loader regroups them,
// the ternary types):
// the tile and its product are named.
#define SGLANG_MMQ_TRAITS_ROWS(type_id, block, meta, alignment, tile, loader, product)                  \
  template <>                                                                                           \
  struct MmqTraits<type_id> {                                                                           \
    static constexpr int kTileXK = tile;                                                                \
    static constexpr int kRowMeta = meta;                                                               \
    static constexpr int kBlockBytes = sizeof(block);                                                   \
    static constexpr int kAlignment = alignment;                                                        \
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

SGLANG_MMQ_TRAITS_ROWS(
    GGML_TYPE_IQ1_S_R4_ID,
    block_iq1_s_r4_x8,
    IQ1_S_R4_ROW_META,
    IQ1_S_R4_ALIGNMENT,
    kTileXK_Q8_0,
    load_tiles_iq1_s_r4,
    vec_dot_q8_0_q8_1_mma);
SGLANG_MMQ_TRAITS_ROWS(
    GGML_TYPE_IQ1_M_R4_ID,
    block_iq1_m_r4_x8,
    IQ1_M_R4_ROW_META,
    IQ1_M_R4_ALIGNMENT,
    kTileXK_Q3_K,
    load_tiles_iq1_m_r4,
    vec_dot_q8_0_16_q8_1_mma);
SGLANG_MMQ_TRAITS_ROWS(
    GGML_TYPE_Q8_K_R8_ID,
    block_q8_k_r8_row,
    Q8_K_R8_ROW_META,
    Q8_K_R8_ALIGNMENT,
    kTileXK_Q8_0,
    load_tiles_q8_k_r8,
    vec_dot_q8_0_q8_1_mma);
SGLANG_MMQ_TRAITS_ROWS(
    GGML_TYPE_IQ2_BN_ID,
    block_iq2_bn_x4,
    IQ2_BN_ROW_META,
    IQ2_BN_ALIGNMENT,
    kTileXK_Q8_0,
    load_tiles_iq2_bn,
    vec_dot_q8_0_q8_1_mma);
SGLANG_MMQ_TRAITS_ROWS(
    GGML_TYPE_IQ1_BN_ID,
    block_iq1_bn_x4,
    IQ1_BN_ROW_META,
    IQ1_BN_ALIGNMENT,
    kTileXK_Q8_0,
    load_tiles_iq1_bn,
    vec_dot_q8_0_q8_1_mma);

#undef SGLANG_MMQ_TRAITS_ROWS

// A type whose packed rows are not a row header and whole blocks (ik_llama.cpp's nibble trellis
// types, mmq_nt.cuh) gives the bytes of a row of k values with row_bytes(k), and starts a tile's
// sums from what its rows carry outside their blocks with begin(...). The kernels on MmqTraits
// and their host entries ask here; for every other type a row is kRowMeta + k / 256 * kBlockBytes
// bytes (ggml_row_size) and a tile's sums start from zero.
template <typename Traits, typename = void>
inline constexpr bool kMmqRowLayout = false;
template <typename Traits>
inline constexpr bool kMmqRowLayout<Traits, std::void_t<decltype(Traits::row_bytes(int64_t{0}))>> = true;

template <typename Traits>
constexpr __host__ __device__ int64_t mmq_row_bytes(const int64_t k) {
  if constexpr (kMmqRowLayout<Traits>) {
    return Traits::row_bytes(k);
  } else {
    return Traits::kRowMeta + k / QK_K * Traits::kBlockBytes;
  }
}

template <int kType, int mmq_x>
constexpr __host__ __device__ int mmq_shared_words() {
  // ids_dst + ids_src, the y tile padded to the thread count, the x tile
  return 2 * mmq_x + pad_to(mmq_x * kTileYK, kNWarps * kWarpSize) + kMmqY * MmqTraits<kType>::kTileXK;
}

template <typename scalar_t, int mmq_x, int mmq_y, bool need_check>
static __device__ __forceinline__ void mmq_write_back_mma_id(
    const float* __restrict__ sum,
    const int* __restrict__ ids_dst,
    scalar_t* __restrict__ dst,
    const int stride,
    const int i_max) {
  typedef tile<16, 8, int> tile_C;
  constexpr int granularity = mmq_granularity(mmq_x);
  constexpr int rows_per_warp = 2 * granularity;
  constexpr int ntx = rows_per_warp / tile_C::I;
  static_assert(kNWarps * tile_C::I == mmq_y, "nwarps*tile_C::I != mmq_y");

  const int i0 = (threadIdx.y / ntx) * (ntx * tile_C::I);

#pragma unroll
  for (int j0 = 0; j0 < mmq_x; j0 += ntx * tile_C::J) {
#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
      for (int l = 0; l < tile_C::ne; ++l) {
        const int j = j0 + (threadIdx.y % ntx) * tile_C::J + tile_C::get_j(l);
        const int route = ids_dst[j];
        if (route < 0) {
          continue;
        }
        const int i = i0 + n * tile_C::I + tile_C::get_i(l);
        if (need_check && i > i_max) {
          continue;
        }
        dst[(int64_t)route * stride + i] = static_cast<scalar_t>(sum[(j0 / tile_C::J + n) * tile_C::ne + l]);
      }
    }
  }
}

// grid (num_blocks of mmq_x sorted rows, ceil(N / 128)), block (32, 8).
// x: weights [E, N, row_bytes]; y: [K / 128][nrows_y] block_q8_1_mmq; dst: [numel, N].
// A sorted id s < numel is route s: its activation row is s / top_k (top_k = 1 for the down
// projection, whose input is already per route); s >= numel is padding.
// x holds the experts [expert_lo, expert_hi) of expert_ids (one cold group of a layer of several
// types; 0 and E otherwise): a block of another expert is skipped, x's expert is expert - expert_lo.
template <typename scalar_t, int kType, int mmq_x, bool need_check>
__global__ void __launch_bounds__(kWarpSize* kNWarps, 1) gguf_moe_mmq_kernel(
    const char* __restrict__ x,
    const int* __restrict__ y,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    scalar_t* __restrict__ dst,
    const int ncols_x,
    const int nrows_x,
    const int stride_row_x,
    const int64_t stride_expert_x,
    const int nrows_y,
    const int top_k,
    const int numel,
    const int expert_lo,
    const int expert_hi) {
  using Traits = MmqTraits<kType>;
  static_assert(mmq_x % mmq_granularity(mmq_x) == 0, "mmq_x must be a multiple of the granularity");

  extern __shared__ int data_mul_mat_q[];
  int* ids_dst = data_mul_mat_q;
  int* ids_src = ids_dst + mmq_x;
  int* tile_y = ids_src + mmq_x;
  int* tile_x = tile_y + pad_to(mmq_x * kTileYK, kNWarps * kWarpSize);

  const int jt = blockIdx.x;
  const int it = blockIdx.y;
  const int col0 = jt * mmq_x;
  if (col0 >= num_tokens_post_padded[0]) {
    return;
  }
  const int expert = expert_ids[jt];
  if (expert < expert_lo || expert >= expert_hi) {
    return;
  }

  const int tid = threadIdx.y * kWarpSize + threadIdx.x;
  for (int j = tid; j < mmq_x; j += kNWarps * kWarpSize) {
    const int sid = sorted_ids[col0 + j];
    const bool valid = sid >= 0 && sid < numel;
    ids_dst[j] = valid ? sid : -1;
    ids_src[j] = valid ? sid / top_k : 0;
  }
  __syncthreads();

  const char* xt = x + (int64_t)(expert - expert_lo) * stride_expert_x + (int64_t)it * kMmqY * stride_row_x;
  const int tile_x_max_i = nrows_x - it * kMmqY - 1;
  const int blocks_per_row = ncols_x / QK_K;

  float sum[mmq_x * kMmqY / (kNWarps * kWarpSize)] = {0.0f};
  if constexpr (kMmqRowLayout<Traits>) {
    Traits::template begin<mmq_x, kMmqY, need_check>(
        xt, stride_row_x, tile_x_max_i, y, nrows_y, ids_src, 0, tile_x, sum);
  }

  for (int kb0 = 0; kb0 < blocks_per_row; ++kb0) {
    Traits::template load<kMmqY, need_check>(xt, tile_x, kb0, tile_x_max_i, stride_row_x);

#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int64_t b128 = (int64_t)(2 * kb0 + k) * nrows_y;
#pragma unroll
      for (int l0 = 0; l0 < mmq_x * kTileYK; l0 += kNWarps * kWarpSize) {
        const int l = l0 + tid;
        if (l < mmq_x * kTileYK) {
          const int col = l / kTileYK;
          const int w = l - col * kTileYK;
          tile_y[l] = y[(b128 + ids_src[col]) * kTileYK + w];
        }
      }

      __syncthreads();

      Traits::template dot<mmq_x, kMmqY>(tile_x, tile_y, sum, k * kTileNeK);

      __syncthreads();
    }
  }

  mmq_write_back_mma_id<scalar_t, mmq_x, kMmqY, need_check>(sum, ids_dst, dst + it * kMmqY, nrows_x, tile_x_max_i);
}

}  // namespace gguf_mma
}  // namespace sglang
