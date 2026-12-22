// SPDX-License-Identifier: MIT
//
// The MMQ tile loaders of IQ5_K, IQ6_K and IQ5_KS (load_tiles_iq5_k, load_tiles_iq6_k and
// load_tiles_iq5_ks of mmq_id.cuh, ported from ik_llama.cpp) with the int8 values computed
// (iqk_value_cubic.cuh) where those read a table in global memory. The rows and values a thread
// takes and the tile they write are those of mmq_id.cuh, bit for bit.
//
// The build of a module of one of the three types lists this header next to the module's own source
// (kernels/ops/moe/gguf_value_cubic.py): MmqTraits<type>::load is specialised below for the tiles
// the kernels load, so every kernel that unpacks through the traits takes these loaders. No other
// module includes this file, so the cached builds of the other types stay valid.
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/quantization/gguf/iqk_value_cubic.cuh>
#include <sgl_kernel/quantization/gguf_mma/mmq_id.cuh>

#include <cstdint>

namespace sglang {
namespace gguf_mma {

// IQ5_KS: load_tiles_iq5_ks.
template <int mmq_y, bool need_check, int kWarps>
static __device__ __forceinline__ void load_tiles_iq5_ks_cubic(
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

    const float* dptr = (const float*)(x + (int64_t)i * stride);
    const float d = dptr[0];
    const block_iq5_ks* bxi = (const block_iq5_ks*)(dptr + 1) + kbx0;

    const uint32_t qh = mmq_get_int_b4(bxi->qh, kqsx);

#pragma unroll
    for (int l = 0; l < qstep / 2; ++l) {
      const int2 v = iqk_iq5_values(
          mmq_get_int_b4(bxi->qs, kqsx + qstep * l),
          qh >> 2 * l,
          bxi->scales[2 * l + 0] & 1,
          bxi->scales[2 * l + 1] & 1);
      x_qs[i * kTileXK_Q8_0 + kqsx + 16 * l + 0] = v.x;
      x_qs[i * kTileXK_Q8_0 + kqsx + 16 * l + 8] = v.y;
    }

    x_df[i * kTileXK_Q8_0 + kqsx] = d * ((bxi->scales[kqsx] & 254) - 127);
  }
}

// IQ5_K: load_tiles_iq5_k.
template <int mmq_y, bool need_check, int kWarps>
static __device__ __forceinline__ void load_tiles_iq5_k_cubic(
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

    const block_iq5_k* bxi = (const block_iq5_k*)(x + (int64_t)i * stride) + kbx0;

    const uint32_t qh = mmq_get_int_b4(bxi->qh, kqsx);
    const uint32_t extra = bxi->extra >> (kqsx / 4);

#pragma unroll
    for (int l = 0; l < qstep / 2; ++l) {
      const int2 v = iqk_iq5_values(
          mmq_get_int_b4(bxi->qs, kqsx + qstep * l), qh >> 2 * l, (extra >> 4 * l) & 1, (extra >> (4 * l + 2)) & 1);
      x_qs[i * kTileXK_Q3_K + kqsx + 16 * l + 0] = v.x;
      x_qs[i * kTileXK_Q3_K + kqsx + 16 * l + 8] = v.y;
    }

    const uint8_t sh = bxi->scales_h[kqsx / 2] >> 4 * (kqsx % 2);
    const int ls1 = ((bxi->scales_l[kqsx] & 0xf) | ((sh << 4) & 0x30)) - 32;
    const int ls2 = ((bxi->scales_l[kqsx] >> 4) | ((sh << 2) & 0x30)) - 32;

    const float d = __half2float(bxi->d);
    x_df[i * kTileXK_Q3_K + 2 * kqsx + 0] = d * ls1;
    x_df[i * kTileXK_Q3_K + 2 * kqsx + 1] = d * ls2;
  }
}

// IQ6_K: load_tiles_iq6_k.
template <int mmq_y, bool need_check, int kWarps>
static __device__ __forceinline__ void load_tiles_iq6_k_cubic(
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

    const block_iq6_k* bxi = (const block_iq6_k*)(x + (int64_t)i * stride) + kbx0;

    const float d = __half2float(bxi->d);
    const uint32_t extra = bxi->extra >> (kqsx / 4);
    const uint32_t qh[2] = {(uint32_t)mmq_get_int_b4(bxi->qh, kqsx + 0), (uint32_t)mmq_get_int_b4(bxi->qh, kqsx + 8)};

#pragma unroll
    for (int l = 0; l < qstep / 2; ++l) {
      const int2 v = iqk_iq6_values(
          mmq_get_int_b4(bxi->qs, kqsx + qstep * l),
          qh[l / 2] >> 4 * (l % 2),
          (extra >> 4 * l) & 1,
          (extra >> (4 * l + 2)) & 1);
      x_qs[i * kTileXK_Q3_K + kqsx + 16 * l + 0] = v.x;
      x_qs[i * kTileXK_Q3_K + kqsx + 16 * l + 8] = v.y;
    }

    x_df[i * kTileXK_Q3_K + 2 * kqsx + 0] = d * bxi->scales[2 * kqsx + 0];
    x_df[i * kTileXK_Q3_K + 2 * kqsx + 1] = d * bxi->scales[2 * kqsx + 1];
  }
}

// The tiles the kernels load: kMmqY rows with and without the test for the last row, by the 8 warps
// of a CTA or by the 16 of the staged kernels.
#define SGLANG_MMQ_LOAD_CUBIC(type, loader, need_check, warps)                     \
  template <>                                                                      \
  __device__ __forceinline__ void MmqTraits<type>::load<kMmqY, need_check, warps>( \
      const char* x, int* t, int kb, int i_max, int stride) {                      \
    loader<kMmqY, need_check, warps>(x, t, kb, i_max, stride);                     \
  }
#define SGLANG_MMQ_LOADS_CUBIC(type, loader)              \
  SGLANG_MMQ_LOAD_CUBIC(type, loader, false, kNWarps)     \
  SGLANG_MMQ_LOAD_CUBIC(type, loader, true, kNWarps)      \
  SGLANG_MMQ_LOAD_CUBIC(type, loader, false, 2 * kNWarps) \
  SGLANG_MMQ_LOAD_CUBIC(type, loader, true, 2 * kNWarps)

SGLANG_MMQ_LOADS_CUBIC(GGML_TYPE_IQ5_K_ID, load_tiles_iq5_k_cubic)
SGLANG_MMQ_LOADS_CUBIC(GGML_TYPE_IQ6_K_ID, load_tiles_iq6_k_cubic)
SGLANG_MMQ_LOADS_CUBIC(GGML_TYPE_IQ5_KS_ID, load_tiles_iq5_ks_cubic)

#undef SGLANG_MMQ_LOADS_CUBIC
#undef SGLANG_MMQ_LOAD_CUBIC

}  // namespace gguf_mma
}  // namespace sglang
