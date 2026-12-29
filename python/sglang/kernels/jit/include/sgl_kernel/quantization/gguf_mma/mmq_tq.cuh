// SPDX-License-Identifier: MIT
//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// The int8 tensor-core traits (MmqTraits) of ik_llama.cpp's six Gyro trellis types, on the steps of
// tq_types.cuh: the Q8_0 tile (int8 values of the codebook, a fp32 scale a 32 values) that ik's
// load_tiles_tq fills (ggml-cuda/mmq_id_common.cuh, 789e8921), here with a thread a 32 values.
// Compiled behind the kernel's source (kernels/ops/moe/gguf_type_headers.py).
#pragma once

#include <sgl_kernel/quantization/gguf/tq_types.cuh>

#include "mmq_format.cuh"

namespace sglang {
namespace gguf_mma {

// A type's id plus this: its traits with the loader reading the codebook from its copy in the CTA's
// shared memory, for the kernels that make one (mmq_staged_tq.cuh, mmq_dense_tq.cuh). The traits of the id
// itself read the table: the 16-route and the wide-block kernels. The tiles are the same.
inline constexpr int kTqSharedCodebook = 1 << 16;

template <int kQuantType, bool kShared, int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void
load_tiles_tq(const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  constexpr int qstep = 8;  // runs of 32 values a row
  const int kqsx = threadIdx.x % qstep;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += kWarps * kWarpSize / qstep) {
    int i = i0 + threadIdx.y * (kWarpSize / qstep) + threadIdx.x / qstep;

    if (need_check) {
      i = min(i, i_max);
    }

    const gguf::TqStepOf<kQuantType>* step = (const gguf::TqStepOf<kQuantType>*)(x + (int64_t)i * stride) + kbx0;

    int v[8];
    step->values(kqsx, kShared ? gguf::tq_codebook_shared : gguf::tq_codebook_i8, v);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      x_qs[i * kTileXK_Q8_0 + 8 * kqsx + j] = v[j];
    }
    x_df[i * kTileXK_Q8_0 + kqsx] = step->scale(kqsx / 4) * gguf::kTqI8Scale;
  }
}

template <int kQuantType, bool kShared>
struct MmqTraitsTq : MmqScale32<gguf::TqStepOf<kQuantType>, 0, 4> {
  template <int mmq_y, bool need_check, int kWarps = kNWarps>
  static __device__ __forceinline__ void load(const char* x, int* t, int kb, int i_max, int stride) {
    load_tiles_tq<kQuantType, kShared, mmq_y, need_check, kWarps>(x, t, kb, i_max, stride);
  }
};

#define SGLANG_MMQ_TRAITS_TQ(type_id)                         \
  template <>                                                 \
  struct MmqTraits<type_id> : MmqTraitsTq<type_id, false> {}; \
  template <>                                                 \
  struct MmqTraits<kTqSharedCodebook + type_id> : MmqTraitsTq<type_id, true> {}

SGLANG_MMQ_TRAITS_TQ(GGML_TYPE_TQK6_ID);
SGLANG_MMQ_TRAITS_TQ(GGML_TYPE_TQK7_ID);
SGLANG_MMQ_TRAITS_TQ(GGML_TYPE_TQ2_T_ID);
SGLANG_MMQ_TRAITS_TQ(GGML_TYPE_TQP5_ID);
SGLANG_MMQ_TRAITS_TQ(GGML_TYPE_TQP6_ID);
SGLANG_MMQ_TRAITS_TQ(GGML_TYPE_TQP7_ID);

#undef SGLANG_MMQ_TRAITS_TQ

}  // namespace gguf_mma
}  // namespace sglang
