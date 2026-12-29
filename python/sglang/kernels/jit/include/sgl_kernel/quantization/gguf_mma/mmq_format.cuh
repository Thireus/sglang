// SPDX-License-Identifier: MIT
//
// The parts of MmqTraits (mmq_id.cuh) that do not depend on a type's bytes, as base classes, for
// the types whose traits sit in a header of their own (mmq_<family>.cuh, compiled behind the
// kernel's source in the modules of those types only). Such a type adds its tile loader:
//   template <> struct MmqTraits<id> : MmqScale32<block, row_meta, alignment> {
//     template <int mmq_y, bool need_check, int kWarps = kNWarps>
//     static __device__ __forceinline__ void load(const char* x, int* t, int kb, int i_max, int stride);
//   };
// dot returns what its product returns (nothing, or the name of the product). The type is spelled
// out: nvcc's host pass drops the body of a device function and would take a plain auto for void.
#pragma once

#include "mmq_id.cuh"

namespace sglang {
namespace gguf_mma {

// The Q8_0 tile, a fp32 scale a 32 values of a row, one m16n8k32 product a scale.
template <typename block_q_t, int row_meta, int alignment>
struct MmqScale32 {
  static constexpr int kTileXK = kTileXK_Q8_0;
  static constexpr int kRowMeta = row_meta;
  static constexpr int kBlockBytes = sizeof(block_q_t);
  static constexpr int kAlignment = alignment;

  template <int mmq_x, int mmq_y>
  static __device__ __forceinline__ auto dot(const int* x, const int* y, float* sum, int k00)
      -> decltype(vec_dot_q8_0_q8_1_mma<mmq_x, mmq_y>(x, y, sum, k00)) {
    return vec_dot_q8_0_q8_1_mma<mmq_x, mmq_y>(x, y, sum, k00);
  }
};

// The Q3_K tile, a fp32 scale a 16 values of a row, m16n8k16 products.
template <typename block_q_t, int row_meta, int alignment>
struct MmqScale16 {
  static constexpr int kTileXK = kTileXK_Q3_K;
  static constexpr int kRowMeta = row_meta;
  static constexpr int kBlockBytes = sizeof(block_q_t);
  static constexpr int kAlignment = alignment;

  template <int mmq_x, int mmq_y>
  static __device__ __forceinline__ auto dot(const int* x, const int* y, float* sum, int k00)
      -> decltype(vec_dot_q8_0_16_q8_1_mma<mmq_x, mmq_y>(x, y, sum, k00)) {
    return vec_dot_q8_0_16_q8_1_mma<mmq_x, mmq_y>(x, y, sum, k00);
  }
};

}  // namespace gguf_mma
}  // namespace sglang
