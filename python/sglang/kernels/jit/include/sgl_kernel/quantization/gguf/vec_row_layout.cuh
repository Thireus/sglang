// SPDX-License-Identifier: MIT
//
// How the GGUF vector kernels reach a type whose packed rows are not a row header and whole
// blocks. Every type table entry F (MoeVecFormat, MoeVecMultiDot, VecRowsFormat) gives kRowMeta,
// kBlockSize and kBlockBytes, and a row of k values is kRowMeta + k / kBlockSize * kBlockBytes
// bytes (ggml_row_size). An entry whose rows are laid out otherwise (ik_llama.cpp's nibble
// trellis types: the block scales sit in the row header, moe_vec_nt.cuh) says so by giving
//   row_bytes(k)                       the bytes of a row of k values
//   add_k(row, k, y, i, iqs, tmp)      `add` with the row's value count
//   finish(row, k, y, tmp)             what the row adds to a route's sum outside its blocks, on
//                                      this thread, once the blocks are added (y: the route's
//                                      first Q8_1 block)
// and the kernels and their host entries call the functions below, which fall back to the
// header-and-blocks rule and to `add` for every other entry.
#pragma once

#include "ggml-common.h"
#include <cstdint>
#include <type_traits>
#include <utility>

namespace sglang {
namespace gguf {

template <typename F, typename = void>
inline constexpr bool kVecRowLayout = false;
template <typename F>
inline constexpr bool kVecRowLayout<F, std::void_t<decltype(F::row_bytes(int64_t{0}))>> = true;

// Bytes of a packed row of k values.
template <typename F>
__host__ __device__ constexpr int64_t vec_row_bytes(const int64_t k) {
  if constexpr (kVecRowLayout<F>) {
    return F::row_bytes(k);
  } else {
    return F::kRowMeta + k / F::kBlockSize * F::kBlockBytes;
  }
}

// One call of the type's dot product: the row at `row` of k values, its block i, the thread's
// first word iqs, the Q8_1 block y that block i starts at.
template <typename F>
static __device__ __forceinline__ void vec_row_add(
    const void* __restrict__ row,
    const int k,
    const block_q8_1* __restrict__ y,
    const int i,
    const int iqs,
    float* tmp) {
  if constexpr (kVecRowLayout<F>) {
    F::add_k(row, k, y, i, iqs, tmp);
  } else {
    F::add(row, y, i, iqs, tmp);
  }
}

// What the row adds to the sum outside its blocks; nothing for a row of header and blocks.
template <typename F>
static __device__ __forceinline__ void
vec_row_finish(const void* __restrict__ row, const int k, const block_q8_1* __restrict__ y, float* tmp) {
  if constexpr (kVecRowLayout<F>) {
    F::finish(row, k, y, tmp);
  }
}

}  // namespace gguf
}  // namespace sglang
