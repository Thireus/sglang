// SPDX-License-Identifier: MIT
//
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// GGUF vector MoE projection for ik_llama.cpp's nibble trellis types IQ4_NT (171) and IQ3_NT
// (172), after ik_llama.cpp 789e8921 ggml/src/ggml-cuda/nt-mmvq.cuh (nt_dot64,
// nt_mul_mat_vec_1). The decode of the codes is nt_codes.cuh, which describes a row.
//
// The kernel is moe_vec_iqk (moe_vec_iqk.cuh) with the rows of these types: a warp a row and
// route, a thread 32 of every 256 values a step. Where ik's thread takes 64 values of a block (8
// code words, or 4 words of IQ3_NT's low plane), a thread here takes 32: the code words
// 4 q .. 4 q + 3 of a block (IQ3_NT: 2 q and 2 q + 1), whose 16 values of even stream positions
// are 16 values of one Q8_1 block of the activations and whose 16 values of odd positions are
// the same 16 of the block 64 values further. That is the thread layout of the other ik types
// (32 four-value words a 256 values, 4 a thread), so the kernels built on it take these types as
// they are: the dense one (vec_rows_nt.cuh) and the one of several routes a CTA
// (moe_vec_multi_gen.cuh).
//
// A sum is the integer dot product of the int8 values of the weights with the Q8_1 activations,
// times the block scale and the activations' scale: the product of the dequantised weights
// (dequant/nt.cuh) with the rounded activations. ik_llama.cpp adds the exact columns of a tensor
// in a launch of its own from the fp32 activations (add-exact-cols.cu); here the row carries
// them and the first four threads of its warp add one each, the value times the rounded
// activation of its column, before the warp's sum: no launch more, and the weight of such a
// column is the dequantiser's (the decoded value plus the exact one).
// JIT-only: the AOT build does not include this file.
#pragma once

#include "moe_vec.cuh"
#include "nt_codes.cuh"
#include <cstdint>

// The 32 values of a thread in the 256 values kbx of the row at vrow (ncols values a row): the
// quarter (iqs / 4) % 4 of block 2 * kbx + iqs / 16. bq8_1: the Q8_1 block the 256 values start at.
template <int kCodeBytes>
static __device__ __forceinline__ void vec_dot_nt_q8_1(
    const void* __restrict__ vrow,
    const int ncols,
    const block_q8_1* __restrict__ bq8_1,
    const int& kbx,
    const int& iqs,
    float* result) {
  namespace nt = sglang::gguf::nt;
  const char* row = (const char*)vrow;

  // iqs is 0...28
  const int ib32 = iqs / 4;
  const int block = 2 * kbx + ib32 / 4;
  const int quarter = ib32 % 4;
  const uint32_t* codes = (const uint32_t*)(row + nt::header_bytes(ncols));
  uint32_t even[4], odd[4];
  nt::labels_quarter<kCodeBytes>(codes, ncols / nt::kBlock, block, quarter, even, odd);

  // columns 16 * quarter .. + 15 of the block, and the same 64 further
  const block_q8_1* ya = bq8_1 + 4 * (ib32 / 4) + quarter / 2;
  const block_q8_1* yb = ya + 2;
  const int32_t* qa = (const int*)ya->qs + 4 * (quarter % 2);
  const int32_t* qb = (const int*)yb->qs + 4 * (quarter % 2);
  int sa = 0, sb = 0;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    sa = __dp4a((int)even[m], qa[m], sa);
    sb = __dp4a((int)odd[m], qb[m], sb);
  }
  const float s = nt::block_scale(row, block);
  const float t = __fmaf_rn(__low2float(ya->ds), (float)sa, __fmul_rn(__low2float(yb->ds), (float)sb));
  *result = __fmaf_rn(s, t, *result);
}

// The exact columns of the row at vrow: thread `lane` of the row's first warp adds the value of
// exact column `lane` times the rounded activation of its column, the others nothing. y: the
// first Q8_1 block of the activations.
template <int kCodeBytes>
static __device__ __forceinline__ void vec_exact_nt_q8_1(
    const void* __restrict__ vrow, const int ncols, const block_q8_1* __restrict__ y, const int lane, float* result) {
  namespace nt = sglang::gguf::nt;
  if (lane >= nt::kExactColumns) {
    return;
  }
  const nt::Exact exact = nt::load_exact((const char*)vrow, nt::row_bytes<kCodeBytes>(ncols));
  if (!exact.has(lane)) {
    return;
  }
  const uint32_t column = exact.column(lane);
  const block_q8_1* b = y + (column >> 5);
  const float activation = __fmul_rn(__low2float(b->ds), (float)b->qs[column & 31]);
  *result = __fmaf_rn(exact.value(lane), activation, *result);
}

// moe_vec_iqk for these rows: grid (ceil(nrows / blockDim.y), 1, routes), a warp a row.
template <typename scalar_t, int kCodeBytes>
static __global__ void moe_vec_nt(
    const void* __restrict__ vx,
    const void* __restrict__ vy,
    scalar_t* __restrict__ dst,
    const int* topk_ids,
    const int topk,
    const int ncols,
    const int nrows,
    const int token_stride,
    const int expert_lo,
    const int expert_hi) {
  constexpr int qi = QK_K / 8;  // 32 four-value words per 256 values
  constexpr int vdr = 4;
  const auto row = blockIdx.x * blockDim.y + threadIdx.y;
  const auto token = blockIdx.z / topk;
  const auto expert = topk_ids[blockIdx.z];

  if (row >= nrows) {
    return;
  }
  if (expert < 0) {
    if (threadIdx.x == 0) {
      dst[blockIdx.z * nrows + row] = scalar_t(0.0f);
    }
    return;
  }
  // a route of another cold group (outside [expert_lo, expert_hi)) is left as it is
  if (expert < expert_lo || expert >= expert_hi) {
    return;
  }

  const int blocks_per_row = ncols / QK_K;
  const int blocks_per_warp = vdr * WARP_SIZE / qi;
  const int64_t row_size = sglang::gguf::nt::row_bytes<kCodeBytes>(ncols);
  const void* x = (const char*)vx + ((int64_t)(expert - expert_lo) * nrows + row) * row_size;
  const block_q8_1* y = (const block_q8_1*)(((const int*)vy) + token * token_stride);

  float tmp = 0.0f;
  for (int i = threadIdx.x / (qi / vdr); i < blocks_per_row; i += blocks_per_warp) {
    const int iqs = vdr * (threadIdx.x % (qi / vdr));
    vec_dot_nt_q8_1<kCodeBytes>(x, ncols, &y[i * (QK_K / QK8_1)], i, iqs, &tmp);
  }
  vec_exact_nt_q8_1<kCodeBytes>(x, ncols, y, threadIdx.x, &tmp);

#pragma unroll
  for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
    tmp += SGLANG_SHFL_XOR_SYNC(uint32_t(-1), tmp, mask);
  }

  if (threadIdx.x == 0) {
    dst[blockIdx.z * nrows + row] = tmp;
  }
}

namespace sglang {
namespace gguf {

// The row of the vector kernels' type tables for the type of kCodeBytes code bytes a block of
// 128 values (64: IQ4_NT, 48: IQ3_NT). The kernels step 256 values, two blocks; kRowMeta and
// kBlockBytes name the row's float and the codes of a step, the bytes of a row are row_bytes(k)
// (vec_row_layout.cuh).
template <int kCodeBytes>
struct MoeVecNtFormat {
  static constexpr int kBlockSize = QK_K;
  static constexpr int kWords = QK_K / 8;
  static constexpr int kVdr = 4;
  static constexpr int kRowMeta = 4;
  static constexpr int kBlockBytes = 2 * kCodeBytes;
  static constexpr int kAlignment = 4;

  __host__ __device__ static constexpr int64_t row_bytes(const int64_t k) {
    return nt::row_bytes<kCodeBytes>(k);
  }

  static __device__ __forceinline__ void add_k(
      const void* __restrict__ row,
      const int k,
      const block_q8_1* __restrict__ y,
      const int i,
      const int iqs,
      float* tmp) {
    vec_dot_nt_q8_1<kCodeBytes>(row, k, y, i, iqs, tmp);
  }

  static __device__ __forceinline__ void
  finish(const void* __restrict__ row, const int k, const block_q8_1* __restrict__ y, float* tmp) {
    vec_exact_nt_q8_1<kCodeBytes>(row, k, y, threadIdx.x, tmp);
  }

  template <typename scalar_t>
  static void
  run(const void* w,
      const void* q,
      scalar_t* y,
      const int* ids,
      int topk,
      int m,
      int k,
      int n,
      int stride,
      int expert_lo,
      int expert_hi,
      cudaStream_t stream) {
    const dim3 grid((n + GGML_CUDA_MMV_Y - 1) / GGML_CUDA_MMV_Y, 1, m * topk);
    const dim3 threads(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
    moe_vec_nt<scalar_t, kCodeBytes>
        <<<grid, threads, 0, stream>>>(w, q, y, ids, topk, k, n, stride, expert_lo, expert_hi);
  }
};

}  // namespace gguf
}  // namespace sglang
