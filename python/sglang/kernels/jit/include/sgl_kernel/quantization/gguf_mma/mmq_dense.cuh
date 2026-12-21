// SPDX-License-Identifier: MIT
//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// int8 tensor-core matmul (MMQ) of one packed GGUF matrix with a batch of activation rows: the
// dense form of the GGUF MoE MMQ kernel (mmq_id.cuh), after ik_llama.cpp 77183881
// ggml/src/ggml-cuda/mmq.cuh (mul_mat_q_process_tile, mmq_write_back_mma) with plain tiling.
//
// A CTA owns mmq_x consecutive activation rows and one 128-row tile of the matrix. It takes its
// tile loader and its products from the type's MmqTraits, so a type that the MoE kernel serves is
// served here with no code of its own, and the arithmetic of an output element is the MoE
// kernel's: the same int8 values and scales, the same float expression, accumulated in the same
// order (QK_K block, half, 32-value group). The output bits are those of gguf_moe_mmq_kernel with
// the matrix as the one expert of every row, at any mmq_x.
//
// What differs is how the activations reach the CTA. The MoE kernel gathers each word of its y
// tile through the sorted route ids (an index computation and a shared-memory read a word); a
// dense call's rows are consecutive, so the tile is one contiguous run of the quantised
// activations and is copied 16 bytes at a time. On a 17408 x 5120 IQ4_KS matrix and 2048 rows
// (RTX PRO 6000 Blackwell) the gather is half of the MoE kernel's time at mmq_x = 128.
#pragma once

#include <sgl_kernel/quantization/gguf_mma/mmq_id.cuh>

#include <cstdint>

namespace sglang {
namespace gguf_mma {

// 16 bytes of a y tile as one load or store.
struct alignas(16) MmqDenseVec16 {
  uint32_t w[4];
};

constexpr int kDenseYVecs = kTileYK / 4;  // 16-byte vectors of one block_q8_1_mmq
static_assert(kTileYK % 4 == 0, "a block_q8_1_mmq is whole 16-byte vectors");

template <int kType, int mmq_x>
constexpr __host__ __device__ int mmq_dense_shared_words() {
  // the y tile padded to the thread count, the x tile
  return pad_to(mmq_x * kTileYK, kNWarps * kWarpSize) + kMmqY * MmqTraits<kType>::kTileXK;
}

// mmq_write_back_mma: column j of the tile is activation row j, written where j <= j_max.
template <typename scalar_t, int mmq_x, int mmq_y, bool need_check>
static __device__ __forceinline__ void mmq_dense_write_back(
    const float* __restrict__ sum, scalar_t* __restrict__ dst, const int stride, const int i_max, const int j_max) {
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
        if (j > j_max) {
          continue;
        }
        const int i = i0 + n * tile_C::I + tile_C::get_i(l);
        if (need_check && i > i_max) {
          continue;
        }
        dst[(int64_t)j * stride + i] = static_cast<scalar_t>(sum[(j0 / tile_C::J + n) * tile_C::ne + l]);
      }
    }
  }
}

// grid (ceil(nrows_y / mmq_x), ceil(N / 128)), block (32, 8).
// x: weights [N, row_bytes]; y: [K / 128][nrows_y] block_q8_1_mmq; dst: [nrows_y, N].
template <typename scalar_t, int kType, int mmq_x, bool need_check>
__global__ void __launch_bounds__(kWarpSize* kNWarps, 1) gguf_mmq_dense_kernel(
    const char* __restrict__ x,
    const int* __restrict__ y,
    scalar_t* __restrict__ dst,
    const int ncols_x,
    const int nrows_x,
    const int stride_row_x,
    const int nrows_y) {
  using Traits = MmqTraits<kType>;
  static_assert(mmq_x % mmq_granularity(mmq_x) == 0, "mmq_x must be a multiple of the granularity");

  extern __shared__ int data_mul_mat_q[];
  int* tile_y = data_mul_mat_q;
  int* tile_x = tile_y + pad_to(mmq_x * kTileYK, kNWarps * kWarpSize);

  const int jt = blockIdx.x;
  const int it = blockIdx.y;
  const int col0 = jt * mmq_x;
  const int tid = threadIdx.y * kWarpSize + threadIdx.x;

  const char* xt = x + (int64_t)it * kMmqY * stride_row_x;
  const int tile_x_max_i = nrows_x - it * kMmqY - 1;
  const int tile_y_max_j = nrows_y - col0 - 1;
  // the last tile of a call may hold fewer rows than mmq_x: its other columns repeat the last
  // row (never written back), so no word past the activations is read
  const bool whole = tile_y_max_j >= mmq_x - 1;
  const int blocks_per_row = ncols_x / QK_K;

  float sum[mmq_x * kMmqY / (kNWarps * kWarpSize)] = {0.0f};

  for (int kb0 = 0; kb0 < blocks_per_row; ++kb0) {
    Traits::template load<kMmqY, need_check>(xt, tile_x, kb0, tile_x_max_i, stride_row_x);

#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const MmqDenseVec16* by0 = (const MmqDenseVec16*)(y + ((int64_t)(2 * kb0 + k) * nrows_y + col0) * kTileYK);
      if (whole) {
#pragma unroll
        for (int v0 = 0; v0 < mmq_x * kDenseYVecs; v0 += kNWarps * kWarpSize) {
          const int v = v0 + tid;
          if (v < mmq_x * kDenseYVecs) {
            ((MmqDenseVec16*)tile_y)[v] = by0[v];
          }
        }
      } else {
#pragma unroll
        for (int v0 = 0; v0 < mmq_x * kDenseYVecs; v0 += kNWarps * kWarpSize) {
          const int v = v0 + tid;
          if (v < mmq_x * kDenseYVecs) {
            const int col = v / kDenseYVecs;
            ((MmqDenseVec16*)tile_y)[v] = by0[v - (col - min(col, tile_y_max_j)) * kDenseYVecs];
          }
        }
      }

      __syncthreads();

      Traits::template dot<mmq_x, kMmqY>(tile_x, tile_y, sum, k * kTileNeK);

      __syncthreads();
    }
  }

  mmq_dense_write_back<scalar_t, mmq_x, kMmqY, need_check>(
      sum, dst + (int64_t)col0 * nrows_x + it * kMmqY, nrows_x, tile_x_max_i, tile_y_max_j);
}

}  // namespace gguf_mma
}  // namespace sglang
