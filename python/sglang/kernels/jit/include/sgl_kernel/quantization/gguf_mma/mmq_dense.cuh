// SPDX-License-Identifier: MIT
//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// int8 tensor-core matmul (MMQ) of one packed GGUF matrix with a batch of activation rows: the
// dense form of the GGUF MoE MMQ kernel (mmq_id.cuh), after ik_llama.cpp 77183881
// ggml/src/ggml-cuda/mmq.cuh (mul_mat_q, mul_mat_q_process_tile, mmq_write_back_mma), with plain
// tiling or with stream-k.
//
// A tile is mmq_x consecutive activation rows and 128 rows of the matrix. It takes its tile
// loader and its products from the type's MmqTraits, so a type that the MoE kernel serves is
// served here with no code of its own, and the arithmetic of an output element is the MoE
// kernel's: the same int8 values and scales, the same float expression, accumulated in the same
// order (QK_K block, half, 32-value group). With plain tiling (a CTA a tile) the output bits are
// those of gguf_moe_mmq_kernel with the matrix as the one expert of every row, at any mmq_x. With
// stream-k a tile that a range border cuts is the fp32 sum of its parts instead: the same terms,
// added in the same order within a part, so exact where the whole sum is exact and within the fp32
// rounding of a few additions otherwise; where the borders fall depends on the shape and on the
// number of ranges.
//
// What differs is how the activations reach the CTA. The MoE kernel gathers each word of its y
// tile through the sorted route ids (an index computation and a shared-memory read a word); a
// dense call's rows are consecutive, so the tile is one contiguous run of the quantised
// activations and is copied 16 bytes at a time. On a 17408 x 5120 IQ4_KS matrix and 2048 rows
// (RTX PRO 6000 Blackwell) the gather is half of the MoE kernel's time at mmq_x = 128.
//
// The copies are asynchronous (cp.async) into two y tiles: a plain load stalls its warp until the
// bytes arrive, so the next half's tile travels while the CTA unpacks the weights or multiplies
// the half before it. The values in shared memory are the same: so are the output bits.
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

template <int mmq_x>
constexpr __host__ __device__ int mmq_dense_y_words() {
  return pad_to(mmq_x * kTileYK, kNWarps * kWarpSize);  // a y tile padded to the thread count
}

template <int kType, int mmq_x>
constexpr __host__ __device__ int mmq_dense_shared_words() {
  // two y tiles (the half being multiplied and the next one on its way), the x tile
  return 2 * mmq_dense_y_words<mmq_x>() + kMmqY * MmqTraits<kType>::kTileXK;
}

// cp.async (sm_80+): 16 bytes from global to shared memory without stalling the warp. The copies a
// thread issues before a commit form a group; wait_group N returns when at most N of the thread's
// most recent groups are still in flight.
static __device__ __forceinline__ void
mmq_dense_cp_async_16(void* __restrict__ shared, const void* __restrict__ global) {
  const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(shared));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(dst), "l"(global) : "memory");
}

static __device__ __forceinline__ void mmq_dense_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" : : : "memory");
}

template <int kPending>
static __device__ __forceinline__ void mmq_dense_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(kPending) : "memory");
}

// Issue the copies of one y tile: the first `columns` activation rows from col0 on of half-block
// `half` (2 * QK_K block + half) into `tile`. The caller closes the group.
template <int mmq_x>
static __device__ __forceinline__ void mmq_dense_copy_y(
    const int* __restrict__ y,
    int* __restrict__ tile,
    const int64_t half,
    const int nrows_y,
    const int col0,
    const int columns) {
  const MmqDenseVec16* by0 = (const MmqDenseVec16*)(y + (half * nrows_y + col0) * kTileYK);
  const int tid = threadIdx.y * kWarpSize + threadIdx.x;
#pragma unroll
  for (int v0 = 0; v0 < mmq_x * kDenseYVecs; v0 += kNWarps * kWarpSize) {
    const int v = v0 + tid;
    if (v < columns * kDenseYVecs) {
      mmq_dense_cp_async_16(tile + 4 * v, by0 + v);
    }
  }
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

// A partial sum of a tile, kept in fp32 for the pass that adds the parts of a split tile: column j
// of the tile at part[j * 128 + i], every column and row of the tile.
template <int mmq_x, int mmq_y>
static __device__ __forceinline__ void mmq_dense_write_part(const float* __restrict__ sum, float* __restrict__ part) {
  typedef tile<16, 8, int> tile_C;
  constexpr int granularity = mmq_granularity(mmq_x);
  constexpr int rows_per_warp = 2 * granularity;
  constexpr int ntx = rows_per_warp / tile_C::I;

  const int i0 = (threadIdx.y / ntx) * (ntx * tile_C::I);

#pragma unroll
  for (int j0 = 0; j0 < mmq_x; j0 += ntx * tile_C::J) {
#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
      for (int l = 0; l < tile_C::ne; ++l) {
        const int j = j0 + (threadIdx.y % ntx) * tile_C::J + tile_C::get_j(l);
        const int i = i0 + n * tile_C::I + tile_C::get_i(l);
        part[j * mmq_y + i] = sum[(j0 / tile_C::J + n) * tile_C::ne + l];
      }
    }
  }
}

// One tile (128 rows of the matrix, mmq_x activation rows) over the QK_K blocks [kb0_start, kb0_stop):
// mul_mat_q_process_tile. part == nullptr: the tile's whole sum, written to dst in the output dtype;
// else a partial sum, written to part in fp32.
template <typename scalar_t, int kType, int mmq_x, bool need_check>
static __device__ __forceinline__ void mmq_dense_process_tile(
    const char* __restrict__ x,
    const int* __restrict__ y,
    scalar_t* __restrict__ dst,
    float* __restrict__ part,
    const int nrows_x,
    const int stride_row_x,
    const int nrows_y,
    const int it,
    const int jt,
    const int kb0_start,
    const int kb0_stop) {
  using Traits = MmqTraits<kType>;

  extern __shared__ int data_mul_mat_q[];
  int* tile_y0 = data_mul_mat_q;
  int* tile_y1 = tile_y0 + mmq_dense_y_words<mmq_x>();
  int* tile_x = tile_y1 + mmq_dense_y_words<mmq_x>();

  const int col0 = jt * mmq_x;
  const int tid = threadIdx.y * kWarpSize + threadIdx.x;

  const char* xt = x + (int64_t)it * kMmqY * stride_row_x;
  const int tile_x_max_i = nrows_x - it * kMmqY - 1;
  const int tile_y_max_j = nrows_y - col0 - 1;
  // the last tile of a call may hold fewer rows than mmq_x: its other columns are zero (never
  // written back), so no word past the activations is read
  const int columns = min(tile_y_max_j + 1, mmq_x);
  if (columns < mmq_x) {
#pragma unroll
    for (int l0 = 0; l0 < mmq_x * kTileYK; l0 += kNWarps * kWarpSize) {
      const int l = l0 + tid;
      if (l >= columns * kTileYK && l < mmq_x * kTileYK) {
        tile_y0[l] = 0;
        tile_y1[l] = 0;
      }
    }
  }

  float sum[mmq_x * kMmqY / (kNWarps * kWarpSize)] = {0.0f};

  // the first half of the first block
  mmq_dense_copy_y<mmq_x>(y, tile_y0, 2 * (int64_t)kb0_start, nrows_y, col0, columns);
  mmq_dense_cp_async_commit();

  // what the rows carry outside their blocks belongs to the part that starts the tile
  if constexpr (kMmqRowLayout<Traits>) {
    if (kb0_start == 0) {
      Traits::template begin<mmq_x, kMmqY, need_check>(
          xt, stride_row_x, tile_x_max_i, y, nrows_y, nullptr, col0, tile_x, sum);
    }
  }

  for (int kb0 = kb0_start; kb0 < kb0_stop; ++kb0) {
    // the second half travels while the block's weights are unpacked
    mmq_dense_copy_y<mmq_x>(y, tile_y1, 2 * (int64_t)kb0 + 1, nrows_y, col0, columns);
    mmq_dense_cp_async_commit();

    Traits::template load<kMmqY, need_check>(xt, tile_x, kb0, tile_x_max_i, stride_row_x);

    mmq_dense_cp_async_wait<1>();  // the first half is in
    __syncthreads();

    Traits::template dot<mmq_x, kMmqY>(tile_x, tile_y0, sum, 0);

    __syncthreads();

    // the first half of the next block travels while the second half is multiplied
    if (kb0 + 1 < kb0_stop) {
      mmq_dense_copy_y<mmq_x>(y, tile_y0, 2 * (int64_t)kb0 + 2, nrows_y, col0, columns);
    }
    mmq_dense_cp_async_commit();
    mmq_dense_cp_async_wait<1>();  // the second half is in
    __syncthreads();

    Traits::template dot<mmq_x, kMmqY>(tile_x, tile_y1, sum, kTileNeK);

    __syncthreads();
  }
  mmq_dense_cp_async_wait<0>();

  if (part == nullptr) {
    mmq_dense_write_back<scalar_t, mmq_x, kMmqY, need_check>(
        sum, dst + (int64_t)col0 * nrows_x + it * kMmqY, nrows_x, tile_x_max_i, tile_y_max_j);
  } else {
    mmq_dense_write_part<mmq_x, kMmqY>(sum, part);
  }
}

// Plain tiling: grid (ceil(nrows_y / mmq_x), ceil(N / 128)), block (32, 8), a CTA a tile.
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
  static_assert(mmq_x % mmq_granularity(mmq_x) == 0, "mmq_x must be a multiple of the granularity");
  mmq_dense_process_tile<scalar_t, kType, mmq_x, need_check>(
      x, y, dst, nullptr, nrows_x, stride_row_x, nrows_y, blockIdx.y, blockIdx.x, 0, ncols_x / QK_K);
}

// Stream-k (mul_mat_q, https://arxiv.org/abs/2301.03598): grid (parts, 1). The call is one run of
// (tile, QK_K block) units, tiles in the order it * ntx + jt, cut into `parts` equal ranges, one a
// CTA: every multiprocessor gets the same work whatever the tile count. A tile that falls whole
// into one range is written as in plain tiling. A tile cut by a range border is written in parts:
// the range that ends inside it leaves its partial sum in head[its index], the range that reaches
// the tile's end leaves its own in tail[its index], and gguf_mmq_dense_fixup_kernel adds them.
template <typename scalar_t, int kType, int mmq_x, bool need_check>
__global__ void __launch_bounds__(kWarpSize* kNWarps, 1) gguf_mmq_dense_stream_k_kernel(
    const char* __restrict__ x,
    const int* __restrict__ y,
    scalar_t* __restrict__ dst,
    float* __restrict__ head,
    float* __restrict__ tail,
    const int ncols_x,
    const int nrows_x,
    const int stride_row_x,
    const int nrows_y) {
  static_assert(mmq_x % mmq_granularity(mmq_x) == 0, "mmq_x must be a multiple of the granularity");
  const int bpn = ncols_x / QK_K;
  const int ntx = (nrows_y + mmq_x - 1) / mmq_x;
  const int nty = (nrows_x + kMmqY - 1) / kMmqY;
  const int64_t total = (int64_t)bpn * ntx * nty;

  int64_t kbc = (int64_t)blockIdx.x * total / gridDim.x;
  const int64_t kbc_stop = (int64_t)(blockIdx.x + 1) * total / gridDim.x;

  while (kbc < kbc_stop) {
    const int64_t tile_index = kbc / bpn;
    const int kb0_start = (int)(kbc - tile_index * bpn);
    const int kb0_stop = (int)min((int64_t)bpn, kb0_start + (kbc_stop - kbc));
    const int it = (int)(tile_index / ntx);
    const int jt = (int)(tile_index - (int64_t)it * ntx);
    float* part = nullptr;
    if (kb0_stop < bpn) {
      part = head + (int64_t)blockIdx.x * (mmq_x * kMmqY);
    } else if (kb0_start > 0) {
      part = tail + (int64_t)blockIdx.x * (mmq_x * kMmqY);
    }
    mmq_dense_process_tile<scalar_t, kType, mmq_x, need_check>(
        x, y, dst, part, nrows_x, stride_row_x, nrows_y, it, jt, kb0_start, kb0_stop);
    kbc += kb0_stop - kb0_start;
  }
}

// The tiles a range border cut: grid (ranges, mmq_x / 8), block (32, 8). The CTAs (b, .) write the
// tile whose end range b reached after starting inside it; a CTA takes 8 activation rows of the
// tile, a thread 4 of its 128 x 8 outputs, so the loads of a piece issue together. An output is
// the sum of the pieces in the order of the QK_K blocks: the heads of the ranges before b that
// end inside the tile, then b's tail; rounded once to the output dtype.
template <typename scalar_t, int mmq_x>
__global__ void gguf_mmq_dense_fixup_kernel(
    scalar_t* __restrict__ dst,
    const float* __restrict__ head,
    const float* __restrict__ tail,
    const int ncols_x,
    const int nrows_x,
    const int nrows_y) {
  constexpr int kPart = mmq_x * kMmqY;
  constexpr int kPerThread = kMmqY / kWarpSize;
  const int bpn = ncols_x / QK_K;
  const int ntx = (nrows_y + mmq_x - 1) / mmq_x;
  const int nty = (nrows_x + kMmqY - 1) / kMmqY;
  const int64_t total = (int64_t)bpn * ntx * nty;
  const int b = blockIdx.x;
  const int64_t start = (int64_t)b * total / gridDim.x;
  const int64_t stop = (int64_t)(b + 1) * total / gridDim.x;
  const int64_t tile_index = start / bpn;
  if (start == tile_index * bpn || stop < (tile_index + 1) * bpn) {
    return;  // range b left no tail
  }
  const int it = (int)(tile_index / ntx);
  const int jt = (int)(tile_index - (int64_t)it * ntx);
  const int j = blockIdx.y * kNWarps + threadIdx.y;
  if (j > nrows_y - jt * mmq_x - 1) {
    return;
  }
  int first = b - 1;
  while (first > 0 && (int64_t)first * total / gridDim.x > tile_index * bpn) {
    --first;
  }
  const int i_max = nrows_x - it * kMmqY - 1;
  const int e0 = j * kMmqY + threadIdx.x;

  float sum[kPerThread];
  const float* part = head + (int64_t)first * kPart + e0;
#pragma unroll
  for (int m = 0; m < kPerThread; ++m) {
    sum[m] = part[m * kWarpSize];
  }
  for (int r = first + 1; r < b; ++r) {
    part = head + (int64_t)r * kPart + e0;
#pragma unroll
    for (int m = 0; m < kPerThread; ++m) {
      sum[m] += part[m * kWarpSize];
    }
  }
  part = tail + (int64_t)b * kPart + e0;
#pragma unroll
  for (int m = 0; m < kPerThread; ++m) {
    sum[m] += part[m * kWarpSize];
  }
  scalar_t* out = dst + ((int64_t)jt * mmq_x + j) * nrows_x + it * kMmqY;
#pragma unroll
  for (int m = 0; m < kPerThread; ++m) {
    const int i = threadIdx.x + m * kWarpSize;
    if (i <= i_max) {
      out[i] = static_cast<scalar_t>(sum[m]);
    }
  }
}

}  // namespace gguf_mma
}  // namespace sglang
