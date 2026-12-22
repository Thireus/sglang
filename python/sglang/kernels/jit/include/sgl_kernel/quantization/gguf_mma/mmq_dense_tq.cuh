// SPDX-License-Identifier: MIT
//
// The dense tensor-core kernels (mmq_dense.cuh) of ik_llama.cpp's six Gyro trellis types: the same
// tiles (mmq_dense_process_tile) with the codebook in shared memory, filled once a CTA, which takes 12
// to 18 % off their time from 4 to 2048 rows of input (17408 x 5120, RTX PRO 6000 Blackwell). The bits
// are those of the two generic kernels. A tile of 32 rows of input keeps the table: two of its CTAs fill
// the shared memory of a multiprocessor, and would not fit it with a codebook each.
#pragma once

#include "mmq_dense.cuh"
#include "mmq_tq.cuh"

namespace sglang {
namespace gguf_mma {

// The traits of a tile of mmq_x rows of input, and the codebook they read, ready for the CTA.
template <int kType, int mmq_x>
struct MmqDenseTq {
  static constexpr bool kShared = mmq_x != 32;
  static constexpr int kTile = kShared ? kTqSharedCodebook + kType : kType;
  // the host entry raises a kernel's limit of dynamic shared memory above 48 KB only
  static constexpr int kDynamicBytes = mmq_dense_shared_words<kType, mmq_x>() * 4;
  static_assert(!kShared || kDynamicBytes > 48 * 1024 || kDynamicBytes + sizeof(gguf::tq_codebook_shared) <= 48 * 1024);

  static __device__ __forceinline__ void prepare() {
    if constexpr (kShared) {
      gguf::tq_fill_codebook_shared();
      __syncthreads();
    }
  }
};

// Grid, block and arguments of gguf_mmq_dense_kernel.
template <typename scalar_t, int kType, int mmq_x, bool need_check>
__global__ void __launch_bounds__(kWarpSize* kNWarps, 1) gguf_mmq_dense_tq_kernel(
    const char* __restrict__ x,
    const int* __restrict__ y,
    scalar_t* __restrict__ dst,
    const int ncols_x,
    const int nrows_x,
    const int stride_row_x,
    const int nrows_y) {
  using Tq = MmqDenseTq<kType, mmq_x>;
  Tq::prepare();
  mmq_dense_process_tile<scalar_t, Tq::kTile, mmq_x, need_check>(
      x, y, dst, nullptr, nrows_x, stride_row_x, nrows_y, blockIdx.y, blockIdx.x, 0, ncols_x / QK_K);
}

// Grid, block, arguments and ranges of gguf_mmq_dense_stream_k_kernel.
template <typename scalar_t, int kType, int mmq_x, bool need_check>
__global__ void __launch_bounds__(kWarpSize* kNWarps, 1) gguf_mmq_dense_stream_k_tq_kernel(
    const char* __restrict__ x,
    const int* __restrict__ y,
    scalar_t* __restrict__ dst,
    float* __restrict__ head,
    float* __restrict__ tail,
    const int ncols_x,
    const int nrows_x,
    const int stride_row_x,
    const int nrows_y) {
  using Tq = MmqDenseTq<kType, mmq_x>;
  Tq::prepare();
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
    mmq_dense_process_tile<scalar_t, Tq::kTile, mmq_x, need_check>(
        x, y, dst, part, nrows_x, stride_row_x, nrows_y, it, jt, kb0_start, kb0_stop);
    kbc += kb0_stop - kb0_start;
  }
}

}  // namespace gguf_mma
}  // namespace sglang
