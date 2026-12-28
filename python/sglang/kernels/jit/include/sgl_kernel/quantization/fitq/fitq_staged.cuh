// SPDX-License-Identifier: Apache-2.0
//
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 /
// CC-BY-4.0, Copyright 2026 Morrowmake.
//
// The tensor-core projection of a layer whose cold experts are partly in FITQ's 2-bit code, in ONE
// launch: a block of routes of an expert of a ggml type is the staged kernel's (gguf_mma/
// mmq_nt_staged.cuh, unchanged: 16 warps, 128 rows), one of this code's experts is fitq_mmq.cuh's with
// two halves (16 warps, 256 rows: half of its grid line is empty). The experts of this code need not be
// at an end of the tensors' range. Two launches would each leave the GPU half idle at their end: with a
// tenth or a fifth of the routes in this code that end is most of its launch.
#pragma once

#include <sgl_kernel/quantization/fitq/fitq_mmq.cuh>
#include <sgl_kernel/quantization/gguf_mma/mmq_nt_staged.cuh>

#include <cstdint>

namespace sglang {
namespace fitq {

// The ggml types' tensors of a launch and their activations (block_q8_1_mmq [k / 128][tokens]).
template <int kCount>
struct StagedOthers {
  gguf_mma::MmqStagedFusedTensors<kCount> tensors;
  const int* values;
  int tokens;
};

template <int kWide, int... kTypes>
constexpr __host__ __device__ int staged_shared_bytes() {
  constexpr int kOthers = gguf_mma::mmq_nt_staged_shared_words<kWide, kTypes...>() * 4;
  constexpr int kMine = mmq_shared_bytes<kWide, 2>();
  return kOthers > kMine ? kOthers : kMine;
}

// grid (blocks of routes, matrices * n / 128), block (32, 16).
template <int kWide, int... kTypes>
__global__ void __launch_bounds__(gguf_mma::kStThreads, 1)
    fitq_staged_kernel(const MmqArgs p, const StagedOthers<sizeof...(kTypes)> others) {
  static_assert(kWide == 32 || kWide == 64, "the staged kernels' routes a block");
  static_assert(gguf_mma::kStWarps == 2 * kMmqWarps && gguf_mma::kMmqY == kRowBlock);
  extern __shared__ __align__(16) char shared[];
  const int col0 = blockIdx.x * kWide;
  if (col0 >= p.num_post_padded[0]) {
    return;
  }
  const int expert = p.expert_ids[blockIdx.x];
  if (expert >= p.lo && expert < p.end) {
    if (2 * blockIdx.y < gridDim.y) {
      mmq_block<kWide, 2>(p, shared, expert, col0, blockIdx.y);
    }
    return;
  }
  if (expert < others.tensors.lo[0] || expert >= others.tensors.end) {
    return;
  }
  gguf_mma::mmq_nt_staged_cta<bf16_t, kWide, false, sizeof...(kTypes), 0, kTypes...>(
      others.tensors,
      expert,
      others.values,
      p.sorted_ids,
      p.sorted_rows,
      (bf16_t*)p.out,
      (int*)shared,
      p.k,
      p.matrices * p.n,
      others.tokens,
      p.top_k,
      p.numel,
      col0,
      blockIdx.y);
}

}  // namespace fitq
}  // namespace sglang
