// SPDX-License-Identifier: MIT
//
// The staged tensor-core MoE kernel (mmq_staged.cuh) of ik_llama.cpp's six Gyro trellis types: the
// template's CTA (mmq_stage_cta) with the codebook in shared memory, filled once in front of it. The
// unpack of a tile is 128 x 128 or more look-ups on a CTA that leaves the first-level cache little
// room: from shared memory the kernel takes 3 to 15 % less time (32 to 2048 tokens on 128 and 256
// experts, RTX PRO 6000 Blackwell). The 4 KB fit beside every type's tiles at 32 and at 64 routes a
// CTA with two staged tiles. The bits are the generic kernel's.
#pragma once

#include "mmq_staged.cuh"
#include "mmq_tq.cuh"

namespace sglang {
namespace gguf_mma {

// Grid, block and arguments of gguf_moe_mmq_staged_kernel.
template <typename scalar_t, int kType, int kWide, bool need_check>
__global__ void __launch_bounds__(kStThreads, 1) gguf_moe_mmq_staged_tq_kernel(
    const char* __restrict__ x,
    const int* __restrict__ y,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ sorted_rows,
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
  static_assert(kWide == 32 || kWide == 64, "kWide: 32 or 64");
  constexpr int kShared = kTqSharedCodebook + kType;
  static_assert(mmq_product<kShared>() == MmqProduct::kScale32, "these types fill the Q8_0 tile");
  static_assert(
      mmq_staged_types_shared_words<kShared, kWide>() * 4 + (int)sizeof(gguf::tq_codebook_shared) <= kStSharedMax,
      "the codebook must fit one CTA beside the staged tiles");

  extern __shared__ int data_mul_mat_q[];
  const int jt = blockIdx.x;
  const int it = blockIdx.y;
  const int col0 = jt * kWide;
  if (col0 >= num_tokens_post_padded[0]) {
    return;
  }
  const int expert = expert_ids[jt];
  if (expert < expert_lo || expert >= expert_hi) {
    return;
  }
  gguf::tq_fill_codebook_shared();  // mmq_stage_cta has a barrier between its set-up and the first unpack
  mmq_stage_cta<scalar_t, kShared, kWide, need_check>(
      x,
      expert - expert_lo,
      stride_expert_x,
      y,
      sorted_ids,
      sorted_rows,
      dst,
      data_mul_mat_q,
      ncols_x,
      nrows_x,
      stride_row_x,
      nrows_y,
      top_k,
      numel,
      col0,
      it);
}

}  // namespace gguf_mma
}  // namespace sglang
