// SPDX-License-Identifier: MIT
//
// The run form of the staged tensor-core MoE kernel (mmq_staged_run.cuh) of ik_llama.cpp's six Gyro
// trellis types: the template's CTA (mmq_stage_run_cta) with the codebook in shared memory, as
// mmq_staged_tq.cuh does for the one-block form.
#pragma once

#include "mmq_staged_run.cuh"
#include "mmq_tq.cuh"

namespace sglang {
namespace gguf_mma {

// Grid, block and arguments of gguf_moe_mmq_staged_run_kernel.
template <typename scalar_t, int kType, int kWide, int kRun, bool need_check>
__global__ void __launch_bounds__(kStThreads, 1) gguf_moe_mmq_staged_run_tq_kernel(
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
  constexpr int kShared = kTqSharedCodebook + kType;
  static_assert(kWide == 64, "the run form takes blocks of 64 routes");
  static_assert(kRun >= 2 && kRun <= kStRunMax, "kRun: 2 to kStRunMax blocks a CTA");
  static_assert(mmq_product<kShared>() != MmqProduct::kOther, "no staged product for this type");
  static_assert(
      mmq_staged_run_shared_words<kShared, kWide, kRun>() * 4 + (int)sizeof(gguf::tq_codebook_shared) <= kStSharedMax,
      "the codebook must fit one CTA beside the staged tiles");
  static_assert(
      mmq_stage_run_count<kShared, kWide, kRun>() == mmq_stage_count<kShared, kWide>(),
      "the run form must keep the staging buffers of the one-block kernel");

  extern __shared__ int data_mul_mat_q[];
  const int jt = blockIdx.x;
  const int it = blockIdx.y;
  const int padded = num_tokens_post_padded[0];
  if (jt * kWide >= padded) {
    return;
  }
  const int expert = expert_ids[jt];
  if (expert < expert_lo || expert >= expert_hi) {
    return;
  }
  // the place of this block in its expert's run (the align kernel keeps an expert's blocks together)
  int first = jt;
  while (first > 0 && expert_ids[first - 1] == expert) {
    --first;
  }
  if ((jt - first) % kRun != 0) {
    return;  // a block of the CTA that took the run's block before it
  }
  int run = 1;
  while (run < kRun && jt + run < (int)gridDim.x && (jt + run) * kWide < padded && expert_ids[jt + run] == expert) {
    ++run;
  }
  gguf::tq_fill_codebook_shared();  // mmq_stage_run_cta has a barrier between its set-up and the first unpack
  mmq_stage_run_cta<scalar_t, kShared, kWide, kRun, need_check>(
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
      jt * kWide,
      it,
      run);
}

}  // namespace gguf_mma
}  // namespace sglang
