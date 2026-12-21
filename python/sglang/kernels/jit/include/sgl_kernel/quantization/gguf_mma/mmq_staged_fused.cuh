// SPDX-License-Identifier: MIT
//
// The staged GGUF MoE MMQ kernel for experts that sit in several weight tensors, each of a type
// of its own: one launch for all of them. The grid and the CTA's work are those of the kernels
// that serve one tensor (mmq_staged.cuh: gguf_moe_mmq_staged_iq2_s_kernel for IQ2_S,
// gguf_moe_mmq_staged_kernel for the other types). The tensors hold consecutive ranges of
// experts; a CTA finds the tensor of its block of routes by comparing the block's expert with the
// ranges' ends and runs the code of that tensor's type: the types are the kernel's template
// arguments, one a tensor, in the tensors' order. The CTA's dynamic shared memory is the largest
// any of the types needs. Same output bits as one launch per tensor.
#pragma once

#include <sgl_kernel/quantization/gguf_mma/mmq_staged.cuh>

#include <algorithm>
#include <cstdint>

namespace sglang {
namespace gguf_mma {

// The weight tensors of a launch, passed by value: tensor g holds the experts
// [lo[g], lo[g + 1]), the last one [lo[kCount - 1], end).
template <int kCount>
struct MmqStagedFusedTensors {
  const char* x[kCount];
  int lo[kCount];
  int end;
};

// The shared memory of one type's CTA, in words: IQ2_S's own kernel, the template for the others.
template <int kType, int kWide>
constexpr __host__ __device__ int mmq_staged_fused_type_words() {
  if constexpr (kType == GGML_TYPE_IQ2_S_ID) {
    return mmq_staged_shared_words<kWide>();
  } else {
    return mmq_staged_types_shared_words<kType, kWide>();
  }
}

// The shared memory of a CTA of the fused kernel: the most any of its types needs.
template <int kWide, int... kTypes>
constexpr __host__ __device__ int mmq_staged_fused_shared_words() {
  return std::max({mmq_staged_fused_type_words<kTypes, kWide>()...});
}

// Whether the fused kernel is built for the types: each has a staged kernel that fits one CTA.
template <int kWide, int... kTypes>
constexpr __host__ __device__ bool mmq_staged_fused_fits() {
  return ((kTypes == GGML_TYPE_IQ2_S_ID || mmq_staged_types_fits<kTypes, kWide>()) && ...);
}

// The CTA's work for `expert` (inside the tensors' experts), looked up from tensor kIndex on,
// whose type is kType.
template <typename scalar_t, int kWide, bool need_check, int kCount, int kIndex, int kType, int... kRest>
static __device__ __forceinline__ void mmq_staged_fused_cta(
    const MmqStagedFusedTensors<kCount>& tensors,
    const int expert,
    const int* __restrict__ y,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ sorted_rows,
    scalar_t* __restrict__ dst,
    int* __restrict__ shared,
    const int ncols_x,
    const int nrows_x,
    const int nrows_y,
    const int top_k,
    const int numel,
    const int col0,
    const int it) {
  if constexpr (sizeof...(kRest) > 0) {
    if (expert >= tensors.lo[kIndex + 1]) {
      mmq_staged_fused_cta<scalar_t, kWide, need_check, kCount, kIndex + 1, kRest...>(
          tensors, expert, y, sorted_ids, sorted_rows, dst, shared, ncols_x, nrows_x, nrows_y, top_k, numel, col0, it);
      return;
    }
  }
  using Traits = MmqTraits<kType>;
  // the type's row: its header and ncols_x / 256 blocks (the host entry checks the tensor against it)
  const int stride_row_x = Traits::kRowMeta + ncols_x / QK_K * Traits::kBlockBytes;
  const int64_t stride_expert_x = (int64_t)nrows_x * stride_row_x;
  const char* x = tensors.x[kIndex];
  const int local = expert - tensors.lo[kIndex];
  if constexpr (kType == GGML_TYPE_IQ2_S_ID) {
    mmq_staged_iq2_s_cta<scalar_t, kWide, need_check>(
        x,
        local,
        stride_expert_x,
        y,
        sorted_ids,
        sorted_rows,
        dst,
        shared,
        ncols_x,
        nrows_x,
        stride_row_x,
        nrows_y,
        top_k,
        numel,
        col0,
        it);
  } else {
    mmq_stage_cta<scalar_t, kType, kWide, need_check>(
        x,
        local,
        stride_expert_x,
        y,
        sorted_ids,
        sorted_rows,
        dst,
        shared,
        ncols_x,
        nrows_x,
        stride_row_x,
        nrows_y,
        top_k,
        numel,
        col0,
        it);
  }
}

// grid (num_blocks of kWide sorted rows, ceil(N / 128)), block (32, 16): the launch of the
// one-tensor kernels, for the tensors of `tensors`, of the types kTypes. The other arguments are
// theirs (sorted_rows may be null). A block whose expert no tensor holds is skipped. Every
// tensor starts on a 16-byte boundary and an expert of it is a multiple of 16 bytes (the host
// entry checks both).
template <typename scalar_t, int kWide, bool need_check, int... kTypes>
__global__ void __launch_bounds__(kStThreads, 1) gguf_moe_mmq_staged_fused_kernel(
    const MmqStagedFusedTensors<sizeof...(kTypes)> tensors,
    const int* __restrict__ y,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ sorted_rows,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    scalar_t* __restrict__ dst,
    const int ncols_x,
    const int nrows_x,
    const int nrows_y,
    const int top_k,
    const int numel) {
  static_assert(kWide == 32 || kWide == 64, "kWide: 32 or 64");
  static_assert(mmq_staged_fused_fits<kWide, kTypes...>(), "a type without a staged kernel for this many routes");
  static_assert(
      mmq_staged_fused_shared_words<kWide, kTypes...>() * 4 <= kStSharedMax,
      "the shared memory of one CTA holds the staged tiles of every type of the launch");

  extern __shared__ int data_mul_mat_q[];
  const int jt = blockIdx.x;
  const int it = blockIdx.y;
  const int col0 = jt * kWide;
  if (col0 >= num_tokens_post_padded[0]) {
    return;
  }
  const int expert = expert_ids[jt];
  if (expert < tensors.lo[0] || expert >= tensors.end) {
    return;
  }
  mmq_staged_fused_cta<scalar_t, kWide, need_check, sizeof...(kTypes), 0, kTypes...>(
      tensors,
      expert,
      y,
      sorted_ids,
      sorted_rows,
      dst,
      data_mul_mat_q,
      ncols_x,
      nrows_x,
      nrows_y,
      top_k,
      numel,
      col0,
      it);
}

}  // namespace gguf_mma
}  // namespace sglang
