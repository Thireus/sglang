// SPDX-License-Identifier: MIT
//
// Host entries of the staged GGUF MoE MMQ for several weight tensors, each of a type of its own,
// in one launch: the experts of a layer split into groups. kTypes lists the tensors' types in the
// tensors' order (a module per list); the tensors hold consecutive ranges of experts from
// expert_lo. The arguments, the activation quantisation and the grid are those of
// gguf_moe_mmq_staged (gguf_moe_mmq_staged.cuh), whose three entries these repeat.
// Device code: sgl_kernel/quantization/gguf_mma/mmq_staged_fused.cuh.
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/quantization/gguf_mma/mmq_staged_fused.cuh>

#include <cstdint>
#include <limits>

namespace sglang {

namespace gguf_mmq_staged_fused_detail {

// One weight argument per type of the list.
template <int kQuantType>
using Weight = tvm::ffi::TensorView;

// sorted_rows and row_count as in gguf_mmq_staged_detail::launch (null: the dense output, every
// input row quantised). weights[g] holds the experts that follow weights[g - 1]'s, the first from
// expert_lo; a block of an expert in no tensor is skipped on the device.
template <typename scalar_t, int kWide, int... kTypes>
void launch(
    tvm::ffi::TensorView input,
    const tvm::ffi::TensorView* weights,
    tvm::ffi::TensorView sorted_token_ids,
    const tvm::ffi::TensorView* sorted_rows,
    tvm::ffi::TensorView expert_ids,
    tvm::ffi::TensorView num_tokens_post_padded,
    tvm::ffi::TensorView output,
    tvm::ffi::TensorView quantized_input,
    const tvm::ffi::TensorView* row_count,
    int64_t top_k,
    int64_t row,
    int64_t tokens,
    int64_t expert_lo) {
  using namespace host;
  constexpr int kCount = sizeof...(kTypes);
  static_assert(kCount >= 2, "one tensor has the kernels of its own");
  static_assert(
      gguf_mma::mmq_staged_fused_fits<kWide, kTypes...>(),
      "the staged MMQ kernel is not built for one of the types with this many routes");
  static_assert(
      gguf_mma::mmq_staged_fused_shared_words<kWide, kTypes...>() * 4 <= gguf_mma::kStSharedMax,
      "the staged tiles of one of the types do not fit the shared memory of one CTA");
  // one activation quantisation for every tensor: the D4 layout (a type whose product reads the
  // block sums of the other layout keeps the launches of its own)
  static_assert(
      (!gguf_mma::mmq_act_sums<kTypes>::value && ...),
      "the fused staged launch quantises its activations once, in the D4 layout");
  constexpr int kAlignment[] = {gguf_mma::MmqTraits<kTypes>::kAlignment...};
  constexpr int kRowMeta[] = {gguf_mma::MmqTraits<kTypes>::kRowMeta...};
  constexpr int kBlockBytes[] = {gguf_mma::MmqTraits<kTypes>::kBlockBytes...};
  constexpr int kIds[] = {kTypes...};
  constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();
  CHECK_HOST(tokens >= 0 && tokens <= kMaxIndex && top_k > 0 && top_k <= kMaxIndex);
  CHECK_HOST(row > 0 && row <= kMaxIndex);
  CHECK_HOST(tokens <= kMaxIndex / top_k);
  CHECK_HOST(expert_lo >= 0 && expert_lo <= kMaxIndex);

  auto device = SymbolicDevice{};
  auto columns = SymbolicSize{"columns"};
  auto padded = SymbolicSize{"sorted_capacity"};
  auto blocks = SymbolicSize{"blocks"};
  auto out_rows = SymbolicSize{"output_rows"};
  TensorMatcher({tokens, columns}).with_dtype<scalar_t>().template with_device<kDLGPU>(device).verify(input);
  const int64_t k = columns.unwrap();
  CHECK_HOST(k > 0 && k % QK_K == 0 && k <= kMaxIndex);

  // Each tensor as the one-tensor entry takes it: the kernel copies a row block out of the aligned
  // 16-byte vectors that hold it, so a tensor starts on a 16-byte boundary and an expert of it is a
  // multiple of 16 bytes.
  gguf_mma::MmqStagedFusedTensors<kCount> tensors{};
  int64_t lo = expert_lo;
  for (int g = 0; g < kCount; ++g) {
    auto experts = SymbolicSize{"experts"};
    const int64_t row_bytes = kRowMeta[g] + k / QK_K * kBlockBytes[g];
    TensorMatcher({experts, row, row_bytes})
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(kAlignment[g])
        .verify(weights[g]);
    CHECK_HOST(reinterpret_cast<std::uintptr_t>(weights[g].data_ptr()) % 16 == 0)
        << "the packed experts must start on a 16-byte boundary";
    CHECK_HOST(row_bytes % kAlignment[g] == 0) << "GGUF MMQ row size of type " << kIds[g];
    CHECK_HOST(experts.unwrap() > 0 && experts.unwrap() <= kMaxIndex - lo);
    CHECK_HOST(row * row_bytes <= kMaxIndex) << "one expert row block must be addressable with int32 offsets";
    CHECK_HOST(row * row_bytes % 16 == 0) << "one expert must be a multiple of 16 bytes";
    tensors.x[g] = static_cast<const char*>(weights[g].data_ptr());
    tensors.lo[g] = static_cast<int>(lo);
    lo += experts.unwrap();
  }
  tensors.end = static_cast<int>(lo);

  TensorMatcher({padded}).with_dtype<int32_t>().with_device(device).verify(sorted_token_ids);
  TensorMatcher({blocks}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
  CHECK_HOST(blocks.unwrap() <= (padded.unwrap() + kWide - 1) / kWide);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(num_tokens_post_padded);
  CHECK_HOST(num_tokens_post_padded.numel() >= 1);
  if (sorted_rows == nullptr) {
    TensorMatcher({tokens * top_k, row}).with_dtype<scalar_t>().with_device(device).verify(output);
  } else {
    TensorMatcher({padded}).with_dtype<int32_t>().with_device(device).verify(*sorted_rows);
    TensorMatcher({out_rows, row}).with_dtype<scalar_t>().with_device(device).verify(output);
    CHECK_HOST(out_rows.unwrap() <= kMaxIndex / row);
  }
  TensorMatcher({k / 128, tokens, gguf_mma::kTileYK}).with_dtype<int32_t>().with_device(device).verify(quantized_input);
  CHECK_HOST(reinterpret_cast<std::uintptr_t>(quantized_input.data_ptr()) % 16 == 0)
      << "the activation scratch is read 16 bytes at a time";
  CHECK_HOST(tokens * top_k <= kMaxIndex / row);
  if (row_count != nullptr) {
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(*row_count);
  }
  if (tokens == 0 || blocks.unwrap() == 0) return;

  const auto stream = LaunchKernel::resolve_device(device.unwrap());
  if (row_count == nullptr) {
    gguf_mma::quantize_mmq_q8_1_d4_cuda<scalar_t>(
        static_cast<const scalar_t*>(input.data_ptr()),
        quantized_input.data_ptr(),
        static_cast<int>(k),
        static_cast<int>(tokens),
        stream);
  } else {
    gguf_mma::quantize_mmq_q8_1_d4_counted_cuda<scalar_t>(
        static_cast<const scalar_t*>(input.data_ptr()),
        quantized_input.data_ptr(),
        static_cast<const int32_t*>(row_count->data_ptr()),
        static_cast<int>(k),
        static_cast<int>(tokens),
        stream);
  }
  CHECK_CUDA(cudaGetLastError());

  const bool need_check = row % gguf_mma::kMmqY != 0;
  const dim3 grid(
      static_cast<unsigned>(blocks.unwrap()), static_cast<unsigned>((row + gguf_mma::kMmqY - 1) / gguf_mma::kMmqY), 1);
  const dim3 block(gguf_mma::kWarpSize, gguf_mma::kStWarps, 1);
  constexpr int kSharedBytes = gguf_mma::mmq_staged_fused_shared_words<kWide, kTypes...>() * sizeof(int);
  auto run = [&](auto kernel) {
    CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
    kernel<<<grid, block, kSharedBytes, stream>>>(
        tensors,
        static_cast<const int*>(quantized_input.data_ptr()),
        static_cast<const int32_t*>(sorted_token_ids.data_ptr()),
        sorted_rows == nullptr ? nullptr : static_cast<const int32_t*>(sorted_rows->data_ptr()),
        static_cast<const int32_t*>(expert_ids.data_ptr()),
        static_cast<const int32_t*>(num_tokens_post_padded.data_ptr()),
        static_cast<scalar_t*>(output.data_ptr()),
        static_cast<int>(k),
        static_cast<int>(row),
        static_cast<int>(tokens),
        static_cast<int>(top_k),
        static_cast<int>(tokens * top_k));
    CHECK_CUDA(cudaGetLastError());
  };
  if (need_check) {
    run(gguf_mma::gguf_moe_mmq_staged_fused_kernel<scalar_t, kWide, true, kTypes...>);
  } else {
    run(gguf_mma::gguf_moe_mmq_staged_fused_kernel<scalar_t, kWide, false, kTypes...>);
  }
}

}  // namespace gguf_mmq_staged_fused_detail

/// \brief gguf_moe_mmq_staged and its two compact forms for several weight tensors in one launch.
template <typename scalar_t, int kWide, int... kTypes>
struct GgufMoeMmqStagedFused {
  /// \param weights One packed tensor per type of kTypes, [experts, N, row bytes of the type]: tensor g holds
  ///        the experts that follow tensor g - 1's, the first from expert_lo.
  /// The other arguments are gguf_moe_mmq_staged's.
  static void
  run(tvm::ffi::TensorView input,
      gguf_mmq_staged_fused_detail::Weight<kTypes>... weights,
      tvm::ffi::TensorView sorted_token_ids,
      tvm::ffi::TensorView expert_ids,
      tvm::ffi::TensorView num_tokens_post_padded,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView quantized_input,
      int64_t top_k,
      int64_t row,
      int64_t tokens,
      int64_t expert_lo) {
    const tvm::ffi::TensorView views[] = {weights...};
    gguf_mmq_staged_fused_detail::launch<scalar_t, kWide, kTypes...>(
        input,
        views,
        sorted_token_ids,
        nullptr,
        expert_ids,
        num_tokens_post_padded,
        output,
        quantized_input,
        nullptr,
        top_k,
        row,
        tokens,
        expert_lo);
  }

  /// \brief gguf_moe_mmq_staged_rows: sorted column c is written to row sorted_rows[c] of a compact output.
  static void run_rows(
      tvm::ffi::TensorView input,
      gguf_mmq_staged_fused_detail::Weight<kTypes>... weights,
      tvm::ffi::TensorView sorted_token_ids,
      tvm::ffi::TensorView sorted_rows,
      tvm::ffi::TensorView expert_ids,
      tvm::ffi::TensorView num_tokens_post_padded,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView quantized_input,
      int64_t top_k,
      int64_t row,
      int64_t tokens,
      int64_t expert_lo) {
    const tvm::ffi::TensorView views[] = {weights...};
    gguf_mmq_staged_fused_detail::launch<scalar_t, kWide, kTypes...>(
        input,
        views,
        sorted_token_ids,
        &sorted_rows,
        expert_ids,
        num_tokens_post_padded,
        output,
        quantized_input,
        nullptr,
        top_k,
        row,
        tokens,
        expert_lo);
  }

  /// \brief gguf_moe_mmq_staged_counted: only the first row_count[0] rows of `input` hold activations.
  static void run_counted(
      tvm::ffi::TensorView input,
      gguf_mmq_staged_fused_detail::Weight<kTypes>... weights,
      tvm::ffi::TensorView sorted_token_ids,
      tvm::ffi::TensorView expert_ids,
      tvm::ffi::TensorView num_tokens_post_padded,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView quantized_input,
      tvm::ffi::TensorView row_count,
      int64_t top_k,
      int64_t row,
      int64_t tokens,
      int64_t expert_lo) {
    const tvm::ffi::TensorView views[] = {weights...};
    gguf_mmq_staged_fused_detail::launch<scalar_t, kWide, kTypes...>(
        input,
        views,
        sorted_token_ids,
        nullptr,
        expert_ids,
        num_tokens_post_padded,
        output,
        quantized_input,
        &row_count,
        top_k,
        row,
        tokens,
        expert_lo);
  }
};

}  // namespace sglang
