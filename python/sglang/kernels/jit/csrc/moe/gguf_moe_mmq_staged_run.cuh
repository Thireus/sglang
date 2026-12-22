// SPDX-License-Identifier: MIT
//
// Host entry of the run form of the staged GGUF MoE int8 tensor-core matmul (gguf_moe_mmq_staged.cuh): the
// same projection with the same bits, a CTA taking up to kRun consecutive blocks of kWide routes of one
// expert, so that a tile of the expert is copied and unpacked once for all of them instead of once a
// block. Every type runs the template on its tile loader and product.
// Device code: sgl_kernel/quantization/gguf_mma/mmq_staged_run.cuh.
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/quantization/gguf_mma/mmq_staged_run.cuh>

#include <cstdint>
#include <limits>

namespace sglang {

namespace gguf_mmq_staged_run_detail {

// sorted_rows == nullptr: route s is written to output row s and the output is [tokens * top_k, N].
// Otherwise sorted_rows[c] is the output row of sorted column c (a compact output of any row count).
// row_count != nullptr (int32 [1] on the device): only the first row_count[0] rows of the input hold
// activations (a compact input in a buffer sized for every route); the activation quantisation runs
// over those rows and reads the count on the device. The routes must not point past them.
// [expert_lo, expert_hi): the experts `weight` holds (expert e at index e - expert_lo); a block of
// another expert is skipped on the device. (0, the expert count) is a one-type layer.
// The arguments and their checks are those of gguf_mmq_staged_detail::launch.
template <typename scalar_t, int kQuantType, int kWide, int kRun>
void launch(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView weight,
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
    int64_t expert_lo,
    int64_t expert_hi) {
  using namespace host;
  using Traits = gguf_mma::MmqTraits<kQuantType>;
  static_assert(
      gguf_mma::mmq_product<kQuantType>() != gguf_mma::MmqProduct::kOther,
      "the staged MMQ kernel has no product for this type");
  static_assert(
      gguf_mma::mmq_staged_run_fits<kQuantType, kWide, kRun>(),
      "the run form of the staged MMQ kernel is not built for this type with this many routes and blocks");
  constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();
  CHECK_HOST(tokens >= 0 && tokens <= kMaxIndex && top_k > 0 && top_k <= kMaxIndex);
  CHECK_HOST(row > 0 && row <= kMaxIndex);
  CHECK_HOST(tokens <= kMaxIndex / top_k);

  auto device = SymbolicDevice{};
  auto columns = SymbolicSize{"columns"};
  auto experts = SymbolicSize{"experts"};
  auto row_bytes = SymbolicSize{"row_bytes"};
  auto padded = SymbolicSize{"sorted_capacity"};
  auto blocks = SymbolicSize{"blocks"};
  auto out_rows = SymbolicSize{"output_rows"};
  TensorMatcher({tokens, columns}).with_dtype<scalar_t>().template with_device<kDLGPU>(device).verify(input);
  const int64_t k = columns.unwrap();
  CHECK_HOST(k > 0 && k % QK_K == 0 && k <= kMaxIndex);
  // The kernel copies each row block out of the aligned 16-byte vectors that hold it: with the tensor's
  // first byte on a 16-byte boundary and every expert a multiple of 16 bytes, no vector it copies leaves the
  // tensor (a row may start anywhere on an even byte: IQ2_S rows of 2,304 values are 738 bytes).
  TensorMatcher({experts, row, row_bytes})
      .with_dtype<uint8_t>()
      .with_device(device)
      .ensure_alignment(Traits::kAlignment)
      .verify(weight);
  CHECK_HOST(reinterpret_cast<std::uintptr_t>(weight.data_ptr()) % 16 == 0)
      << "the packed experts must start on a 16-byte boundary";
  CHECK_HOST(row_bytes.unwrap() == Traits::kRowMeta + k / QK_K * Traits::kBlockBytes)
      << "GGUF MMQ row size differs from ggml_row_size for type " << kQuantType;
  CHECK_HOST(row_bytes.unwrap() % Traits::kAlignment == 0);
  CHECK_HOST(experts.unwrap() > 0 && experts.unwrap() <= kMaxIndex);
  CHECK_HOST(expert_lo >= 0 && expert_lo < expert_hi && expert_hi <= kMaxIndex);
  CHECK_HOST(expert_hi - expert_lo == experts.unwrap()) << "the expert range is not the weight's expert count";
  CHECK_HOST(row * row_bytes.unwrap() <= kMaxIndex) << "one expert row block must be addressable with int32 offsets";
  CHECK_HOST(row * row_bytes.unwrap() % 16 == 0) << "one expert must be a multiple of 16 bytes";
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
  // by the type: the D4 layout, or the one with the block sums (mmq_classic.cuh), as the 16-route kernel
  if (row_count == nullptr) {
    gguf_mma::quantize_mmq_q8_1_cuda<scalar_t, kQuantType>(
        static_cast<const scalar_t*>(input.data_ptr()),
        quantized_input.data_ptr(),
        static_cast<int>(k),
        static_cast<int>(tokens),
        stream);
  } else {
    gguf_mma::quantize_mmq_q8_1_counted_cuda<scalar_t, kQuantType>(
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
  constexpr int kSharedBytes = gguf_mma::mmq_staged_run_shared_words<kQuantType, kWide, kRun>() * sizeof(int);
  auto run = [&](auto kernel) {
    CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
    kernel<<<grid, block, kSharedBytes, stream>>>(
        static_cast<const char*>(weight.data_ptr()),
        static_cast<const int*>(quantized_input.data_ptr()),
        static_cast<const int32_t*>(sorted_token_ids.data_ptr()),
        sorted_rows == nullptr ? nullptr : static_cast<const int32_t*>(sorted_rows->data_ptr()),
        static_cast<const int32_t*>(expert_ids.data_ptr()),
        static_cast<const int32_t*>(num_tokens_post_padded.data_ptr()),
        static_cast<scalar_t*>(output.data_ptr()),
        static_cast<int>(k),
        static_cast<int>(row),
        static_cast<int>(row_bytes.unwrap()),
        static_cast<int64_t>(row) * row_bytes.unwrap(),
        static_cast<int>(tokens),
        static_cast<int>(top_k),
        static_cast<int>(tokens * top_k),
        static_cast<int>(expert_lo),
        static_cast<int>(expert_hi));
    CHECK_CUDA(cudaGetLastError());
  };
  if (need_check) {
    run(gguf_mma::gguf_moe_mmq_staged_run_kernel<scalar_t, kQuantType, kWide, kRun, true>);
  } else {
    run(gguf_mma::gguf_moe_mmq_staged_run_kernel<scalar_t, kQuantType, kWide, kRun, false>);
  }
}

}  // namespace gguf_mmq_staged_run_detail

/// \brief gguf_moe_mmq_staged with up to kRun blocks of one expert per CTA (the same arguments).
/// \param input Activations [tokens, K]; route s reads row s / top_k (top_k = 1 for the down projection).
/// \param weight Packed experts [E, N, row_bytes], row_bytes = row header + K / 256 * block bytes.
/// \param sorted_token_ids Route ids grouped per expert in blocks of kWide; ids >= tokens * top_k pad.
/// \param expert_ids Expert of each block, an expert's blocks one after the other; negative blocks are
///        skipped. Its size bounds the grid.
/// \param num_tokens_post_padded int32[>=1]; blocks at or past it are skipped on the device.
/// \param output [tokens * top_k, N]; only the rows of valid routes are written (a caller that reads the
///        others zero-fills it first).
/// \param quantized_input Private scratch, int32 [K / 128, tokens, 36].
/// \param expert_lo, expert_hi The experts `weight` holds: expert e sits at index e - expert_lo and a
///        block of an expert outside the range is skipped (0 and E for a layer of one type).
template <typename scalar_t, int kQuantType, int kWide, int kRun>
void gguf_moe_mmq_staged_run(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView sorted_token_ids,
    tvm::ffi::TensorView expert_ids,
    tvm::ffi::TensorView num_tokens_post_padded,
    tvm::ffi::TensorView output,
    tvm::ffi::TensorView quantized_input,
    int64_t top_k,
    int64_t row,
    int64_t tokens,
    int64_t expert_lo,
    int64_t expert_hi) {
  gguf_mmq_staged_run_detail::launch<scalar_t, kQuantType, kWide, kRun>(
      input,
      weight,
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
      expert_lo,
      expert_hi);
}

/// \brief The same projection into a compact output: sorted column c is written to row sorted_rows[c].
/// \param sorted_rows int32, aligned with sorted_token_ids; read for the valid routes only.
/// \param output [rows, N] for any row count; the caller sizes it for the rows it mapped.
template <typename scalar_t, int kQuantType, int kWide, int kRun>
void gguf_moe_mmq_staged_run_rows(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView sorted_token_ids,
    tvm::ffi::TensorView sorted_rows,
    tvm::ffi::TensorView expert_ids,
    tvm::ffi::TensorView num_tokens_post_padded,
    tvm::ffi::TensorView output,
    tvm::ffi::TensorView quantized_input,
    int64_t top_k,
    int64_t row,
    int64_t tokens,
    int64_t expert_lo,
    int64_t expert_hi) {
  gguf_mmq_staged_run_detail::launch<scalar_t, kQuantType, kWide, kRun>(
      input,
      weight,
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
      expert_lo,
      expert_hi);
}

/// \brief The projection of a compact input: only the first row_count[0] rows of `input` hold activations.
/// \param input [rows, K] with rows = `tokens` (a buffer sized for every route; top_k is 1).
/// \param sorted_token_ids The input (and output) row of each sorted column; an id outside [0, tokens) pads.
/// \param row_count int32 [1] on the device: the rows the activation quantisation covers; every valid id is below it.
/// \param output [tokens, N]; only the rows of valid ids are written.
template <typename scalar_t, int kQuantType, int kWide, int kRun>
void gguf_moe_mmq_staged_run_counted(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView sorted_token_ids,
    tvm::ffi::TensorView expert_ids,
    tvm::ffi::TensorView num_tokens_post_padded,
    tvm::ffi::TensorView output,
    tvm::ffi::TensorView quantized_input,
    tvm::ffi::TensorView row_count,
    int64_t top_k,
    int64_t row,
    int64_t tokens,
    int64_t expert_lo,
    int64_t expert_hi) {
  gguf_mmq_staged_run_detail::launch<scalar_t, kQuantType, kWide, kRun>(
      input,
      weight,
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
      expert_lo,
      expert_hi);
}

}  // namespace sglang
