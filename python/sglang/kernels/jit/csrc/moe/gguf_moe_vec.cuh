#pragma once

#include <sgl_kernel/quantization/gguf/ggml-common.h>
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/quantization/gguf/moe_vec_types.cuh>
#include <sgl_kernel/quantization/gguf/quantize_q8_1.cuh>
#include <sgl_kernel/quantization/gguf/vec_row_layout.cuh>
#include <sgl_kernel/quantization/gguf/vecdotq.cuh>

#include <cstdint>
#include <limits>

namespace sglang {

/// \brief Quantize input rows to Q8_1 and project compact GGUF expert routes.
/// \param expert_ids Contiguous int32 routes; negative IDs write zero without reading operands.
/// \param output Zero-initialized private output, matching the AOT vector projection lifetime.
/// \param quantized_input Private Q8_1 scratch, with the same padded-row format as the AOT ABI.
/// \param prequantized Nonzero: quantized_input already holds the Q8_1 rows of input (no quantize launch).
/// \param expert_lo, expert_hi The experts of weight are routes [expert_lo, expert_hi) (one cold group of a
/// layer): a route of another expert >= 0 is not written; weight holds expert_hi - expert_lo experts.
template <typename scalar_t, int kQuantType>
void gguf_moe_a8_vec(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView expert_ids,
    tvm::ffi::TensorView output,
    tvm::ffi::TensorView quantized_input,
    int64_t top_k,
    int64_t row,
    int64_t tokens,
    int64_t prequantized,
    int64_t expert_lo,
    int64_t expert_hi) {
  using namespace host;
  using Format = gguf::MoeVecFormat<kQuantType>;
  constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();
  CHECK_HOST(tokens >= 0 && tokens <= kMaxIndex && top_k > 0 && top_k <= kMaxIndex);
  CHECK_HOST(tokens <= 65535 / top_k) << "GGUF vector routes exceed the CUDA z-grid limit";
  CHECK_HOST(row > 0 && row <= kMaxIndex);

  auto device = SymbolicDevice{};
  auto columns = SymbolicSize{"columns"};
  auto experts = SymbolicSize{"experts"};
  TensorMatcher({tokens, columns}).with_dtype<scalar_t>().template with_device<kDLGPU>(device).verify(input);
  const int64_t k = columns.unwrap();
  CHECK_HOST(k > 0 && k <= kMaxIndex - 511 && k % Format::kBlockSize == 0);
  const int64_t packed_columns = gguf::vec_row_bytes<Format>(k);
  constexpr int kWeightAlignment = std::max({2, Format::kAlignment, Format::kRowMeta});
  TensorMatcher({experts, row, packed_columns})
      .with_dtype<uint8_t>()
      .with_device(device)
      .ensure_alignment(kWeightAlignment)
      .verify(weight);
  CHECK_HOST(packed_columns % kWeightAlignment == 0);
  CHECK_HOST(experts.unwrap() > 0 && experts.unwrap() <= kMaxIndex / row / (k / Format::kBlockSize));
  CHECK_HOST(expert_lo >= 0 && expert_lo < expert_hi && expert_hi <= kMaxIndex);
  CHECK_HOST(expert_hi - expert_lo == experts.unwrap()) << "the expert range must span the weight's experts";
  TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
  CHECK_HOST(expert_ids.numel() == tokens * top_k);
  TensorMatcher({tokens * top_k, row}).with_dtype<scalar_t>().with_device(device).verify(output);
  const int64_t padded = (k + 511) / 512 * 512;
  TensorMatcher({tokens, padded / 32 * 9}).with_dtype<int32_t>().with_device(device).verify(quantized_input);
  CHECK_HOST(tokens <= kMaxIndex / padded && tokens * top_k <= kMaxIndex / row);
  if (tokens == 0) return;

  const auto stream = LaunchKernel::resolve_device(device.unwrap());
  if (!prequantized) {
    quantize_row_q8_1_cuda<scalar_t>(
        static_cast<const scalar_t*>(input.data_ptr()),
        quantized_input.data_ptr(),
        static_cast<int>(k),
        static_cast<int>(tokens),
        stream);
  }
  Format::template run<scalar_t>(
      weight.data_ptr(),
      quantized_input.data_ptr(),
      static_cast<scalar_t*>(output.data_ptr()),
      static_cast<const int32_t*>(expert_ids.data_ptr()),
      static_cast<int>(top_k),
      static_cast<int>(tokens),
      static_cast<int>(k),
      static_cast<int>(row),
      static_cast<int>(padded / 32 * 9),
      static_cast<int>(expert_lo),
      static_cast<int>(expert_hi),
      stream);
  CHECK_CUDA(cudaGetLastError());
}

/// \brief The Q8_1 rows of input in the vector kernels' layout ([tokens, padded K / 32 * 9] int32), one
/// launch: what gguf_moe_a8_vec makes before its projection, for several projections of the same input.
template <typename scalar_t, int kQuantType>
void gguf_moe_a8_vec_quantize(tvm::ffi::TensorView input, tvm::ffi::TensorView quantized_input) {
  using namespace host;
  constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();
  auto device = SymbolicDevice{};
  auto tokens = SymbolicSize{"tokens"};
  auto columns = SymbolicSize{"columns"};
  TensorMatcher({tokens, columns}).with_dtype<scalar_t>().template with_device<kDLGPU>(device).verify(input);
  const int64_t k = columns.unwrap();
  CHECK_HOST(k > 0 && k <= kMaxIndex - 511 && k % 32 == 0);
  const int64_t padded = (k + 511) / 512 * 512;
  TensorMatcher({tokens, padded / 32 * 9}).with_dtype<int32_t>().with_device(device).verify(quantized_input);
  CHECK_HOST(tokens.unwrap() <= kMaxIndex / padded);
  if (tokens.unwrap() == 0) return;
  const auto stream = LaunchKernel::resolve_device(device.unwrap());
  quantize_row_q8_1_cuda<scalar_t>(
      static_cast<const scalar_t*>(input.data_ptr()),
      quantized_input.data_ptr(),
      static_cast<int>(k),
      static_cast<int>(tokens.unwrap()),
      stream);
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
