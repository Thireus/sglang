// SPDX-License-Identifier: MIT
//
// Host entry of the single-route GGUF MoE vector kernel of the IQ1 types with kRows rows of an
// expert a warp (sgl_kernel/quantization/gguf/moe_vec_iq1.cuh): gguf_moe_a8_vec's projection
// (gguf_moe_vec.cuh) with the same bits. JIT-only.
#pragma once

#include <sgl_kernel/quantization/gguf/ggml-common.h>
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/quantization/gguf/moe_vec_grid.cuh>
#include <sgl_kernel/quantization/gguf/moe_vec_iq1.cuh>
#include <sgl_kernel/quantization/gguf/quantize_q8_1.cuh>
#include <sgl_kernel/quantization/gguf/vecdotq.cuh>

#include <cstdint>
#include <limits>

namespace sglang {

/// \brief Quantize input rows to Q8_1 and project compact GGUF expert routes, kRows rows of N a warp.
/// The arguments up to expert_hi and their checks are gguf_moe_a8_vec's; every route with an id in
/// [expert_lo, expert_hi) and every negative one has its row written.
/// \param row Rows of an expert, a multiple of kRows.
/// \param warps Warps a CTA (1..32): kRows x warps rows of one expert.
/// \param ctas The most CTAs of the grid (0: moe_vec_grid's); a CTA of a smaller grid walks several
///        groups of rows.
template <typename scalar_t, int kQuantType, int kRows>
void gguf_moe_vec_iq1(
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
    int64_t expert_hi,
    int64_t warps,
    int64_t ctas) {
  using namespace host;
  using Format = gguf::MoeVecFormat<kQuantType>;
  static_assert(kRows == 2 || kRows == 4 || kRows == 8, "2, 4 or 8 rows a warp");
  constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();
  CHECK_HOST(tokens >= 0 && tokens <= kMaxIndex && top_k > 0 && top_k <= kMaxIndex);
  CHECK_HOST(tokens <= kMaxIndex / top_k);
  CHECK_HOST(row > 0 && row <= kMaxIndex && row % kRows == 0) << "an expert's rows must be whole groups of " << kRows;
  CHECK_HOST(warps >= 1 && warps <= 32) << "1..32 warps a CTA, got " << warps;
  CHECK_HOST(ctas >= 0 && ctas <= kMaxIndex);

  auto device = SymbolicDevice{};
  auto columns = SymbolicSize{"columns"};
  auto experts = SymbolicSize{"experts"};
  TensorMatcher({tokens, columns}).with_dtype<scalar_t>().template with_device<kDLGPU>(device).verify(input);
  const int64_t k = columns.unwrap();
  CHECK_HOST(k > 0 && k <= kMaxIndex - 511 && k % Format::kBlockSize == 0);
  const int64_t packed_columns = Format::kRowMeta + k / Format::kBlockSize * Format::kBlockBytes;
  // IQ1_M's codes and scales are read as 32-bit words, the other types' fields as 16-bit ones
  constexpr int kWeightAlignment = kQuantType == 29 ? 4 : 2;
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
  const int64_t groups = (row / kRows + warps - 1) / warps;  // of an expert's rows, one a CTA
  const int64_t jobs = groups * tokens * top_k;
  const int64_t grid = gguf::moe_vec_grid(jobs, warps * WARP_SIZE, ctas, device.unwrap().device_id);
  LaunchKernel(static_cast<unsigned>(grid), dim3(WARP_SIZE, static_cast<unsigned>(warps), 1), stream)(
      gguf::moe_vec_iq1<scalar_t, kQuantType, kRows>,
      static_cast<const void*>(weight.data_ptr()),
      static_cast<const void*>(quantized_input.data_ptr()),
      static_cast<scalar_t*>(output.data_ptr()),
      static_cast<const int*>(expert_ids.data_ptr()),
      static_cast<int>(top_k),
      static_cast<int>(k),
      static_cast<int>(row),
      static_cast<int>(padded / 32 * 9),
      static_cast<int>(expert_lo),
      static_cast<int>(expert_hi),
      static_cast<int>(groups),
      static_cast<int>(jobs));
}

}  // namespace sglang
