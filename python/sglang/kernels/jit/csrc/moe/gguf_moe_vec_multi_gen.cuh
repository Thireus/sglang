// SPDX-License-Identifier: MIT
//
// Host entry of the GGUF MoE vector projection that serves several routes of one expert per CTA,
// for every type of the vector kernel (gguf_moe_vec.cuh). The arguments and the launch are those
// of gguf_moe_vec_multi (gguf_moe_vec_multi.cuh, IQ2_S with a kernel of its own); the row layout
// of the type comes from that file's table. Device code:
// sgl_kernel/quantization/gguf/moe_vec_multi_gen.cuh.
#pragma once

#include <sgl_kernel/quantization/gguf/ggml-common.h>
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/quantization/gguf/moe_vec_multi_gen.cuh>
#include <sgl_kernel/quantization/gguf/moe_vec_multi_kt.cuh>
#include <sgl_kernel/quantization/gguf/quantize_q8_1.cuh>

#include "gguf_moe_vec.cuh"
#include <algorithm>
#include <cstdint>
#include <limits>

namespace sglang {

/// \brief Quantize input rows to Q8_1 and project the routes of `moe_align_block_size`, one expert block per CTA.
/// \param input Activations [tokens, K]; route s reads row s / top_k (top_k = 1 for the down projection).
/// \param weight Packed experts [expert_hi - expert_lo, row, row header + K / block values * block bytes].
/// \param sorted_token_ids Route ids grouped per expert in blocks of kRoutes; ids >= tokens * top_k pad.
/// \param expert_ids Expert of each block; a block whose expert is outside [expert_lo, expert_hi) is skipped
///        (negative: no expert). Its size bounds the blocks read.
/// \param num_tokens_post_padded int32[>=1]; blocks at or past it are skipped on the device.
/// \param lanes CTAs per row group: each walks every lanes-th block (1..65535).
/// \param output [tokens * top_k, row]; only the rows of valid routes are written (a caller that reads the
///        others zero-fills it first).
/// \param quantized_input Private Q8_1 scratch, int32 [tokens, padded K / 32 * 9] (the vector op's format).
/// \param prequantized Non-zero: quantized_input already holds the Q8_1 blocks of every row a route reads
///        (gguf_moe_cold_swiglu_q8 wrote them); the quantisation launch is skipped and input is not read.
/// \param expert_lo, expert_hi The experts `weight` holds, as expert_ids numbers them: expert e reads
///        weight[e - expert_lo]. (0, E) for a weight that holds every expert of the routing.
/// \tparam kOwnKernel The kernel of the type's own in place of the template: the trellis types' (IQ1_KT to IQ4_KT),
///         which unpacks a weight sub-block once for the routes of a block (moe_vec_multi_kt.cuh). Same rows.
template <typename scalar_t, int kQuantType, int kRoutes, int kRows, bool kPrefix, bool kOwnKernel = false>
void gguf_moe_vec_multi_gen(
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
    int64_t lanes,
    int64_t prequantized,
    int64_t expert_lo,
    int64_t expert_hi) {
  using namespace host;
  using Format = gguf::MoeVecFormat<kQuantType>;
  using Dot = gguf::MoeVecMultiDot<kQuantType>;
  // one row layout for the single-route kernel and this one
  static_assert(Dot::kBlockSize == Format::kBlockSize && Dot::kRowMeta == Format::kRowMeta);
  static_assert(Dot::kBlockBytes == Format::kBlockBytes);
  static_assert(Dot::kWords % Dot::kVdr == 0 && WARP_SIZE % (Dot::kWords / Dot::kVdr) == 0);
  static_assert(kRoutes >= 1 && kRoutes <= 16 && kRows >= 1 && kRows <= 32);
  constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();
  CHECK_HOST(tokens >= 0 && tokens <= kMaxIndex && top_k > 0 && top_k <= kMaxIndex);
  CHECK_HOST(row > 0 && row <= kMaxIndex);
  CHECK_HOST(tokens <= kMaxIndex / top_k);

  auto device = SymbolicDevice{};
  auto columns = SymbolicSize{"columns"};
  auto experts = SymbolicSize{"experts"};
  auto padded = SymbolicSize{"sorted_capacity"};
  auto blocks = SymbolicSize{"blocks"};
  TensorMatcher({tokens, columns}).with_dtype<scalar_t>().template with_device<kDLGPU>(device).verify(input);
  const int64_t k = columns.unwrap();
  CHECK_HOST(k > 0 && k % Format::kBlockSize == 0 && k <= kMaxIndex - 511);
  const int64_t packed_columns = Format::kRowMeta + k / Format::kBlockSize * Format::kBlockBytes;
  constexpr int kWeightAlignment = std::max({2, Format::kAlignment, Format::kRowMeta});
  TensorMatcher({experts, row, packed_columns})
      .with_dtype<uint8_t>()
      .with_device(device)
      .ensure_alignment(kWeightAlignment)
      .verify(weight);
  CHECK_HOST(packed_columns % kWeightAlignment == 0);
  CHECK_HOST(experts.unwrap() > 0 && experts.unwrap() <= kMaxIndex / row / (k / Format::kBlockSize));
  CHECK_HOST(expert_lo >= 0 && expert_lo < expert_hi && expert_hi <= kMaxIndex)
      << "GGUF multi-route vector expert range [" << expert_lo << ", " << expert_hi << ")";
  CHECK_HOST(expert_hi - expert_lo == experts.unwrap())
      << "GGUF multi-route vector expert range [" << expert_lo << ", " << expert_hi << ") for a weight of "
      << experts.unwrap() << " experts";
  TensorMatcher({padded}).with_dtype<int32_t>().with_device(device).verify(sorted_token_ids);
  TensorMatcher({blocks}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
  CHECK_HOST(blocks.unwrap() <= (padded.unwrap() + kRoutes - 1) / kRoutes);
  CHECK_HOST(blocks.unwrap() <= kMaxIndex);
  CHECK_HOST(lanes >= 1 && lanes <= 65535) << "GGUF multi-route vector lanes exceed the CUDA y-grid limit";
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(num_tokens_post_padded);
  CHECK_HOST(num_tokens_post_padded.numel() >= 1);
  TensorMatcher({tokens * top_k, row}).with_dtype<scalar_t>().with_device(device).verify(output);
  const int64_t padded_k = (k + 511) / 512 * 512;
  TensorMatcher({tokens, padded_k / 32 * 9}).with_dtype<int32_t>().with_device(device).verify(quantized_input);
  CHECK_HOST(tokens <= kMaxIndex / padded_k && tokens * top_k <= kMaxIndex / row);
  if (tokens == 0 || blocks.unwrap() == 0) return;

  const auto stream = LaunchKernel::resolve_device(device.unwrap());
  if (prequantized == 0) {
    quantize_row_q8_1_cuda<scalar_t>(
        static_cast<const scalar_t*>(input.data_ptr()),
        quantized_input.data_ptr(),
        static_cast<int>(k),
        static_cast<int>(tokens),
        stream);
  }
  const dim3 grid(
      static_cast<unsigned>((row + kRows - 1) / kRows), static_cast<unsigned>(std::min(lanes, blocks.unwrap())), 1);
  const dim3 block(WARP_SIZE, kRows, 1);
  if constexpr (kOwnKernel) {
    // the trellis types' kernel reads the index bytes of a row as 32-bit words
    static_assert(gguf::MoeVecMultiKt<kQuantType>::kServes, "the type has no multi-route kernel of its own");
    static_assert(kWeightAlignment % 4 == 0, "a trellis row starts on 4 bytes");
    gguf::moe_vec_multi_kt<scalar_t, kQuantType, kRoutes, kPrefix><<<grid, block, 0, stream>>>(
        weight.data_ptr(),
        quantized_input.data_ptr(),
        static_cast<scalar_t*>(output.data_ptr()),
        static_cast<const int32_t*>(sorted_token_ids.data_ptr()),
        static_cast<const int32_t*>(expert_ids.data_ptr()),
        static_cast<const int32_t*>(num_tokens_post_padded.data_ptr()),
        static_cast<int>(k),
        static_cast<int>(row),
        static_cast<int>(padded_k / 32 * 9),
        static_cast<int>(top_k),
        static_cast<int>(tokens * top_k),
        static_cast<int>(expert_lo),
        static_cast<int>(expert_hi),
        static_cast<int>(blocks.unwrap()));
  } else {
    gguf::moe_vec_multi_gen<scalar_t, kQuantType, kRoutes, kPrefix><<<grid, block, 0, stream>>>(
        weight.data_ptr(),
        quantized_input.data_ptr(),
        static_cast<scalar_t*>(output.data_ptr()),
        static_cast<const int32_t*>(sorted_token_ids.data_ptr()),
        static_cast<const int32_t*>(expert_ids.data_ptr()),
        static_cast<const int32_t*>(num_tokens_post_padded.data_ptr()),
        static_cast<int>(k),
        static_cast<int>(row),
        static_cast<int>(padded_k / 32 * 9),
        static_cast<int>(top_k),
        static_cast<int>(tokens * top_k),
        static_cast<int>(expert_lo),
        static_cast<int>(expert_hi),
        static_cast<int>(blocks.unwrap()));
  }
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
