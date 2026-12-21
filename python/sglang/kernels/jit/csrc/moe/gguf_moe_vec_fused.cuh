// SPDX-License-Identifier: MIT
//
// Host entries of the GGUF MoE vector projections that serve several weight tensors, each of a
// type of its own, in one launch: the experts of a layer split into groups. kTypes lists the
// tensors' types in the tensors' order (a module per list); the tensors hold consecutive ranges
// of experts from expert_lo. GgufMoeVecMultiFused launches the kernel that serves several routes
// of one expert per CTA (the arguments and the grid of gguf_moe_vec_multi), GgufMoeVecFused the
// one that serves one route per CTA (those of gguf_moe_a8_vec).
// Device code: sgl_kernel/quantization/gguf/moe_vec_fused.cuh.
#pragma once

#include <sgl_kernel/quantization/gguf/ggml-common.h>
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/quantization/gguf/moe_vec_fused.cuh>
#include <sgl_kernel/quantization/gguf/quantize_q8_1.cuh>

#include "gguf_moe_vec.cuh"
#include <algorithm>
#include <cstdint>
#include <limits>

namespace sglang {
namespace gguf {

// One weight argument per type of the list.
template <int kQuantType>
using MoeVecFusedWeight = tvm::ffi::TensorView;

// The kernels' table for the weight tensors [experts, row, row bytes of the tensor's type]:
// tensor g holds the experts that follow tensor g - 1's, the first from expert_lo. Every tensor
// is checked against its type's row layout.
template <int... kTypes>
MoeVecFusedTensors<sizeof...(kTypes)> moe_vec_fused_tensors(
    const tvm::ffi::TensorView* weights,
    const int64_t expert_lo,
    host::SymbolicDevice& device,
    const int64_t row,
    const int64_t k) {
  using namespace host;
  constexpr int kCount = sizeof...(kTypes);
  static_assert(kCount >= 2, "one tensor has the kernels of its own");
  // one row layout for the one-tensor kernels and these, and whole warps of threads per block
  static_assert(
      ((MoeVecMultiDot<kTypes>::kBlockSize == MoeVecFormat<kTypes>::kBlockSize &&
        MoeVecMultiDot<kTypes>::kRowMeta == MoeVecFormat<kTypes>::kRowMeta &&
        MoeVecMultiDot<kTypes>::kBlockBytes == MoeVecFormat<kTypes>::kBlockBytes) &&
       ...));
  static_assert(
      ((MoeVecMultiDot<kTypes>::kWords % MoeVecMultiDot<kTypes>::kVdr == 0 &&
        WARP_SIZE % (MoeVecMultiDot<kTypes>::kWords / MoeVecMultiDot<kTypes>::kVdr) == 0) &&
       ...));
  constexpr int kBlockSize[] = {MoeVecFormat<kTypes>::kBlockSize...};
  constexpr int kRowMeta[] = {MoeVecFormat<kTypes>::kRowMeta...};
  constexpr int kBlockBytes[] = {MoeVecFormat<kTypes>::kBlockBytes...};
  constexpr int kAlignment[] = {std::max({2, MoeVecFormat<kTypes>::kAlignment, MoeVecFormat<kTypes>::kRowMeta})...};
  constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();
  CHECK_HOST(expert_lo >= 0 && expert_lo <= kMaxIndex) << "GGUF fused vector kernel: first expert " << expert_lo;

  MoeVecFusedTensors<kCount> tensors{};
  int64_t lo = expert_lo;
  for (int g = 0; g < kCount; ++g) {
    auto experts = SymbolicSize{"experts"};
    CHECK_HOST(k % kBlockSize[g] == 0);
    const int64_t blocks = k / kBlockSize[g];
    const int64_t packed_columns = kRowMeta[g] + blocks * kBlockBytes[g];
    TensorMatcher({experts, row, packed_columns})
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(kAlignment[g])
        .verify(weights[g]);
    CHECK_HOST(packed_columns % kAlignment[g] == 0);
    CHECK_HOST(experts.unwrap() > 0 && experts.unwrap() <= kMaxIndex / row / blocks);
    CHECK_HOST(experts.unwrap() <= kMaxIndex - lo) << "GGUF fused vector kernel: experts past the int32 range";
    tensors.weight[g] = weights[g].data_ptr();
    tensors.lo[g] = static_cast<int>(lo);
    lo += experts.unwrap();
  }
  tensors.end = static_cast<int>(lo);
  return tensors;
}

}  // namespace gguf

/// \brief gguf_moe_vec_multi (and gguf_moe_vec_multi_gen) for several weight tensors in one launch.
template <typename scalar_t, int kRoutes, int kRows, int... kTypes>
struct GgufMoeVecMultiFused {
  /// \param input Activations [tokens, K]; route s reads row s / top_k (top_k = 1 for the down projection).
  /// \param weights One packed tensor per type of kTypes, [experts, row, row bytes of the type]: tensor g holds
  ///        the experts that follow tensor g - 1's, the first from expert_lo. A block whose expert is in no
  ///        tensor is skipped.
  /// \param sorted_token_ids, expert_ids, num_tokens_post_padded, output, quantized_input, lanes, prequantized
  ///        As gguf_moe_vec_multi takes them.
  static void
  run(tvm::ffi::TensorView input,
      gguf::MoeVecFusedWeight<kTypes>... weights,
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
      int64_t expert_lo) {
    using namespace host;
    static_assert(kRoutes >= 1 && kRoutes <= 16 && kRows >= 1 && kRows <= 32);
    constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();
    CHECK_HOST(tokens >= 0 && tokens <= kMaxIndex && top_k > 0 && top_k <= kMaxIndex);
    CHECK_HOST(row > 0 && row <= kMaxIndex);
    CHECK_HOST(tokens <= kMaxIndex / top_k);

    auto device = SymbolicDevice{};
    auto columns = SymbolicSize{"columns"};
    auto padded = SymbolicSize{"sorted_capacity"};
    auto blocks = SymbolicSize{"blocks"};
    TensorMatcher({tokens, columns}).with_dtype<scalar_t>().template with_device<kDLGPU>(device).verify(input);
    const int64_t k = columns.unwrap();
    CHECK_HOST(k > 0 && k <= kMaxIndex - 511);
    const tvm::ffi::TensorView views[] = {weights...};
    const auto tensors = gguf::moe_vec_fused_tensors<kTypes...>(views, expert_lo, device, row, k);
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
    gguf::moe_vec_multi_fused<scalar_t, kRoutes, kTypes...><<<grid, block, 0, stream>>>(
        tensors,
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
        static_cast<int>(blocks.unwrap()));
    CHECK_CUDA(cudaGetLastError());
  }
};

/// \brief gguf_moe_a8_vec for several weight tensors in one launch.
template <typename scalar_t, int kRows, int... kTypes>
struct GgufMoeVecFused {
  /// \param expert_ids Contiguous int32 routes [tokens, top_k]; a negative route is written zero, a route
  ///        whose expert is in no tensor is not written.
  /// \param weights, expert_lo As GgufMoeVecMultiFused::run.
  /// \param output, quantized_input, prequantized As gguf_moe_a8_vec takes them.
  static void
  run(tvm::ffi::TensorView input,
      gguf::MoeVecFusedWeight<kTypes>... weights,
      tvm::ffi::TensorView expert_ids,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView quantized_input,
      int64_t top_k,
      int64_t row,
      int64_t tokens,
      int64_t prequantized,
      int64_t expert_lo) {
    using namespace host;
    static_assert(kRows >= 1 && kRows <= 32);
    constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();
    CHECK_HOST(tokens >= 0 && tokens <= kMaxIndex && top_k > 0 && top_k <= kMaxIndex);
    CHECK_HOST(tokens <= 65535 / top_k) << "GGUF vector routes exceed the CUDA z-grid limit";
    CHECK_HOST(row > 0 && row <= kMaxIndex);

    auto device = SymbolicDevice{};
    auto columns = SymbolicSize{"columns"};
    TensorMatcher({tokens, columns}).with_dtype<scalar_t>().template with_device<kDLGPU>(device).verify(input);
    const int64_t k = columns.unwrap();
    CHECK_HOST(k > 0 && k <= kMaxIndex - 511);
    const tvm::ffi::TensorView views[] = {weights...};
    const auto tensors = gguf::moe_vec_fused_tensors<kTypes...>(views, expert_lo, device, row, k);
    TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
    CHECK_HOST(expert_ids.numel() == tokens * top_k);
    TensorMatcher({tokens * top_k, row}).with_dtype<scalar_t>().with_device(device).verify(output);
    const int64_t padded = (k + 511) / 512 * 512;
    TensorMatcher({tokens, padded / 32 * 9}).with_dtype<int32_t>().with_device(device).verify(quantized_input);
    CHECK_HOST(tokens <= kMaxIndex / padded && tokens * top_k <= kMaxIndex / row);
    if (tokens == 0) return;

    const auto stream = LaunchKernel::resolve_device(device.unwrap());
    if (prequantized == 0) {
      quantize_row_q8_1_cuda<scalar_t>(
          static_cast<const scalar_t*>(input.data_ptr()),
          quantized_input.data_ptr(),
          static_cast<int>(k),
          static_cast<int>(tokens),
          stream);
    }
    const dim3 grid(static_cast<unsigned>((row + kRows - 1) / kRows), 1, static_cast<unsigned>(tokens * top_k));
    const dim3 block(WARP_SIZE, kRows, 1);
    gguf::moe_vec_fused<scalar_t, kTypes...><<<grid, block, 0, stream>>>(
        tensors,
        quantized_input.data_ptr(),
        static_cast<scalar_t*>(output.data_ptr()),
        static_cast<const int32_t*>(expert_ids.data_ptr()),
        static_cast<int>(top_k),
        static_cast<int>(k),
        static_cast<int>(row),
        static_cast<int>(padded / 32 * 9));
    CHECK_CUDA(cudaGetLastError());
  }
};

}  // namespace sglang
