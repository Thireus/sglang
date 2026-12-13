// SPDX-License-Identifier: MIT
//
// Host entry of the dense GGUF int8 tensor-core matmul: one packed matrix times a batch of
// activation rows, for the types of the GGUF MoE MMQ kernel. The device code is ported from
// ik_llama.cpp (Copyright (C) 2024-2025 Iwan Kawrakow and the ik_llama.cpp authors, MIT), see
// sgl_kernel/quantization/gguf_mma/mmq_dense.cuh.
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/quantization/gguf_mma/mmq_dense.cuh>

#include <cstdint>
#include <limits>

namespace sglang {

/// \brief `input @ W.T` for one packed GGUF matrix with int8 MMA.
/// \param input Activations [tokens, K], K a multiple of 256.
/// \param weight Packed rows [N, row_bytes], row_bytes = row header + K / 256 * block bytes.
/// \param output [tokens, N]; every element is written.
/// \param quantized_input Private scratch, int32 [K / 128, tokens, 36].
/// kTile is the kernel's mmq_x: the activation rows a CTA multiplies.
template <typename scalar_t, int kQuantType, int kTile>
void gguf_mmq_dense(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView output,
    tvm::ffi::TensorView quantized_input) {
  using namespace host;
  using Traits = gguf_mma::MmqTraits<kQuantType>;
  constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();

  auto device = SymbolicDevice{};
  auto tokens_size = SymbolicSize{"tokens"};
  auto columns = SymbolicSize{"columns"};
  auto rows = SymbolicSize{"rows"};
  auto row_bytes = SymbolicSize{"row_bytes"};
  TensorMatcher({tokens_size, columns}).with_dtype<scalar_t>().template with_device<kDLGPU>(device).verify(input);
  const int64_t tokens = tokens_size.unwrap();
  const int64_t k = columns.unwrap();
  CHECK_HOST(k > 0 && k % QK_K == 0 && k <= kMaxIndex);
  CHECK_HOST(tokens >= 0 && tokens <= kMaxIndex);
  TensorMatcher({rows, row_bytes})
      .with_dtype<uint8_t>()
      .with_device(device)
      .ensure_alignment(Traits::kAlignment)
      .verify(weight);
  const int64_t row = rows.unwrap();
  CHECK_HOST(row_bytes.unwrap() == Traits::kRowMeta + k / QK_K * Traits::kBlockBytes)
      << "GGUF MMQ row size differs from ggml_row_size for type " << kQuantType;
  CHECK_HOST(row_bytes.unwrap() % Traits::kAlignment == 0);
  CHECK_HOST(row > 0 && row * row_bytes.unwrap() <= kMaxIndex) << "the matrix must be addressable with int32 offsets";
  TensorMatcher({tokens, row}).with_dtype<scalar_t>().with_device(device).verify(output);
  TensorMatcher({k / 128, tokens, gguf_mma::kTileYK}).with_dtype<int32_t>().with_device(device).verify(quantized_input);
  CHECK_HOST(tokens <= kMaxIndex / row);
  if (tokens == 0) return;

  const auto stream = LaunchKernel::resolve_device(device.unwrap());
  gguf_mma::quantize_mmq_q8_1_d4_cuda<scalar_t>(
      static_cast<const scalar_t*>(input.data_ptr()),
      quantized_input.data_ptr(),
      static_cast<int>(k),
      static_cast<int>(tokens),
      stream);

  constexpr int kSharedBytes = gguf_mma::mmq_dense_shared_words<kQuantType, kTile>() * sizeof(int);
  const bool need_check = row % gguf_mma::kMmqY != 0;
  auto kernel = need_check ? gguf_mma::gguf_mmq_dense_kernel<scalar_t, kQuantType, kTile, true>
                           : gguf_mma::gguf_mmq_dense_kernel<scalar_t, kQuantType, kTile, false>;
  if constexpr (kSharedBytes > 48 * 1024) {
    CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
  }
  const dim3 grid(
      static_cast<unsigned>((tokens + kTile - 1) / kTile),
      static_cast<unsigned>((row + gguf_mma::kMmqY - 1) / gguf_mma::kMmqY),
      1);
  const dim3 block(gguf_mma::kWarpSize, gguf_mma::kNWarps, 1);
  kernel<<<grid, block, kSharedBytes, stream>>>(
      static_cast<const char*>(weight.data_ptr()),
      static_cast<const int*>(quantized_input.data_ptr()),
      static_cast<scalar_t*>(output.data_ptr()),
      static_cast<int>(k),
      static_cast<int>(row),
      static_cast<int>(row_bytes.unwrap()),
      static_cast<int>(tokens));
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
