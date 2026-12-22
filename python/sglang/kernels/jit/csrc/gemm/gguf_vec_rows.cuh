// SPDX-License-Identifier: MIT
//
// x @ W.T for a dense packed GGUF matrix and a few rows of x, straight from the packed rows:
// the activations are rounded to Q8_1 once, then the weights are read once for every
// rows_per_pass rows of x (vec_rows.cuh). The result of a row is the one the MoE vector kernel
// writes for it (gguf_moe_vec.cuh with the matrix as the only expert).
#pragma once

#include <sgl_kernel/quantization/gguf/ggml-common.h>
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/quantization/gguf/quantize_q8_1.cuh>
#include <sgl_kernel/quantization/gguf/vec_row_layout.cuh>
#include <sgl_kernel/quantization/gguf/vec_rows.cuh>

#include <algorithm>
#include <cstdint>
#include <limits>

// Rows of x one pass over the weights takes at most: one kernel instance a count.
#ifndef GGUF_VEC_ROWS_MAX
#define GGUF_VEC_ROWS_MAX 8
#endif

namespace sglang {
namespace gguf {

template <typename scalar_t, int kQuantType, int kN>
static void vec_rows_launch(
    int rows,
    dim3 grid,
    dim3 threads,
    cudaStream_t stream,
    const void* w,
    const void* q,
    scalar_t* y,
    int k,
    int n,
    int stride) {
  if (rows == kN) {
    // the several-warp form is built for passes of up to kVecRowsMaxWarpedRows rows only
    CHECK_HOST(threads.y == 1 || kN <= kVecRowsMaxWarpedRows)
        << "GGUF dense vector kernel: " << kN << " rows a pass with several warps a row";
    VecRowsFormat<kQuantType>::template launch<scalar_t, kN>(grid, threads, stream, w, q, y, k, n, stride);
    return;
  }
  if constexpr (kN > 1) {
    vec_rows_launch<scalar_t, kQuantType, kN - 1>(rows, grid, threads, stream, w, q, y, k, n, stride);
  }
}

}  // namespace gguf

/// \brief Quantize the rows of `input` to Q8_1 and multiply them with one packed GGUF matrix.
/// \param weight uint8 [rows, row bytes], contiguous, a row starting on the type's alignment.
/// \param output [tokens, rows] in the input's dtype; every element is written.
/// \param quantized_input Private Q8_1 scratch, [tokens, padded / 32 * 9] int32.
/// \param rows_per_pass Rows of input a pass over the weights takes, 1..GGUF_VEC_ROWS_MAX.
/// \param warps_per_row Warps that share one weight row; 1 keeps the MoE vector kernel's sums,
///        0 takes as many as give every thread one step, at most what a CTA holds (what a small
///        matrix needs).
/// \param rows_per_block Weight rows a CTA takes; warps_per_row * rows_per_block <= 8.
template <typename scalar_t, int kQuantType>
void gguf_vec_rows(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView output,
    tvm::ffi::TensorView quantized_input,
    int64_t rows_per_pass,
    int64_t warps_per_row,
    int64_t rows_per_block) {
  using namespace host;
  using Format = gguf::VecRowsFormat<kQuantType>;
  constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();
  CHECK_HOST(rows_per_pass >= 1 && rows_per_pass <= GGUF_VEC_ROWS_MAX);
  CHECK_HOST(warps_per_row >= 0 && rows_per_block >= 1);
  CHECK_HOST(std::max<int64_t>(warps_per_row, 1) * rows_per_block <= gguf::kVecRowsMaxWarps);

  auto device = SymbolicDevice{};
  auto tokens_ = SymbolicSize{"tokens"};
  auto columns = SymbolicSize{"columns"};
  auto rows_ = SymbolicSize{"rows"};
  TensorMatcher({tokens_, columns}).with_dtype<scalar_t>().template with_device<kDLGPU>(device).verify(input);
  const int64_t tokens = tokens_.unwrap();
  const int64_t k = columns.unwrap();
  CHECK_HOST(k > 0 && k <= kMaxIndex - 511 && k % Format::kBlockSize == 0);
  const int64_t packed_columns = gguf::vec_row_bytes<Format>(k);
  constexpr int kWeightAlignment = std::max({2, Format::kAlignment, Format::kRowMeta});
  TensorMatcher({rows_, packed_columns})
      .with_dtype<uint8_t>()
      .with_device(device)
      .ensure_alignment(kWeightAlignment)
      .verify(weight);
  CHECK_HOST(packed_columns % kWeightAlignment == 0);
  const int64_t rows = rows_.unwrap();
  CHECK_HOST(rows > 0 && rows <= kMaxIndex / (k / Format::kBlockSize));
  TensorMatcher({tokens, rows}).with_dtype<scalar_t>().with_device(device).verify(output);
  const int64_t padded = (k + 511) / 512 * 512;
  const int64_t stride = padded / 32 * 9;
  TensorMatcher({tokens, stride}).with_dtype<int32_t>().with_device(device).verify(quantized_input);
  CHECK_HOST(tokens <= kMaxIndex / padded && tokens <= kMaxIndex / rows);
  if (tokens == 0) return;

  const auto stream = LaunchKernel::resolve_device(device.unwrap());
  quantize_row_q8_1_cuda<scalar_t>(
      static_cast<const scalar_t*>(input.data_ptr()),
      quantized_input.data_ptr(),
      static_cast<int>(k),
      static_cast<int>(tokens),
      stream);
  int64_t warps = warps_per_row;
  if (warps == 0) {
    const int64_t row_threads = k / Format::kBlockSize * Format::kThreadsPerBlock;
    warps = std::clamp<int64_t>((row_threads + WARP_SIZE - 1) / WARP_SIZE, 1, gguf::kVecRowsMaxWarps / rows_per_block);
  }
  const dim3 grid(static_cast<unsigned>((rows + rows_per_block - 1) / rows_per_block), 1, 1);
  const dim3 threads(WARP_SIZE, static_cast<unsigned>(warps), static_cast<unsigned>(rows_per_block));
  const auto* q = static_cast<const int32_t*>(quantized_input.data_ptr());
  auto* y = static_cast<scalar_t*>(output.data_ptr());
  // the several-warp form is built for the smaller passes only
  const int64_t pass = warps == 1 ? rows_per_pass : std::min<int64_t>(rows_per_pass, gguf::kVecRowsMaxWarpedRows);
  for (int64_t start = 0; start < tokens; start += pass) {
    const int n = static_cast<int>(std::min(pass, tokens - start));
    gguf::vec_rows_launch<scalar_t, kQuantType, GGUF_VEC_ROWS_MAX>(
        n,
        grid,
        threads,
        stream,
        weight.data_ptr(),
        q + start * stride,
        y + start * rows,
        static_cast<int>(k),
        static_cast<int>(rows),
        static_cast<int>(stride));
  }
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
