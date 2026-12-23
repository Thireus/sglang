// SPDX-License-Identifier: Apache-2.0
//
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 /
// CC-BY-4.0, Copyright 2026 Morrowmake.
//
// Host entry of the tensor-core projection of cold experts in FITQ's 2-bit code.
// Device code: sgl_kernel/quantization/fitq/fitq_mmq.cuh.
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/quantization/fitq/fitq_mmq.cuh>

#include <cstdint>
#include <limits>

namespace sglang {

namespace fitq_mmq_detail {

constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();

// The checks and the arguments that the launch of this code alone and the one beside other types share.
struct Call {
  host::SymbolicDevice device{};
  fitq::MmqArgs args{};
  int64_t rows = 0, blocks = 0, tokens = 0;

  Call(
      const tvm::ffi::TensorView& weight,
      const tvm::ffi::TensorView& values,
      const tvm::ffi::TensorView& scale,
      const tvm::ffi::TensorView& sum,
      const tvm::ffi::TensorView& sorted_ids,
      const tvm::ffi::TensorView& sorted_rows,
      const tvm::ffi::TensorView& expert_ids,
      const tvm::ffi::TensorView& num_post_padded,
      const tvm::ffi::TensorView& output,
      const int64_t matrices,
      const int64_t lo,
      const int64_t top_k,
      const int64_t compact,
      const int64_t wide) {
    using namespace host;
    device.set_options<kDLGPU>();
    auto count = SymbolicSize{"tokens"};
    auto columns = SymbolicSize{"columns"};
    auto experts = SymbolicSize{"experts"};
    auto padded = SymbolicSize{"sorted_capacity"};
    auto used = SymbolicSize{"blocks"};
    auto out_rows = SymbolicSize{"output_rows"};
    TensorMatcher({count, columns}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(values);
    const int64_t k = columns.unwrap();
    tokens = count.unwrap();
    rows = weight.shape()[1];
    CHECK_HOST(matrices >= 1 && rows > 0 && rows % matrices == 0);
    const int64_t n = rows / matrices;
    CHECK_HOST(n % fitq::kRowBlock == 0 && k > 0 && k % fitq::kStep == 0 && k <= 32768)
        << "FITQ matrices of " << n << " x " << k;
    TensorMatcher({experts, rows, k / 4 + 8}).with_dtype<uint8_t>().with_device(device).verify(weight);
    CHECK_HOST(fitq::aligned(weight.data_ptr())) << "FITQ experts must start on a 16-byte boundary";
    TensorMatcher({tokens}).with_dtype<float>().with_device(device).verify(scale);
    TensorMatcher({tokens}).with_dtype<int32_t>().with_device(device).verify(sum);
    TensorMatcher({padded}).with_dtype<int32_t>().with_device(device).verify(sorted_ids);
    if (compact != 0) {
      TensorMatcher({padded}).with_dtype<int32_t>().with_device(device).verify(sorted_rows);
    }
    TensorMatcher({used}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
    blocks = used.unwrap();
    CHECK_HOST(blocks <= (padded.unwrap() + wide - 1) / wide);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(num_post_padded);
    CHECK_HOST(num_post_padded.numel() >= 1);
    TensorMatcher({out_rows, rows}).with_dtype<bf16_t>().with_device(device).ensure_alignment(4).verify(output);
    CHECK_HOST(top_k > 0 && tokens <= kMaxIndex / top_k && out_rows.unwrap() <= kMaxIndex / rows);
    CHECK_HOST(compact != 0 || out_rows.unwrap() == tokens * top_k);
    CHECK_HOST(experts.unwrap() > 0 && lo >= 0 && lo + experts.unwrap() <= kMaxIndex);
    args = {
        static_cast<const char*>(weight.data_ptr()),
        static_cast<const uint8_t*>(values.data_ptr()),
        static_cast<const float*>(scale.data_ptr()),
        static_cast<const int32_t*>(sum.data_ptr()),
        static_cast<const int32_t*>(sorted_ids.data_ptr()),
        compact != 0 ? static_cast<const int32_t*>(sorted_rows.data_ptr()) : nullptr,
        static_cast<const int32_t*>(expert_ids.data_ptr()),
        static_cast<const int32_t*>(num_post_padded.data_ptr()),
        static_cast<uint16_t*>(output.data_ptr()),
        static_cast<int>(lo),
        static_cast<int>(lo + experts.unwrap()),
        static_cast<int>(n),
        static_cast<int>(k),
        static_cast<int>(matrices),
        static_cast<int>(top_k),
        static_cast<int>(tokens * top_k)};
  }
};

}  // namespace fitq_mmq_detail

/// \param weight uint8 [experts, matrices * n, k / 4 + 8]: the experts from `lo` on.
/// \param values, scale, sum The rotated 8-bit activations (FitqMoeAct); route s reads row s / top_k.
/// \param sorted_ids, expert_ids, num_post_padded The routing of moe_align_block_size in blocks of kWide.
/// \param sorted_rows int32 as sorted_ids: the output row of a sorted column; not read when `compact` is 0
///        (a route's row is then its id).
/// \param output bf16 [rows, matrices * n]; only the rows of these routes are written.
template <int kWide>
void fitq_moe_mmq(
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView values,
    tvm::ffi::TensorView scale,
    tvm::ffi::TensorView sum,
    tvm::ffi::TensorView sorted_ids,
    tvm::ffi::TensorView sorted_rows,
    tvm::ffi::TensorView expert_ids,
    tvm::ffi::TensorView num_post_padded,
    tvm::ffi::TensorView output,
    int64_t matrices,
    int64_t lo,
    int64_t top_k,
    int64_t compact) {
  using namespace host;
  const fitq_mmq_detail::Call call(
      weight,
      values,
      scale,
      sum,
      sorted_ids,
      sorted_rows,
      expert_ids,
      num_post_padded,
      output,
      matrices,
      lo,
      top_k,
      compact,
      kWide);
  if (call.tokens == 0 || call.blocks == 0) return;
  const auto stream = LaunchKernel::resolve_device(call.device.unwrap());
  constexpr int kShared = fitq::mmq_shared_bytes<kWide, 1>();
  const auto kernel = fitq::fitq_mmq_kernel<kWide>;
  CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kShared));
  const dim3 grid(static_cast<unsigned>(call.blocks), static_cast<unsigned>(call.rows / fitq::kRowBlock));
  const dim3 block(32, fitq::kMmqWarps);
  kernel<<<grid, block, kShared, stream>>>(call.args);
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
