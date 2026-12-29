// SPDX-License-Identifier: Apache-2.0
//
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 /
// CC-BY-4.0, Copyright 2026 Morrowmake.
//
// Host entry of the tensor-core projection of cold experts in FITQ 2.0's codes, alone or beside experts
// of ggml types, one launch (a module a list of types).
// Device code: sgl_kernel/quantization/fitq/fitq_codes_mmq.cuh.
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/quantization/fitq/fitq_codes_mmq.cuh>

#include <cstdint>
#include <limits>

namespace sglang {

namespace fitq_codes_detail {

template <int kType>
using Weight = tvm::ffi::TensorView;
template <int kType>
using First = int64_t;

// The last dimension of a tensor of kType: a packed matrix's bytes a row of k values.
template <int kType>
int64_t row_bytes(const int64_t k) {
  if constexpr (fitq::is_code(kType)) {
    return k / fitq::kStep * 4 * fitq::Code<kType>::kWords + fitq::kCodeSideBytes;
  } else {
    return gguf_mma::mmq_nt_staged_row_bytes<kType>(k);
  }
}

// What a tensor's row stride is a multiple of (a FITQ matrix is read as a whole: only its start counts).
template <int kType>
constexpr int alignment() {
  if constexpr (fitq::is_code(kType)) {
    return 4;
  } else {
    return gguf_mma::MmqTraits<kType>::kAlignment;
  }
}

template <int kWide, int kType>
constexpr bool fits() {
  if constexpr (fitq::is_code(kType)) {
    return true;  // asserted for each group count
  } else {
    return gguf_mma::mmq_nt_staged_fits<kWide, kType>() && !gguf_mma::mmq_act_sums<kType>::value;
  }
}

}  // namespace fitq_codes_detail

/// kWide: routes of an expert a block (16, 32, 64; beside ggml types 32, 64). kHalves: a block's share of
/// the output rows, 1 or 2 times 128 (beside ggml types 2). kTypes: the tensors' types, in their order.
template <int kWide, int kHalves, int... kTypes>
struct FitqCodesMmq {
  /// \param weights uint8 [experts, matrices * n, row bytes], a tensor a type; `first`: the expert its first one is.
  /// \param values, scale, sum The rotated 8-bit activations of the codes; route s reads row s / top_k.
  /// \param input bf16 [tokens, k]: the ggml types' activations, quantised here into quantized int32
  ///        [k / 128, tokens, 36]; with `counted` only its first row_count[0] rows. Not read without them.
  /// \param sorted_ids, expert_ids, num_post_padded The routing of moe_align_block_size in blocks of kWide.
  /// \param sorted_rows int32 as sorted_ids: the output row of a sorted column; not read when `compact` is 0
  ///        (a route's row is then its id).
  /// \param output bf16 [rows, matrices * n]; only the rows of these tensors' routes are written.
  static void
  run(fitq_codes_detail::Weight<kTypes>... weights,
      fitq_codes_detail::First<kTypes>... first,
      tvm::ffi::TensorView values,
      tvm::ffi::TensorView scale,
      tvm::ffi::TensorView sum,
      tvm::ffi::TensorView input,
      tvm::ffi::TensorView quantized,
      tvm::ffi::TensorView row_count,
      tvm::ffi::TensorView sorted_ids,
      tvm::ffi::TensorView sorted_rows,
      tvm::ffi::TensorView expert_ids,
      tvm::ffi::TensorView num_post_padded,
      tvm::ffi::TensorView output,
      int64_t matrices,
      int64_t top_k,
      int64_t compact,
      int64_t counted) {
    using namespace host;
    constexpr int kCount = sizeof...(kTypes);
    constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();
    constexpr bool kOthers = (!fitq::is_code(kTypes) || ...);
    static_assert((fitq::is_code(kTypes) || ...), "without a FITQ code: gguf_moe_mmq_staged's launches");
    static_assert(kHalves == 2 || kHalves == 1);
    static_assert((fitq_codes_detail::fits<kWide, kTypes>() && ...), "a type the staged blocks do not take");

    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    auto count = SymbolicSize{"tokens"};
    auto columns = SymbolicSize{"columns"};
    auto padded = SymbolicSize{"sorted_capacity"};
    auto used = SymbolicSize{"blocks"};
    auto out_rows = SymbolicSize{"output_rows"};
    TensorMatcher({count, columns}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(values);
    const int64_t k = columns.unwrap(), tokens = count.unwrap();
    const tvm::ffi::TensorView views[] = {weights...};
    const int64_t firsts[] = {first...};
    const int64_t bytes[] = {fitq_codes_detail::row_bytes<kTypes>(k)...};
    constexpr int kAlignments[] = {fitq_codes_detail::alignment<kTypes>()...};
    const int64_t rows = views[0].shape()[1];
    CHECK_HOST(matrices >= 1 && rows > 0 && rows % matrices == 0);
    const int64_t n = rows / matrices;
    CHECK_HOST(
        n % fitq::kRowBlock == 0 && rows % (kHalves * fitq::kRowBlock) == 0 && k > 0 && k % fitq::kStep == 0 &&
        k <= 32768)
        << "FITQ matrices of " << n << " x " << k;
    fitq::CodesArgs<kCount> p{};
    int64_t end = 0;
    for (int g = 0; g < kCount; ++g) {
      auto experts = SymbolicSize{"experts"};
      TensorMatcher({experts, rows, bytes[g]})
          .with_dtype<uint8_t>()
          .with_device(device)
          .ensure_alignment(kAlignments[g])
          .verify(views[g]);
      CHECK_HOST(fitq::aligned(views[g].data_ptr())) << "packed experts must start on a 16-byte boundary";
      CHECK_HOST(rows * bytes[g] <= kMaxIndex && rows * bytes[g] % 16 == 0)
          << "one expert must be a multiple of 16 bytes";
      CHECK_HOST(experts.unwrap() > 0 && firsts[g] >= end && firsts[g] <= kMaxIndex - experts.unwrap())
          << "the tensors of a launch hold ascending ranges of experts";
      end = firsts[g] + experts.unwrap();
      p.x[g] = static_cast<const char*>(views[g].data_ptr());
      p.lo[g] = static_cast<int>(firsts[g]);
      p.end[g] = static_cast<int>(end);
    }
    TensorMatcher({tokens}).with_dtype<float>().with_device(device).verify(scale);
    TensorMatcher({tokens}).with_dtype<int32_t>().with_device(device).verify(sum);
    TensorMatcher({padded}).with_dtype<int32_t>().with_device(device).verify(sorted_ids);
    if (compact != 0) {
      TensorMatcher({padded}).with_dtype<int32_t>().with_device(device).verify(sorted_rows);
    }
    TensorMatcher({used}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
    const int64_t blocks = used.unwrap();
    CHECK_HOST(blocks <= (padded.unwrap() + kWide - 1) / kWide);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(num_post_padded);
    CHECK_HOST(num_post_padded.numel() >= 1);
    TensorMatcher({out_rows, rows}).with_dtype<bf16_t>().with_device(device).ensure_alignment(4).verify(output);
    CHECK_HOST(top_k > 0 && tokens <= kMaxIndex / top_k && out_rows.unwrap() <= kMaxIndex / rows);
    CHECK_HOST(compact != 0 || out_rows.unwrap() == tokens * top_k);
    if constexpr (kOthers) {
      TensorMatcher({tokens, k}).with_dtype<bf16_t>().with_device(device).verify(input);
      TensorMatcher({k / 128, tokens, gguf_mma::kTileYK}).with_dtype<int32_t>().with_device(device).verify(quantized);
      CHECK_HOST(fitq::aligned(quantized.data_ptr())) << "the activation scratch is read 16 bytes at a time";
      if (counted != 0) {
        TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(row_count);
      }
    }
    if (tokens == 0 || blocks == 0) return;
    p.values = static_cast<const uint8_t*>(values.data_ptr());
    p.scale = static_cast<const float*>(scale.data_ptr());
    p.sum = static_cast<const int32_t*>(sum.data_ptr());
    p.others = kOthers ? static_cast<const int*>(quantized.data_ptr()) : nullptr;
    p.sorted_ids = static_cast<const int32_t*>(sorted_ids.data_ptr());
    p.sorted_rows = compact != 0 ? static_cast<const int32_t*>(sorted_rows.data_ptr()) : nullptr;
    p.expert_ids = static_cast<const int32_t*>(expert_ids.data_ptr());
    p.num_post_padded = static_cast<const int32_t*>(num_post_padded.data_ptr());
    p.out = static_cast<uint16_t*>(output.data_ptr());
    p.n = static_cast<int>(n);
    p.k = static_cast<int>(k);
    p.matrices = static_cast<int>(matrices);
    p.top_k = static_cast<int>(top_k);
    p.tokens = static_cast<int>(tokens);
    p.numel = static_cast<int>(tokens * top_k);

    const auto stream = LaunchKernel::resolve_device(device.unwrap());
    if constexpr (kOthers) {
      const auto* x = static_cast<const bf16_t*>(input.data_ptr());
      if (counted != 0) {
        gguf_mma::quantize_mmq_q8_1_d4_counted_cuda<bf16_t>(
            x, quantized.data_ptr(), static_cast<const int32_t*>(row_count.data_ptr()), p.k, p.tokens, stream);
      } else {
        gguf_mma::quantize_mmq_q8_1_d4_cuda<bf16_t>(x, quantized.data_ptr(), p.k, p.tokens, stream);
      }
      CHECK_CUDA(cudaGetLastError());
    }
    constexpr int kShared = fitq::codes_shared_bytes<kWide, kHalves, kTypes...>();
    const auto kernel = fitq::fitq_codes_mmq_kernel<kWide, kHalves, kTypes...>;
    CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kShared));
    const int64_t lines = rows / (kOthers ? fitq::kRowBlock : kHalves * fitq::kRowBlock);
    const dim3 grid(static_cast<unsigned>(lines), static_cast<unsigned>(blocks));
    const dim3 block(32, kHalves * fitq::kMmqWarps);
    kernel<<<grid, block, kShared, stream>>>(p);
    CHECK_CUDA(cudaGetLastError());
  }
};

}  // namespace sglang
