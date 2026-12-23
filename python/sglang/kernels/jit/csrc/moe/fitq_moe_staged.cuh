// SPDX-License-Identifier: Apache-2.0
//
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 /
// CC-BY-4.0, Copyright 2026 Morrowmake.
//
// Host entry of the tensor-core projection of a layer whose cold experts are partly in FITQ's 2-bit
// code and partly in the ggml types kTypes, one launch (a module a list of types).
// Device code: sgl_kernel/quantization/fitq/fitq_staged.cuh.
#pragma once

#include <sgl_kernel/quantization/fitq/fitq_staged.cuh>

#include "fitq_moe_mmq.cuh"
#include <cstdint>

namespace sglang {

namespace fitq_staged_detail {

template <int kType>
using Weight = tvm::ffi::TensorView;
template <int kType>
using First = int64_t;

}  // namespace fitq_staged_detail

template <int kWide, int... kTypes>
struct FitqMoeStaged {
  static_assert(sizeof...(kTypes) > 0, "this code alone is fitq_moe_mmq's");

  /// \param weight ... compact As fitq_moe_mmq takes them; sorted_ids, sorted_rows and output serve every type.
  /// \param others One packed tensor per type of kTypes, with its first expert in others_first.
  /// \param input bf16 [tokens, k]: the activations of the others, quantised here into quantized
  ///        int32 [k / 128, tokens, 36]; with `counted` only its first row_count[0] rows.
  static void
  run(tvm::ffi::TensorView weight,
      tvm::ffi::TensorView values,
      tvm::ffi::TensorView scale,
      tvm::ffi::TensorView sum,
      fitq_staged_detail::Weight<kTypes>... others,
      fitq_staged_detail::First<kTypes>... others_first,
      tvm::ffi::TensorView input,
      tvm::ffi::TensorView quantized,
      tvm::ffi::TensorView row_count,
      tvm::ffi::TensorView sorted_ids,
      tvm::ffi::TensorView sorted_rows,
      tvm::ffi::TensorView expert_ids,
      tvm::ffi::TensorView num_post_padded,
      tvm::ffi::TensorView output,
      int64_t matrices,
      int64_t lo,
      int64_t top_k,
      int64_t compact,
      int64_t counted) {
    using namespace host;
    using namespace gguf_mma;
    constexpr int kCount = sizeof...(kTypes);
    constexpr int64_t kMaxIndex = fitq_mmq_detail::kMaxIndex;
    static_assert(mmq_nt_staged_fits<kWide, kTypes...>(), "a type whose staged tiles do not fit one CTA");
    static_assert((!mmq_act_sums<kTypes>::value && ...), "one quantisation for every type: the D4 layout");
    fitq_mmq_detail::Call call(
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
    CHECK_HOST(call.rows % (2 * fitq::kRowBlock) == 0) << "FITQ staged launch: " << call.rows << " rows";
    const int64_t k = call.args.k, tokens = call.tokens;
    const tvm::ffi::TensorView views[] = {others...};
    const int64_t first[] = {others_first...};
    const int64_t row_bytes[] = {mmq_nt_staged_row_bytes<kTypes>(k)...};
    constexpr int kAlignment[] = {MmqTraits<kTypes>::kAlignment...};
    fitq::StagedOthers<kCount> o{};
    int64_t end = 0;
    for (int g = 0; g < kCount; ++g) {
      auto experts = SymbolicSize{"experts"};
      TensorMatcher({experts, call.rows, row_bytes[g]})
          .with_dtype<uint8_t>()
          .with_device(call.device)
          .ensure_alignment(kAlignment[g])
          .verify(views[g]);
      CHECK_HOST(fitq::aligned(views[g].data_ptr())) << "the packed experts must start on a 16-byte boundary";
      CHECK_HOST(row_bytes[g] % kAlignment[g] == 0 && call.rows * row_bytes[g] <= kMaxIndex);
      CHECK_HOST(call.rows * row_bytes[g] % 16 == 0) << "one expert must be a multiple of 16 bytes";
      CHECK_HOST(experts.unwrap() > 0 && first[g] >= end && first[g] <= kMaxIndex - experts.unwrap())
          << "the ggml tensors of a launch hold ascending ranges of experts";
      CHECK_HOST(g == 0 || first[g] == end || (call.args.lo == end && call.args.end == first[g]))
          << "experts of no tensor between the tensors of a launch";
      o.tensors.x[g] = static_cast<const char*>(views[g].data_ptr());
      o.tensors.lo[g] = static_cast<int>(first[g]);
      end = first[g] + experts.unwrap();
      CHECK_HOST(end <= call.args.lo || first[g] >= call.args.end) << "an expert in two tensors";
    }
    o.tensors.end = static_cast<int>(end);
    TensorMatcher({tokens, k}).with_dtype<bf16_t>().with_device(call.device).verify(input);
    TensorMatcher({k / 128, tokens, kTileYK}).with_dtype<int32_t>().with_device(call.device).verify(quantized);
    CHECK_HOST(fitq::aligned(quantized.data_ptr())) << "the activation scratch is read 16 bytes at a time";
    if (counted != 0) {
      TensorMatcher({1}).with_dtype<int32_t>().with_device(call.device).verify(row_count);
    }
    if (tokens == 0 || call.blocks == 0) return;
    o.values = static_cast<const int*>(quantized.data_ptr());
    o.tokens = static_cast<int>(tokens);

    const auto stream = LaunchKernel::resolve_device(call.device.unwrap());
    const auto* x = static_cast<const bf16_t*>(input.data_ptr());
    if (counted != 0) {
      quantize_mmq_q8_1_d4_counted_cuda<bf16_t>(
          x,
          quantized.data_ptr(),
          static_cast<const int32_t*>(row_count.data_ptr()),
          static_cast<int>(k),
          static_cast<int>(tokens),
          stream);
    } else {
      quantize_mmq_q8_1_d4_cuda<bf16_t>(x, quantized.data_ptr(), static_cast<int>(k), static_cast<int>(tokens), stream);
    }
    CHECK_CUDA(cudaGetLastError());
    constexpr int kShared = fitq::staged_shared_bytes<kWide, kTypes...>();
    const auto kernel = fitq::fitq_staged_kernel<kWide, kTypes...>;
    CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kShared));
    const dim3 grid(static_cast<unsigned>(call.blocks), static_cast<unsigned>(call.rows / fitq::kRowBlock));
    const dim3 block(32, kStWarps);
    kernel<<<grid, block, kShared, stream>>>(call.args, o);
    CHECK_CUDA(cudaGetLastError());
  }
};

}  // namespace sglang
