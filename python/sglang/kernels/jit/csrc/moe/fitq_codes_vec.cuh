// SPDX-License-Identifier: Apache-2.0
//
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 /
// CC-BY-4.0, Copyright 2026 Morrowmake.
//
// Host entries of the vector projections of cold experts in FITQ's codes: a tensor for each code of
// Codes (type numbers of fitq_codes.cuh, or 1020: FITQ 1.0's 2-bit code) and one for each ggml type of Others, in one
// launch (a module a pair of lists). Device code: sgl_kernel/quantization/fitq/fitq_codes_vec.cuh.
#pragma once

#include <sgl_kernel/quantization/gguf/ggml-common.h>
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/quantization/fitq/fitq_codes_vec.cuh>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace sglang {

namespace fitq_codes_vec_detail {

constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();

template <int kType>
using Weight = tvm::ffi::TensorView;
template <int kType>
using First = int64_t;

// What every entry checks: the codes' tensors, the activations, the grid's shape.
template <int... kCodeTypes>
struct Call {
  static constexpr int kCount = sizeof...(kCodeTypes);
  static_assert(kCount > 0, "a launch without a FITQ code has the ggml types' own kernels");
  host::SymbolicDevice device{};
  fitq::CodesVecCall f{};
  fitq::CodesVecTensors<kCount> tensors{};
  dim3 block{1};
  int blocks = 0;  // of the codes' rows
  int shared = 0;

  Call(
      const tvm::ffi::TensorView* weights,
      const int64_t* first,
      const tvm::ffi::TensorView& values,
      const tvm::ffi::TensorView& scale,
      const tvm::ffi::TensorView& sum,
      const tvm::ffi::TensorView& rotated,
      const int64_t matrices,
      const int64_t tokens,
      const int64_t top_k,
      const int64_t split,
      const int64_t warps,
      const int64_t at_once) {
    using namespace host;
    device.set_options<kDLGPU>();
    CHECK_HOST(tokens >= 0 && top_k > 0 && tokens <= kMaxIndex / top_k);
    CHECK_HOST(values.dim() == 2 && weights[0].dim() == 3);
    const int64_t k = values.shape()[1];
    const int64_t rows = weights[0].shape()[1];
    CHECK_HOST(matrices >= 1 && rows > 0 && rows % matrices == 0);
    const int64_t n = rows / matrices;
    CHECK_HOST(n % fitq::kRowBlock == 0 && k > 0 && k % fitq::kStep == 0 && k <= 32768)
        << "FITQ matrices of " << n << " x " << k;
    const int64_t row_bytes[] = {
        fitq::VecCode<kCodeTypes>::layout(static_cast<int>(n), static_cast<int>(k)).bytes / n...};
    int64_t end = 0;
    for (int g = 0; g < kCount; ++g) {
      auto experts = SymbolicSize{"experts"};
      TensorMatcher({experts, rows, row_bytes[g]}).with_dtype<uint8_t>().with_device(device).verify(weights[g]);
      CHECK_HOST(fitq::aligned(weights[g].data_ptr())) << "FITQ experts must start on a 16-byte boundary";
      CHECK_HOST(experts.unwrap() > 0 && first[g] >= end && first[g] <= kMaxIndex - experts.unwrap())
          << "the tensors of FITQ codes hold ascending ranges of experts";
      end = first[g] + experts.unwrap();
      tensors.weight[g] = static_cast<const char*>(weights[g].data_ptr());
      tensors.lo[g] = static_cast<int>(first[g]);
      tensors.end[g] = static_cast<int>(end);
    }
    TensorMatcher({tokens, k}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(values);
    TensorMatcher({tokens}).with_dtype<float>().with_device(device).verify(scale);
    TensorMatcher({tokens}).with_dtype<int32_t>().with_device(device).verify(sum);
    TensorMatcher({tokens * top_k, rows}).with_dtype<float>().with_device(device).verify(rotated);
    CHECK_HOST(tokens * top_k <= kMaxIndex / rows);
    CHECK_HOST(split >= 1 && warps >= split && warps % split == 0 && warps <= 32)
        << "FITQ vector kernel: " << warps << " warps a block, " << split << " a pair of tile rows";
    const int64_t pairs = warps / split;
    CHECK_HOST(fitq::kRowBlock % (32 * pairs) == 0) << "FITQ vector kernel: " << pairs << " pairs of tile rows a block";
    f = {
        static_cast<const uint8_t*>(values.data_ptr()),
        static_cast<const float*>(scale.data_ptr()),
        static_cast<const int32_t*>(sum.data_ptr()),
        static_cast<float*>(rotated.data_ptr()),
        static_cast<int>(rows),
        static_cast<int>(n),
        static_cast<int>(k),
        static_cast<int>(split),
        static_cast<int>(top_k)};
    block = dim3(32, static_cast<unsigned>(warps));
    blocks = static_cast<int>(rows / (32 * pairs));
    shared = static_cast<int>(at_once * warps * 32 * 4);  // `at_once` routes' sums
  }

  // Whether the codes' tensors hold every expert of [from, to).
  bool hold(int64_t from, const int64_t to) const {
    for (int g = 0; g < kCount && from < to; ++g) {
      if (tensors.lo[g] <= from && from < tensors.end[g]) {
        from = tensors.end[g];
      }
    }
    return from >= to;
  }

  // The blocks of a grid line: `others` tensors' rows, `warps` a block, then the codes'.
  unsigned line(const int others) const {
    return (others > 0 ? (f.rows + block.y - 1) / block.y : 0) + static_cast<unsigned>(blocks);
  }
};

// The ggml types' tensors: weights[g] holds the experts from first[g] on.
template <int... kTypes, typename CodesCall>
fitq::OtherWeights<sizeof...(kTypes)> others_of(
    fitq::TypeList<kTypes...>,
    CodesCall& call,
    const tvm::ffi::TensorView* weights,
    const int64_t* first,
    const tvm::ffi::TensorView& quantized,
    const tvm::ffi::TensorView& out,
    const int64_t tokens) {
  using namespace host;
  constexpr int kCount = sizeof...(kTypes);
  fitq::OtherWeights<kCount> o{};
  if constexpr (kCount > 0) {
    using namespace gguf;
    static_assert(
        ((MoeVecFormat<kTypes>::kWords % MoeVecFormat<kTypes>::kVdr == 0 &&
          WARP_SIZE % (MoeVecFormat<kTypes>::kWords / MoeVecFormat<kTypes>::kVdr) == 0) &&
         ...));
    const int64_t k = call.f.k;
    const int64_t row_bytes[] = {vec_row_bytes<MoeVecFormat<kTypes>>(k)...};
    constexpr int kAlignment[] = {std::max({2, MoeVecFormat<kTypes>::kAlignment, MoeVecFormat<kTypes>::kRowMeta})...};
    int64_t end = 0;
    for (int g = 0; g < kCount; ++g) {
      auto experts = SymbolicSize{"experts"};
      TensorMatcher({experts, (int64_t)call.f.rows, row_bytes[g]})
          .with_dtype<uint8_t>()
          .with_device(call.device)
          .ensure_alignment(kAlignment[g])
          .verify(weights[g]);
      CHECK_HOST(row_bytes[g] % kAlignment[g] == 0);
      CHECK_HOST(experts.unwrap() > 0 && first[g] >= end && first[g] <= kMaxIndex - experts.unwrap())
          << "the ggml tensors of a launch hold ascending ranges of experts";
      // between two tensors only the codes' experts: the kernel asks for those first
      CHECK_HOST(g == 0 || call.hold(end, first[g])) << "experts of no tensor between the tensors of a launch";
      o.tensors.weight[g] = weights[g].data_ptr();
      o.tensors.lo[g] = static_cast<int>(first[g]);
      end = first[g] + experts.unwrap();
      for (int c = 0; c < CodesCall::kCount; ++c) {
        CHECK_HOST(end <= call.tensors.lo[c] || first[g] >= call.tensors.end[c]) << "an expert in two tensors";
      }
    }
    o.tensors.end = static_cast<int>(end);
    const int64_t stride = (k + 511) / 512 * 512 / 32 * 9;
    TensorMatcher({tokens, stride}).with_dtype<int32_t>().with_device(call.device).verify(quantized);
    TensorMatcher({tokens * call.f.top_k, (int64_t)call.f.rows})
        .with_dtype<bf16_t>()
        .with_device(call.device)
        .verify(out);
    o.quantized = quantized.data_ptr();
    o.out = static_cast<uint16_t*>(out.data_ptr());
    o.stride = static_cast<int>(stride);
  }
  return o;
}

}  // namespace fitq_codes_vec_detail

template <int kRoutes, typename Codes, typename Others>
struct FitqCodesVec;

/// \brief The projection of the routes of cold experts in the codes kCodeTypes and the ggml types kTypes.
/// \param weights One tensor a code, uint8 [experts, matrices * n, row bytes of the code], with its first
///        expert in first (ascending ranges); values, scale, sum: the rotated 8-bit activations (FitqMoeAct),
///        one for every code. rotated float [tokens * top_k, matrices * n]: the codes' rows, still rotated;
///        only the rows of their routes are written.
/// \param others One packed tensor a ggml type, with its first expert in others_first; quantized: the
///        Q8_1 rows; output bf16 [tokens * top_k, matrices * n]. Not read without types.
/// \param ids, expert_ids, num_post_padded, lanes With kRoutes = 2, 4 or 8 routes of one expert a block of
///        threads: as gguf_moe_vec_multi takes them. With kRoutes = 1: ids int32 [tokens * top_k], negative:
///        not written; the rest is not read.
/// \param split, warps Warps a pair of tile rows of a code, and of a block (its rows for the others).
template <int kRoutes, int... kCodeTypes, int... kTypes>
struct FitqCodesVec<kRoutes, fitq::TypeList<kCodeTypes...>, fitq::TypeList<kTypes...>> {
  using Codes = fitq::TypeList<kCodeTypes...>;
  using Others = fitq::TypeList<kTypes...>;

  static void
  run(fitq_codes_vec_detail::Weight<kCodeTypes>... weights,
      fitq_codes_vec_detail::First<kCodeTypes>... first,
      tvm::ffi::TensorView values,
      tvm::ffi::TensorView scale,
      tvm::ffi::TensorView sum,
      tvm::ffi::TensorView rotated,
      fitq_codes_vec_detail::Weight<kTypes>... others,
      fitq_codes_vec_detail::First<kTypes>... others_first,
      tvm::ffi::TensorView quantized,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView expert_ids,
      tvm::ffi::TensorView num_post_padded,
      int64_t matrices,
      int64_t tokens,
      int64_t top_k,
      int64_t lanes,
      int64_t split,
      int64_t warps) {
    using namespace host;
    const tvm::ffi::TensorView code_views[] = {weights...};
    const int64_t code_first[] = {first...};
    fitq_codes_vec_detail::Call<kCodeTypes...> call(
        code_views,
        code_first,
        values,
        scale,
        sum,
        rotated,
        matrices,
        tokens,
        top_k,
        split,
        warps,
        kRoutes == 1 ? 1 : 2);
    constexpr int kRegisters =
        kRoutes == 1 ? fitq::kCodesVecRegisters : fitq::codes_vec_multi_registers(Others::kCount > 0);
    CHECK_HOST(warps * 32 * kRegisters <= 65536) << "FITQ vector kernel: " << warps << " warps of " << kRegisters
                                                 << " registers a thread exceed a multiprocessor";
    const tvm::ffi::TensorView views[] = {output, others...};
    const int64_t at[] = {0, others_first...};
    const auto o = fitq_codes_vec_detail::others_of(Others{}, call, views + 1, at + 1, quantized, output, tokens);
    if constexpr (kRoutes == 1) {
      TensorMatcher({tokens * top_k}).with_dtype<int32_t>().with_device(call.device).verify(ids);
      CHECK_HOST(tokens * top_k <= 65535) << "FITQ vector routes exceed the CUDA z-grid limit";
      if (tokens == 0) return;
      const auto stream = LaunchKernel::resolve_device(call.device.unwrap());
      const dim3 grid(call.line(Others::kCount), 1, static_cast<unsigned>(tokens * top_k));
      fitq::fitq_codes_vec_kernel<Codes, Others><<<grid, call.block, call.shared, stream>>>(
          call.f, call.tensors, o, static_cast<const int32_t*>(ids.data_ptr()));
    } else {
      auto padded = SymbolicSize{"sorted_capacity"};
      auto blocks = SymbolicSize{"blocks"};
      TensorMatcher({padded}).with_dtype<int32_t>().with_device(call.device).verify(ids);
      TensorMatcher({blocks}).with_dtype<int32_t>().with_device(call.device).verify(expert_ids);
      CHECK_HOST(blocks.unwrap() <= (padded.unwrap() + kRoutes - 1) / kRoutes);
      CHECK_HOST(blocks.unwrap() <= fitq_codes_vec_detail::kMaxIndex && lanes >= 1 && lanes <= 65535);
      TensorMatcher({-1}).with_dtype<int32_t>().with_device(call.device).verify(num_post_padded);
      CHECK_HOST(num_post_padded.numel() >= 1);
      if (tokens == 0 || blocks.unwrap() == 0) return;
      const auto stream = LaunchKernel::resolve_device(call.device.unwrap());
      const dim3 grid(call.line(Others::kCount), static_cast<unsigned>(std::min(lanes, blocks.unwrap())));
      fitq::fitq_codes_vec_multi_kernel<kRoutes, Codes, Others><<<grid, call.block, call.shared, stream>>>(
          call.f,
          call.tensors,
          o,
          static_cast<const int32_t*>(ids.data_ptr()),
          static_cast<const int32_t*>(expert_ids.data_ptr()),
          static_cast<const int32_t*>(num_post_padded.data_ptr()),
          static_cast<int>(tokens * top_k),
          static_cast<int>(blocks.unwrap()));
    }
    CHECK_CUDA(cudaGetLastError());
  }
};

}  // namespace sglang
