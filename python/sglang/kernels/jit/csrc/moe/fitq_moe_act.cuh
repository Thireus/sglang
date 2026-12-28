// SPDX-License-Identifier: Apache-2.0
//
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 /
// CC-BY-4.0, Copyright 2026 Morrowmake.
//
// Host entries of the activation launches of the cold experts in FITQ's 2-bit code.
// Device code: fitq_moe_act_rows.cuh. Built with silu_and_mul_clamp's fast-math
// flags, as gguf_moe_cold_swiglu_q8 is (the SwiGLU must round alike); everything else that rounds asks
// for its operation by intrinsic.
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include "fitq_moe_act_rows.cuh"
#include <algorithm>
#include <cstdint>
#include <limits>

namespace sglang {

namespace fitq_act_detail {

constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();

inline fitq::ActRows rows_of(
    const tvm::ffi::TensorView& values,
    const tvm::ffi::TensorView& scale,
    const tvm::ffi::TensorView& sum,
    host::SymbolicDevice& device,
    const int64_t rows,
    const int64_t k) {
  using namespace host;
  TensorMatcher({rows, k}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(values);
  TensorMatcher({rows}).with_dtype<float>().with_device(device).verify(scale);
  TensorMatcher({rows}).with_dtype<int32_t>().with_device(device).verify(sum);
  return {
      static_cast<uint8_t*>(values.data_ptr()),
      static_cast<float*>(scale.data_ptr()),
      static_cast<int32_t*>(sum.data_ptr())};
}

// The packed experts [experts, matrices * n, k / 4 + 8]; returns their number.
inline int64_t check_weight(
    const tvm::ffi::TensorView& weight,
    host::SymbolicDevice& device,
    const int64_t matrices,
    const int64_t n,
    const int64_t k) {
  using namespace host;
  auto experts = SymbolicSize{"experts"};
  CHECK_HOST(n > 0 && n % fitq::kRowBlock == 0 && k > 0 && k % fitq::kStep == 0)
      << "FITQ matrices of " << n << " x " << k;
  TensorMatcher({experts, matrices * n, k / 4 + 8}).with_dtype<uint8_t>().with_device(device).verify(weight);
  CHECK_HOST(fitq::aligned(weight.data_ptr())) << "FITQ experts must start on a 16-byte boundary";
  return experts.unwrap();
}

template <typename Fn>
void with_block(const int64_t k, const Fn& run) {
  switch (fitq::input_block(static_cast<int>(k))) {
    case 256:
      return run.template operator()<256>();
    case 512:
      return run.template operator()<512>();
    case 1024:
      return run.template operator()<1024>();
    default:
      CHECK_HOST(false) << "FITQ kernels: " << k << " columns need input blocks of 256, 512 or 1,024 values";
  }
}

template <typename Kernel>
void shared_limit(Kernel kernel, const int bytes) {
  CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
}

}  // namespace fitq_act_detail

struct FitqMoeAct {
  /// \brief The rotated 8-bit rows of `input` for the gate/up matrices of `weight`, and its Q8_1 rows.
  /// \param input bf16 [tokens, k].
  /// \param weight uint8 [experts, 2 * n, k / 4 + 8]: the first matrix gives the in signs (every gate and
  ///        up matrix of a layer has the same; the loader checks it).
  /// \param ids int32 [tokens, top_k] (`with_ids`): the cold routes; a row that no route of this code's experts,
  ///        from `expert_lo` on, reads is not rotated, one that no other cold route reads has no Q8_1 row.
  /// \param quantized int32 [tokens, padded k / 32 * 9] when `with_q8`, else any int32 tensor.
  static void input_rows(
      tvm::ffi::TensorView input,
      tvm::ffi::TensorView weight,
      tvm::ffi::TensorView values,
      tvm::ffi::TensorView scale,
      tvm::ffi::TensorView sum,
      tvm::ffi::TensorView quantized,
      tvm::ffi::TensorView ids,
      int64_t matrices,
      int64_t expert_lo,
      int64_t with_ids,
      int64_t with_q8) {
    using namespace host;
    auto device = SymbolicDevice{};
    auto tokens = SymbolicSize{"tokens"};
    auto columns = SymbolicSize{"columns"};
    TensorMatcher({tokens, columns})
        .with_dtype<bf16_t>()
        .template with_device<kDLGPU>(device)
        .ensure_alignment(16)
        .verify(input);
    const int64_t k = columns.unwrap(), rows = tokens.unwrap();
    CHECK_HOST(matrices >= 1 && weight.shape()[1] % matrices == 0);
    const int64_t n = weight.shape()[1] / matrices;
    const int64_t experts = fitq_act_detail::check_weight(weight, device, matrices, n, k);
    CHECK_HOST(experts > 0 && expert_lo >= 0 && expert_lo + experts <= fitq_act_detail::kMaxIndex);
    int64_t top_k = 0;
    if (with_ids != 0) {
      auto slots = SymbolicSize{"top_k"};
      TensorMatcher({tokens, slots}).with_dtype<int32_t>().with_device(device).verify(ids);
      top_k = slots.unwrap();
    }
    CHECK_HOST(k <= 32768 && rows <= fitq_act_detail::kMaxIndex) << "FITQ activations of " << k << " columns";
    const auto out = fitq_act_detail::rows_of(values, scale, sum, device, rows, k);
    const int64_t stride = (k + 511) / 512 * 512 / 32 * 9;
    if (with_q8 != 0) {
      TensorMatcher({tokens, stride}).with_dtype<int32_t>().with_device(device).verify(quantized);
    }
    if (rows == 0) return;
    const auto stream = LaunchKernel::resolve_device(device.unwrap());
    const int warps = static_cast<int>((k / 32 + 31) / 32);
    const int bytes = static_cast<int>(k * 4 + warps * 8);
    const dim3 grid(static_cast<unsigned>(rows), with_q8 != 0 ? 2 : 1);
    const dim3 block(32, warps);
    fitq_act_detail::with_block(k, [&]<int kBlock>() {
      fitq::fitq_input_rows<kBlock><<<grid, block, bytes, stream>>>(
          static_cast<const uint16_t*>(input.data_ptr()),
          static_cast<const char*>(weight.data_ptr()),
          with_ids != 0 ? static_cast<const int32_t*>(ids.data_ptr()) : nullptr,
          fitq::ExpertRange{static_cast<int>(expert_lo), static_cast<int>(expert_lo + experts)},
          out,
          static_cast<int32_t*>(quantized.data_ptr()),
          static_cast<int>(top_k),
          static_cast<int>(k),
          static_cast<int>(n),
          static_cast<int>(stride));
      CHECK_CUDA(cudaGetLastError());
    });
  }

  /// \brief A decode call's SwiGLU: the down projection's rows of the cold routes.
  /// \param rotated float [routes, 2 * dim]: the gate/up rows of the routes of this code's experts.
  /// \param h bf16 [routes, 2 * dim]: those of the other cold routes (when `with_q8`, else any bf16).
  /// \param ids int32 [routes]; `expert_lo`: the first expert of w13 and w2 among them.
  static void swiglu_routes(
      tvm::ffi::TensorView rotated,
      tvm::ffi::TensorView h,
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView w13,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView values,
      tvm::ffi::TensorView scale,
      tvm::ffi::TensorView sum,
      tvm::ffi::TensorView quantized,
      int64_t expert_lo,
      double limit,
      int64_t with_q8) {
    using namespace host;
    auto device = SymbolicDevice{};
    auto routes = SymbolicSize{"routes"};
    auto pair = SymbolicSize{"gate_up_dim"};
    TensorMatcher({routes, pair}).with_dtype<float>().template with_device<kDLGPU>(device).verify(rotated);
    const int64_t rows = routes.unwrap(), dim = pair.unwrap() / 2, hidden = w2.shape()[1];
    CHECK_HOST(pair.unwrap() % 2 == 0);
    const int64_t experts = fitq_act_detail::check_weight(w13, device, 2, dim, hidden);
    CHECK_HOST(experts == fitq_act_detail::check_weight(w2, device, 1, hidden, dim) && experts > 0);
    CHECK_HOST(expert_lo >= 0 && expert_lo + experts <= fitq_act_detail::kMaxIndex);
    TensorMatcher({routes}).with_dtype<int32_t>().with_device(device).verify(ids);
    CHECK_HOST(dim <= 4096 && dim % 256 == 0 && rows <= fitq_act_detail::kMaxIndex) << "FITQ SwiGLU of " << dim;
    const auto out = fitq_act_detail::rows_of(values, scale, sum, device, rows, dim);
    const int64_t stride = (dim + 511) / 512 * 512 / 32 * 9;
    if (with_q8 != 0) {
      TensorMatcher({routes, pair}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(h);
      TensorMatcher({routes, stride}).with_dtype<int32_t>().with_device(device).verify(quantized);
    }
    if (rows == 0) return;
    const auto stream = LaunchKernel::resolve_device(device.unwrap());
    const fitq::SwigluWeights weights{
        static_cast<const char*>(w13.data_ptr()),
        static_cast<const char*>(w2.data_ptr()),
        {static_cast<int>(expert_lo), static_cast<int>(expert_lo + experts)},
        static_cast<int>(hidden)};
    const int warps = static_cast<int>(dim / 128);
    const int bytes = static_cast<int>(dim * 4 + warps * 8);
    const dim3 grid(static_cast<unsigned>(std::min<int64_t>(rows, fitq::kSwigluMaxGrid)));
    const dim3 block(32, warps);
    fitq_act_detail::with_block(dim, [&]<int kBlock>() {
      const auto launch = [&](auto kernel) {
        kernel<<<grid, block, bytes, stream>>>(
            static_cast<const float*>(rotated.data_ptr()),
            static_cast<const uint16_t*>(h.data_ptr()),
            static_cast<const int32_t*>(ids.data_ptr()),
            weights,
            out,
            static_cast<int32_t*>(quantized.data_ptr()),
            static_cast<int>(rows),
            static_cast<int>(dim),
            static_cast<int>(stride),
            static_cast<float>(limit));
        CHECK_CUDA(cudaGetLastError());
      };
      if (with_q8 != 0) {
        launch(fitq::fitq_swiglu_routes<kBlock, true>);
      } else {
        launch(fitq::fitq_swiglu_routes<kBlock, false>);
      }
    });
  }

  /// \brief The down projection's rows of this code's routes from bf16 gate/up rows.
  /// \param h bf16 [bound, 2 * dim]; route r's row is rows[r] (compact) or r (`dense`: rows is not read).
  static void swiglu_rows(
      tvm::ffi::TensorView h,
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView rows,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView values,
      tvm::ffi::TensorView scale,
      tvm::ffi::TensorView sum,
      int64_t expert_lo,
      double limit,
      int64_t dense) {
    using namespace host;
    auto device = SymbolicDevice{};
    auto bound = SymbolicSize{"rows"};
    auto pair = SymbolicSize{"gate_up_dim"};
    auto routes = SymbolicSize{"routes"};
    TensorMatcher({bound, pair}).with_dtype<bf16_t>().template with_device<kDLGPU>(device).verify(h);
    TensorMatcher({routes}).with_dtype<int32_t>().with_device(device).verify(ids);
    TensorMatcher({routes}).with_dtype<int32_t>().with_device(device).verify(rows);
    const int64_t dim = pair.unwrap() / 2, hidden = w2.shape()[1];
    CHECK_HOST(pair.unwrap() % 2 == 0 && dim <= 4096 && dim % 256 == 0) << "FITQ SwiGLU of " << dim;
    CHECK_HOST(routes.unwrap() <= bound.unwrap() && bound.unwrap() <= fitq_act_detail::kMaxIndex);
    const int64_t experts = fitq_act_detail::check_weight(w2, device, 1, hidden, dim);
    CHECK_HOST(experts > 0 && expert_lo >= 0 && expert_lo + experts <= fitq_act_detail::kMaxIndex);
    const auto out = fitq_act_detail::rows_of(values, scale, sum, device, bound.unwrap(), dim);
    if (routes.unwrap() == 0) return;
    const auto stream = LaunchKernel::resolve_device(device.unwrap());
    const int warps = static_cast<int>(dim / 128);
    const int bytes = static_cast<int>(dim * 4 + warps * 8);
    const dim3 grid(static_cast<unsigned>(std::min<int64_t>(routes.unwrap(), fitq::kSwigluMaxGrid)));
    const dim3 block(32, warps);
    fitq_act_detail::with_block(dim, [&]<int kBlock>() {
      fitq::fitq_swiglu_rows<kBlock><<<grid, block, bytes, stream>>>(
          static_cast<const uint16_t*>(h.data_ptr()),
          static_cast<const int32_t*>(ids.data_ptr()),
          dense != 0 ? nullptr : static_cast<const int32_t*>(rows.data_ptr()),
          static_cast<const char*>(w2.data_ptr()),
          fitq::ExpertRange{static_cast<int>(expert_lo), static_cast<int>(expert_lo + experts)},
          out,
          static_cast<int>(routes.unwrap()),
          static_cast<int>(hidden),
          static_cast<int>(dim),
          static_cast<float>(limit));
      CHECK_CUDA(cudaGetLastError());
    });
  }
};

}  // namespace sglang
