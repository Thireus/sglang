// SPDX-License-Identifier: MIT
//
// Host entry of the down projection of a GGUF MoE layer's vector path with the route weights and the
// sum over top-k in one launch (sgl_kernel/quantization/gguf/moe_vec_down_sum.cuh). JIT-only.
#pragma once

#include <sgl_kernel/quantization/gguf/ggml-common.h>
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/quantization/gguf/moe_vec_down_sum.cuh>
#include <sgl_kernel/quantization/gguf/moe_vec_grid.cuh>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace sglang {

/// \brief output[token] = the sum over the token's active routes of weight * (expert's rows x hidden row).
/// \param quantized int32 [tokens * kTopK, padded M / 32 * 9]: the Q8_1 rows of the routes' hidden rows of M
///        values; the row of an inactive route is not read.
/// \param weight Packed experts [E, K, row bytes of M values].
/// \param ids int32 [tokens, kTopK]: the expert of each route, negative = inactive.
/// \param route_weights fp32 [tokens, kTopK].
/// \param output [tokens, K]; every row is written (zeros for a token with no active route).
/// \param columns M.
/// \param ctas The most CTAs of the grid (0: moe_vec_grid's).
template <typename scalar_t, int kQuantType, int kRows, int kTopK>
void gguf_moe_vec_down_sum(
    tvm::ffi::TensorView quantized,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView route_weights,
    tvm::ffi::TensorView output,
    int64_t columns,
    int64_t ctas) {
  using namespace host;
  using Format = gguf::MoeVecFormat<kQuantType>;
  static_assert(sizeof(scalar_t) == 2, "bf16 / fp16");
  static_assert(kTopK >= 1 && kTopK <= 32 && kRows >= 1 && kRows <= 32, "a warp a route, a thread a row");
  constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();
  CHECK_HOST(columns > 0 && columns <= kMaxIndex - 511 && columns % Format::kBlockSize == 0);
  CHECK_HOST(ctas >= 0 && ctas <= kMaxIndex);

  auto device = SymbolicDevice{};
  auto tokens = SymbolicSize{"tokens"};
  auto experts = SymbolicSize{"experts"};
  auto rows = SymbolicSize{"K"};
  auto routes = SymbolicSize{"routes"};
  const int64_t packed_columns = Format::kRowMeta + columns / Format::kBlockSize * Format::kBlockBytes;
  constexpr int kWeightAlignment = std::max({2, Format::kAlignment, Format::kRowMeta});
  const int64_t q_blocks = (columns + 511) / 512 * 512 / QK8_1;
  TensorMatcher({tokens, rows}).with_dtype<scalar_t>().template with_device<kDLGPU>(device).verify(output);
  TensorMatcher({experts, rows, packed_columns})
      .with_dtype<uint8_t>()
      .with_device(device)
      .ensure_alignment(kWeightAlignment)
      .verify(weight);
  CHECK_HOST(packed_columns % kWeightAlignment == 0);
  TensorMatcher({tokens, kTopK}).with_dtype<int32_t>().with_device(device).verify(ids);
  TensorMatcher({tokens, kTopK}).with_dtype<float>().with_device(device).verify(route_weights);
  TensorMatcher({routes, q_blocks * 9}).with_dtype<int32_t>().with_device(device).verify(quantized);
  const int64_t t = tokens.unwrap(), k = rows.unwrap();
  CHECK_HOST(routes.unwrap() == t * kTopK);
  CHECK_HOST(k > 0 && k % kRows == 0) << "an expert's rows must be whole groups of " << kRows;
  CHECK_HOST(experts.unwrap() > 0 && experts.unwrap() <= kMaxIndex / k);
  CHECK_HOST(t <= kMaxIndex / kTopK && t <= kMaxIndex / k);
  if (t == 0) return;

  const int64_t jobs = k / kRows * t;
  const int64_t grid = gguf::moe_vec_grid(jobs, WARP_SIZE * kTopK, ctas, device.unwrap().device_id);
  LaunchKernel(static_cast<unsigned>(grid), dim3(WARP_SIZE, kTopK, 1), device.unwrap())(
      gguf::moe_vec_down_sum<scalar_t, kQuantType, kRows, kTopK>,
      static_cast<const char*>(weight.data_ptr()),
      static_cast<const block_q8_1*>(quantized.data_ptr()),
      static_cast<scalar_t*>(output.data_ptr()),
      static_cast<const int32_t*>(ids.data_ptr()),
      static_cast<const float*>(route_weights.data_ptr()),
      static_cast<int>(columns),
      static_cast<int>(k),
      static_cast<int>(q_blocks),
      static_cast<int>(jobs));
}

}  // namespace sglang
