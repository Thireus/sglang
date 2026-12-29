// SPDX-License-Identifier: Apache-2.0
//
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 /
// CC-BY-4.0, Copyright 2026 Morrowmake (the output rotation).
//
// The end of a decode call of a layer with cold experts in any number of FITQ's codes, a group a code
// (fitq_codes_groups.cuh): fitq_moe_sum.cuh's two kernels for a list of groups, with their arithmetic
// and their order.
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/quantization/fitq/fitq_codes_groups.cuh>

#include <algorithm>
#include <cstdint>

namespace sglang {
namespace fitq {

constexpr int kCodesSumWarps = 4;

// out += the weighted sum over top-k of a token's cold routes. grid (tokens, hidden / 512 rounded up),
// block (32, kCodesSumWarps): a warp has 128 neighbouring columns.
template <int kTopK, bool kOthers, typename weight_t, int kCount>
__global__ void fitq_codes_fold_kernel(
    const float* __restrict__ rotated,
    const uint16_t* __restrict__ y,
    const weight_t* __restrict__ weights,
    const int32_t* __restrict__ ids,
    const SignGroups<kCount> groups,
    const int hidden,
    uint16_t* __restrict__ out) {
  const int64_t token = blockIdx.x;
  const int block = blockIdx.y * kCodesSumWarps + threadIdx.y;
  const int lane = threadIdx.x;
  if (block >= hidden / 128) {
    return;
  }
  float acc[4][4];
#pragma unroll
  for (int a = 0; a < 4; ++a) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[a][i] = 0.0f;
    }
  }
#pragma unroll
  for (int slot = 0; slot < kTopK; ++slot) {
    const int64_t route = token * kTopK + slot;
    const int expert = ids[route];
    if (expert < 0) {
      continue;
    }
    const int at = groups.find(expert);
    float v[4];
    if (at >= 0) {
      const SignGroup& g = groups.g[at];
      const uint4 signs = ((const uint4*)(g.w2 + (int64_t)(expert - g.lo) * g.bytes2 + g.out_signs2))[block];
      unrotate_block128(v, rotated + route * hidden + 128 * block, signs, lane);
    } else if constexpr (kOthers) {
      const uint16_t* from = y + route * hidden + 128 * block + lane;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = bf16_value(from[32 * i]);
      }
    } else {
      continue;
    }
    float weight;
    if constexpr (sizeof(weight_t) == 2) {
      weight = bf16_value(weights[route]);  // bf16 bits
    } else {
      weight = weights[route];
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[slot & 3][i] = __fadd_rn(acc[slot & 3][i], bf16_value(bf16_bits(__fmul_rn(v[i], weight))));
    }
  }
  uint16_t* to = out + token * hidden + 128 * block + lane;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float sum = __fadd_rn(__fadd_rn(__fadd_rn(acc[0][i], acc[1][i]), acc[2][i]), acc[3][i]);
    to[32 * i] = (uint16_t)bf16_bits(__fadd_rn(bf16_value(to[32 * i]), bf16_value(bf16_bits(sum))));
  }
}

// The rotated rows of the gate/up (kMatrices = 2) or down (1) projection back as bf16 rows. grid
// (min(routes, 65535), rows / 512 rounded up), block (32, kCodesSumWarps). n: a matrix's rows.
template <int kMatrices, int kCount>
__global__ void fitq_codes_rows_kernel(
    const float* __restrict__ rotated,
    const int32_t* __restrict__ ids,
    const SignGroups<kCount> groups,
    const int n,
    uint16_t* __restrict__ out,
    const int routes) {
  const int block = blockIdx.y * kCodesSumWarps + threadIdx.y;
  const int width = n * kMatrices;
  if (block >= width / 128) {
    return;
  }
  const int matrix = 128 * block / n;
  for (int64_t route = blockIdx.x; route < routes; route += gridDim.x) {
    const int expert = ids[route];
    const int at = groups.find(expert);
    if (at < 0) {
      continue;
    }
    const SignGroup& g = groups.g[at];
    const int64_t local = expert - g.lo;
    const char* x = kMatrices == 2 ? g.w13 + (2 * local + matrix) * g.bytes13 + g.out_signs13
                                   : g.w2 + local * g.bytes2 + g.out_signs2;
    const uint4 signs = ((const uint4*)x)[block - matrix * (n / 128)];
    float v[4];
    unrotate_block128(v, rotated + route * width + 128 * block, signs, threadIdx.x);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      out[route * width + 128 * block + 32 * i + threadIdx.x] = (uint16_t)bf16_bits(v[i]);
    }
  }
}

}  // namespace fitq

/// The launches after a decode call's projections, for kGroup... = 0, 1, ... groups. The groups come first
/// in every entry, as in FitqCodesAct.
template <int kTopK, int... kGroup>
struct FitqCodesSum {
  static constexpr int kCount = sizeof...(kGroup);
  template <int kG>
  using Weight = fitq_groups_detail::Weight<kG>;
  template <int kG>
  using Int = fitq_groups_detail::Int<kG>;

  /// \param rotated float [tokens * kTopK, hidden]: the rows of these groups' routes. dim: the down
  ///        matrices' columns.
  /// \param y bf16 [tokens * kTopK, hidden]: the rows of the other cold routes (with_others, else any bf16).
  /// \param weights bf16 or float [tokens, kTopK] (`float_weights`); ids int32 [tokens, kTopK], negative: not
  ///        a cold route.
  /// \param out bf16 [tokens, hidden], added to in place.
  static void fold(
      Weight<kGroup>... w13,
      Weight<kGroup>... w2,
      Int<kGroup>... type,
      Int<kGroup>... first,
      Int<kGroup>... block2,
      tvm::ffi::TensorView rotated,
      tvm::ffi::TensorView y,
      tvm::ffi::TensorView weights,
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView out,
      int64_t dim,
      int64_t with_others,
      int64_t float_weights) {
    using namespace host;
    auto device = SymbolicDevice{};
    auto tokens = SymbolicSize{"tokens"};
    auto columns = SymbolicSize{"hidden"};
    TensorMatcher({tokens, columns}).with_dtype<bf16_t>().template with_device<kDLGPU>(device).verify(out);
    const int64_t routes = tokens.unwrap() * kTopK, hidden = columns.unwrap();
    CHECK_HOST(routes <= fitq_groups_detail::kMaxIndex);
    TensorMatcher({routes, hidden}).with_dtype<float>().with_device(device).verify(rotated);
    if (float_weights != 0) {
      TensorMatcher({tokens, kTopK}).with_dtype<float>().with_device(device).verify(weights);
    } else {
      TensorMatcher({tokens, kTopK}).with_dtype<bf16_t>().with_device(device).verify(weights);
    }
    TensorMatcher({tokens, kTopK}).with_dtype<int32_t>().with_device(device).verify(ids);
    if (with_others != 0) {
      TensorMatcher({routes, hidden}).with_dtype<bf16_t>().with_device(device).verify(y);
    }
    const tvm::ffi::TensorView up[] = {w13...}, down[] = {w2...};
    const int64_t types[] = {type...}, at[] = {first...}, blocks[] = {block2...};
    const auto groups = fitq_groups_detail::groups_of<kCount>(up, down, types, at, blocks, device, hidden, dim);
    if (routes == 0) return;
    const auto stream = LaunchKernel::resolve_device(device.unwrap());
    const dim3 grid(static_cast<unsigned>(tokens.unwrap()), static_cast<unsigned>((hidden / 128 + 3) / 4));
    const auto launch = [&](auto kernel, const auto* weight) {
      kernel<<<grid, dim3(32, fitq::kCodesSumWarps), 0, stream>>>(
          static_cast<const float*>(rotated.data_ptr()),
          static_cast<const uint16_t*>(y.data_ptr()),
          weight,
          static_cast<const int32_t*>(ids.data_ptr()),
          groups,
          static_cast<int>(hidden),
          static_cast<uint16_t*>(out.data_ptr()));
      CHECK_CUDA(cudaGetLastError());
    };
    const auto* wide = static_cast<const float*>(weights.data_ptr());
    const auto* half = static_cast<const uint16_t*>(weights.data_ptr());
    if (with_others != 0) {
      if (float_weights != 0) {
        launch(fitq::fitq_codes_fold_kernel<kTopK, true, float, kCount>, wide);
      } else {
        launch(fitq::fitq_codes_fold_kernel<kTopK, true, uint16_t, kCount>, half);
      }
    } else if (float_weights != 0) {
      launch(fitq::fitq_codes_fold_kernel<kTopK, false, float, kCount>, wide);
    } else {
      launch(fitq::fitq_codes_fold_kernel<kTopK, false, uint16_t, kCount>, half);
    }
  }

  /// \param rotated float [routes, matrices * n]; out bf16 of its shape: the rows of these groups' routes are
  ///        written. ids int32 [routes]. matrices: 2, the gate/up tensor, or 1, the down one.
  static void rows(
      Weight<kGroup>... w13,
      Weight<kGroup>... w2,
      Int<kGroup>... type,
      Int<kGroup>... first,
      Int<kGroup>... block2,
      tvm::ffi::TensorView rotated,
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView out,
      int64_t matrices,
      int64_t hidden,
      int64_t dim) {
    using namespace host;
    auto device = SymbolicDevice{};
    auto routes = SymbolicSize{"routes"};
    CHECK_HOST(matrices == 1 || matrices == 2);
    const int64_t n = matrices == 2 ? dim : hidden, width = matrices * n;
    TensorMatcher({routes, width}).with_dtype<float>().template with_device<kDLGPU>(device).verify(rotated);
    TensorMatcher({routes, width}).with_dtype<bf16_t>().with_device(device).verify(out);
    TensorMatcher({routes}).with_dtype<int32_t>().with_device(device).verify(ids);
    CHECK_HOST(routes.unwrap() <= fitq_groups_detail::kMaxIndex);
    const tvm::ffi::TensorView up[] = {w13...}, down[] = {w2...};
    const int64_t types[] = {type...}, at[] = {first...}, blocks[] = {block2...};
    const auto groups = fitq_groups_detail::groups_of<kCount>(up, down, types, at, blocks, device, hidden, dim);
    if (routes.unwrap() == 0) return;
    const auto stream = LaunchKernel::resolve_device(device.unwrap());
    const dim3 grid(
        static_cast<unsigned>(std::min<int64_t>(routes.unwrap(), 65535)), static_cast<unsigned>((width / 128 + 3) / 4));
    const auto launch = [&](auto kernel) {
      kernel<<<grid, dim3(32, fitq::kCodesSumWarps), 0, stream>>>(
          static_cast<const float*>(rotated.data_ptr()),
          static_cast<const int32_t*>(ids.data_ptr()),
          groups,
          static_cast<int>(n),
          static_cast<uint16_t*>(out.data_ptr()),
          static_cast<int>(routes.unwrap()));
      CHECK_CUDA(cudaGetLastError());
    };
    if (matrices == 2) {
      launch(fitq::fitq_codes_rows_kernel<2, kCount>);
    } else {
      launch(fitq::fitq_codes_rows_kernel<1, kCount>);
    }
  }
};

}  // namespace sglang
