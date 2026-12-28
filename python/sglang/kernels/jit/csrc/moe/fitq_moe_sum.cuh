// SPDX-License-Identifier: Apache-2.0
//
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 /
// CC-BY-4.0, Copyright 2026 Morrowmake (the output rotation).
//
// The end of a decode call of a layer with cold experts in FITQ's 2-bit code: the rows of these
// experts' routes come rotated, as floats (fitq_vec.cuh), those of the others as bf16 rows.
//
//   fitq_moe_fold_kernel   out += the weighted sum over top-k of a token's cold routes, the rotated rows
//                          rotated back and rounded to bf16 on the way: the terms, the rounding points
//                          and the order of the additions are gguf_moe_cold_sum_kernel's (dense, folded);
//   fitq_moe_rows_kernel   the rotated rows back as bf16 rows, nothing summed.
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/quantization/fitq/fitq.cuh>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace sglang {
namespace fitq {

constexpr int kFoldWarps = 4;

// The down matrices whose rows a route's output is: their out signs.
struct FoldWeight {
  const char* __restrict__ w2;
  int lo, end;
  int hidden, dim;  // the matrix's rows and columns
};

// The rotated row of an expert's route, the warp's block of 128 values, in the matrix's basis (bf16 values).
static __device__ __forceinline__ void
fold_values(float* v, const FoldWeight& f, const int expert, const float* __restrict__ rotated, const int block) {
  const Layout at(f.hidden, f.dim);
  const char* matrix = f.w2 + (int64_t)(expert - f.lo) * at.bytes;
  const uint4 signs = ((const uint4*)(matrix + at.out_signs))[block];
  unrotate_block128(v, rotated + 128 * block, signs, threadIdx.x);
}

// grid (tokens, hidden / 512 rounded up), block (32, kFoldWarps): a warp has 128 neighbouring columns.
template <int kTopK, bool kOthers, typename weight_t>
__global__ void fitq_moe_fold_kernel(
    const float* __restrict__ rotated,
    const uint16_t* __restrict__ y,
    const weight_t* __restrict__ weights,
    const int32_t* __restrict__ ids,
    const FoldWeight f,
    uint16_t* __restrict__ out) {
  const int64_t token = blockIdx.x;
  const int block = blockIdx.y * kFoldWarps + threadIdx.y;
  const int lane = threadIdx.x;
  if (block >= f.hidden / 128) {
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
    float v[4];
    if (expert >= f.lo && expert < f.end) {
      fold_values(v, f, expert, rotated + route * f.hidden, block);
    } else if constexpr (kOthers) {
      const uint16_t* from = y + route * f.hidden + 128 * block + lane;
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
  uint16_t* to = out + token * f.hidden + 128 * block + lane;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float sum = __fadd_rn(__fadd_rn(__fadd_rn(acc[0][i], acc[1][i]), acc[2][i]), acc[3][i]);
    to[32 * i] = (uint16_t)bf16_bits(__fadd_rn(bf16_value(to[32 * i]), bf16_value(bf16_bits(sum))));
  }
}

// The signs of an expert's row of a tensor of `matrices` matrices (dim rows, k columns each) stacked.
struct RowsWeight {
  const char* __restrict__ weight;
  int lo, end;
  int n, k, matrices;
};

// grid (min(routes, 65535), rows / 512 rounded up), block (32, kFoldWarps).
__global__ void fitq_moe_rows_kernel(
    const float* __restrict__ rotated,
    const int32_t* __restrict__ ids,
    const RowsWeight f,
    uint16_t* __restrict__ out,
    const int routes) {
  const int block = blockIdx.y * kFoldWarps + threadIdx.y;
  const int width = f.n * f.matrices;
  if (block >= width / 128) {
    return;
  }
  const Layout at(f.n, f.k);
  const int matrix = 128 * block / f.n;
  for (int64_t route = blockIdx.x; route < routes; route += gridDim.x) {
    const int expert = ids[route];
    if (expert < f.lo || expert >= f.end) {
      continue;
    }
    const char* x = f.weight + ((int64_t)(expert - f.lo) * f.matrices + matrix) * at.bytes;
    const uint4 signs = ((const uint4*)(x + at.out_signs))[block - matrix * (f.n / 128)];
    float v[4];
    unrotate_block128(v, rotated + route * width + 128 * block, signs, threadIdx.x);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      out[route * width + 128 * block + 32 * i + threadIdx.x] = (uint16_t)bf16_bits(v[i]);
    }
  }
}

}  // namespace fitq

template <int kTopK>
struct FitqMoeSum {
  static constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();

  static int64_t check_weight(
      const tvm::ffi::TensorView& weight,
      host::SymbolicDevice& device,
      const int64_t matrices,
      const int64_t n,
      const int64_t lo) {
    using namespace host;
    auto experts = SymbolicSize{"experts"};
    const int64_t k = (weight.shape()[2] - 8) * 4;
    CHECK_HOST(n > 0 && n % fitq::kRowBlock == 0 && k > 0 && k % fitq::kStep == 0)
        << "FITQ matrices of " << n << " x " << k;
    TensorMatcher({experts, matrices * n, k / 4 + 8}).with_dtype<uint8_t>().with_device(device).verify(weight);
    CHECK_HOST(fitq::aligned(weight.data_ptr())) << "FITQ experts must start on a 16-byte boundary";
    CHECK_HOST(experts.unwrap() > 0 && lo >= 0 && lo + experts.unwrap() <= kMaxIndex);
    return experts.unwrap();
  }

  /// \param rotated float [tokens * kTopK, hidden]: the rows of the routes of this code's experts.
  /// \param y bf16 [tokens * kTopK, hidden]: the rows of the other cold routes (with_others, else any bf16).
  /// \param weights bf16 or float [tokens, kTopK] (`float_weights`); ids int32 [tokens, kTopK], negative: not
  ///        a cold route.
  /// \param w2 The down matrices of the experts from `lo` on.
  /// \param out bf16 [tokens, hidden], added to in place.
  static void fold(
      tvm::ffi::TensorView rotated,
      tvm::ffi::TensorView y,
      tvm::ffi::TensorView weights,
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView out,
      int64_t lo,
      int64_t with_others,
      int64_t float_weights) {
    using namespace host;
    auto device = SymbolicDevice{};
    auto tokens = SymbolicSize{"tokens"};
    auto hidden = SymbolicSize{"hidden"};
    TensorMatcher({tokens, hidden}).with_dtype<bf16_t>().template with_device<kDLGPU>(device).verify(out);
    const int64_t routes = tokens.unwrap() * kTopK;
    CHECK_HOST(routes <= kMaxIndex);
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
    const int64_t experts = check_weight(w2, device, 1, hidden.unwrap(), lo);
    if (routes == 0) return;
    const auto stream = LaunchKernel::resolve_device(device.unwrap());
    const fitq::FoldWeight f{
        static_cast<const char*>(w2.data_ptr()),
        static_cast<int>(lo),
        static_cast<int>(lo + experts),
        static_cast<int>(hidden.unwrap()),
        static_cast<int>((w2.shape()[2] - 8) * 4)};
    const dim3 grid(static_cast<unsigned>(tokens.unwrap()), static_cast<unsigned>((hidden.unwrap() / 128 + 3) / 4));
    const dim3 block(32, fitq::kFoldWarps);
    const auto launch = [&](auto kernel, const auto* weight) {
      kernel<<<grid, block, 0, stream>>>(
          static_cast<const float*>(rotated.data_ptr()),
          static_cast<const uint16_t*>(y.data_ptr()),
          weight,
          static_cast<const int32_t*>(ids.data_ptr()),
          f,
          static_cast<uint16_t*>(out.data_ptr()));
      CHECK_CUDA(cudaGetLastError());
    };
    const auto* wide = static_cast<const float*>(weights.data_ptr());
    const auto* half = static_cast<const uint16_t*>(weights.data_ptr());
    if (with_others != 0) {
      if (float_weights != 0) {
        launch(fitq::fitq_moe_fold_kernel<kTopK, true, float>, wide);
      } else {
        launch(fitq::fitq_moe_fold_kernel<kTopK, true, uint16_t>, half);
      }
    } else if (float_weights != 0) {
      launch(fitq::fitq_moe_fold_kernel<kTopK, false, float>, wide);
    } else {
      launch(fitq::fitq_moe_fold_kernel<kTopK, false, uint16_t>, half);
    }
  }

  /// \param rotated float [routes, matrices * n]; out bf16 of its shape: the rows of these experts' routes are
  ///        written. ids int32 [routes]. weight uint8 [experts, matrices * n, k / 4 + 8], from `lo` on.
  static void rows(
      tvm::ffi::TensorView rotated,
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView weight,
      tvm::ffi::TensorView out,
      int64_t matrices,
      int64_t lo) {
    using namespace host;
    auto device = SymbolicDevice{};
    auto routes = SymbolicSize{"routes"};
    auto width = SymbolicSize{"rows"};
    TensorMatcher({routes, width}).with_dtype<float>().template with_device<kDLGPU>(device).verify(rotated);
    TensorMatcher({routes, width}).with_dtype<bf16_t>().with_device(device).verify(out);
    TensorMatcher({routes}).with_dtype<int32_t>().with_device(device).verify(ids);
    CHECK_HOST(matrices >= 1 && width.unwrap() % matrices == 0 && routes.unwrap() <= kMaxIndex);
    const int64_t n = width.unwrap() / matrices;
    const int64_t experts = check_weight(weight, device, matrices, n, lo);
    if (routes.unwrap() == 0) return;
    const auto stream = LaunchKernel::resolve_device(device.unwrap());
    const fitq::RowsWeight f{
        static_cast<const char*>(weight.data_ptr()),
        static_cast<int>(lo),
        static_cast<int>(lo + experts),
        static_cast<int>(n),
        static_cast<int>((weight.shape()[2] - 8) * 4),
        static_cast<int>(matrices)};
    const dim3 grid(
        static_cast<unsigned>(std::min<int64_t>(routes.unwrap(), 65535)),
        static_cast<unsigned>((width.unwrap() / 128 + 3) / 4));
    const dim3 block(32, fitq::kFoldWarps);
    fitq::fitq_moe_rows_kernel<<<grid, block, 0, stream>>>(
        static_cast<const float*>(rotated.data_ptr()),
        static_cast<const int32_t*>(ids.data_ptr()),
        f,
        static_cast<uint16_t*>(out.data_ptr()),
        static_cast<int>(routes.unwrap()));
    CHECK_CUDA(cudaGetLastError());
  }
};

}  // namespace sglang
