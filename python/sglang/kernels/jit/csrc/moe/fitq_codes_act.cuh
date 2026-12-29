// SPDX-License-Identifier: Apache-2.0
//
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 /
// CC-BY-4.0, Copyright 2026 Morrowmake (the rotation and the 8-bit activations with one scale a vector).
//
// The activations of a layer's cold experts in any number of FITQ's codes, a group a code
// (fitq_codes_groups.cuh): fitq_moe_act_rows.cuh's launches, which serve a layer whose one FITQ group is
// in the 2-bit code of FITQ 1.0, for a list of groups and for input rotations from 128 columns on. The
// arithmetic and its order are the same, so are the rows of the other experts (Q8_1).
// Built with silu_and_mul_clamp's fast-math flags, as fitq_moe_act.cuh.
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/quantization/fitq/fitq_codes_groups.cuh>

#include "fitq_moe_act_rows.cuh"
#include <algorithm>
#include <cstdint>

namespace sglang {
namespace fitq {

// 1 / sqrt(block) for the blocks of 128 to 1,024 columns.
__host__ __device__ __forceinline__ float input_norm(const int block) {
  return block == 128 ? kOutNorm : block == 256 ? 0.0625f : block == 512 ? 0.04419417382415922f : 0.03125f;
}

// rotate_input_row for blocks of 128 columns too.
template <int kBlock>
static __device__ __forceinline__ void codes_input_row(
    const Run& x,
    const uint32_t signs,
    const ActRows& out,
    const int64_t row,
    const int k,
    float* __restrict__ shared) {
  if constexpr (kBlock != 128) {
    rotate_input_row<kBlock>(x, signs, out, row, k, shared);
  } else {
    // the 128 values of a block are four threads' 32: the last two stages run in shared memory
    const int u = threadIdx.y * 32 + threadIdx.x;
    if (u < k / 32) {
      float v[32];
      x.values(v);
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        v[i] = flip_sign(v[i], signs, i);
      }
      rotate_own<32>(v);
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        shared[32 * u + i] = v[i];
      }
    }
    __syncthreads();
    float peak = 0.0f;
    for (int c = u; c < k / 4; c += blockDim.y * 32) {
      float* at = shared + (c / 32) * 128 + c % 32;
      float v[4] = {at[0], at[32], at[64], at[96]};
      rotate_own<4>(v);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = __fmul_rn(v[i], kOutNorm);
        peak = fmaxf(peak, fabsf(v[i]));
        at[32 * i] = v[i];
      }
    }
    float* warp_words = shared + k;
    peak = block_max(peak, warp_words);
    quantize_row(shared, k, peak, out, row, (int*)(warp_words + blockDim.y));
  }
}

// fitq_input_rows for the groups `groups`; in_signs: the bits every gate and up matrix has.
template <int kBlock, int kCount>
__global__ void fitq_codes_input_rows(
    const uint16_t* __restrict__ x,
    const uint32_t* __restrict__ in_signs,
    const int32_t* __restrict__ ids,
    const SignGroups<kCount> groups,
    const ActRows out,
    int32_t* __restrict__ q8,
    const int top_k,
    const int k,
    const int q8_stride) {
  extern __shared__ __align__(16) float shared[];
  const int64_t row = blockIdx.x;
  const bool rotated = blockIdx.y == 0;
  const int u = threadIdx.y * 32 + threadIdx.x;
  // every load is issued before the first one is waited for: at one row the launch is its latency
  Run run;
  uint32_t signs = 0;
  if (u < k / 32) {
    run.load(x + row * k + 32 * u);
    if (rotated) {
      signs = in_signs[u];
    }
  }
  if (ids != nullptr) {
    bool wanted = false;
    for (int r = 0; r < top_k; ++r) {
      const int expert = ids[row * top_k + r];
      const bool mine = groups.find(expert) >= 0;
      wanted = wanted || (rotated ? mine : expert >= 0 && !mine);
    }
    if (!wanted) {
      return;
    }
  }
  if (rotated) {
    codes_input_row<kBlock>(run, signs, out, row, k, shared);
  } else {
    q8_1_input_row(run, q8 + row * q8_stride, k);
  }
}

// rotate_swiglu_row with the block of the route's own matrix, which another route's need not have.
static __device__ __forceinline__ void codes_swiglu_row(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float limit,
    const uint4 in_signs,
    const int rotation,
    const ActRows& out,
    const int64_t row,
    const int dim,
    float* __restrict__ shared) {
  using namespace device;
  const int lane = threadIdx.x;
  const int block = threadIdx.y;
  const uint32_t word[4] = {in_signs.x, in_signs.y, in_signs.z, in_signs.w};
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; i += 2) {
    // the values are bf16 numbers already: the cast is exact
    const auto [a, b] = silu_and_mul<true>(
        cast<bf16x2_t>(fp32x2_t{gate[i], gate[i + 1]}), cast<bf16x2_t>(fp32x2_t{up[i], up[i + 1]}), limit);
    v[i] = flip_sign(a, word[i], lane);
    v[i + 1] = flip_sign(b, word[i + 1], lane);
  }
  rotate_block128(v, lane);
  float* mine = shared + 128 * block + lane;
  for (int h = 1; h < rotation / 128; h <<= 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      mine[32 * i] = v[i];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float o = shared[128 * (block ^ h) + 32 * i + lane];
      v[i] = (block & h) ? o - v[i] : v[i] + o;
    }
    __syncthreads();
  }
  const float norm = input_norm(rotation);
  float peak = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = __fmul_rn(v[i], norm);
    peak = fmaxf(peak, fabsf(v[i]));
    mine[32 * i] = v[i];
  }
  float* warp_words = shared + dim;
  peak = block_max(peak, warp_words);
  quantize_row(shared, dim, peak, out, row, (int*)(warp_words + blockDim.y));
}

static __device__ __forceinline__ uint4 down_in_signs(const SignGroup& g, const int expert, const int block) {
  return ((const uint4*)(g.w2 + (int64_t)(expert - g.lo) * g.bytes2 + g.in_signs2))[block];
}

// fitq_swiglu_routes for the groups `groups`.
template <bool kOthers, int kCount>
__global__ void fitq_codes_swiglu_routes(
    const float* __restrict__ rotated,
    const uint16_t* __restrict__ h,
    const int32_t* __restrict__ ids,
    const SignGroups<kCount> groups,
    const ActRows out,
    int32_t* __restrict__ q8,
    const int rows,
    const int dim,
    const int q8_stride,
    const float limit) {
  extern __shared__ __align__(16) float shared[];
  const int lane = threadIdx.x;
  const int block = threadIdx.y;
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const int expert = ids[row];
    if (expert < 0) {
      continue;
    }
    const int at = groups.find(expert);
    if (at < 0) {
      if constexpr (kOthers) {
        q8_1_swiglu_row(h + row * 2 * dim, q8 + row * q8_stride, dim, limit);
      }
      continue;
    }
    const SignGroup& g = groups.g[at];
    const char* gate_signs = g.w13 + (int64_t)(expert - g.lo) * 2 * g.bytes13 + g.out_signs13;
    const uint4 signs0 = ((const uint4*)gate_signs)[block];
    const uint4 signs1 = ((const uint4*)(gate_signs + g.bytes13))[block];
    const uint4 in_signs = down_in_signs(g, expert, block);
    const float* from = rotated + row * 2 * dim + 128 * block;
    float gate[4], up[4];
    unrotate_block128(gate, from, signs0, lane);
    unrotate_block128(up, from + dim, signs1, lane);
    __syncthreads();  // the row before has been read
    codes_swiglu_row(gate, up, limit, in_signs, g.block2, out, row, dim, shared);
  }
}

// fitq_swiglu_rows for the groups `groups`.
template <int kCount>
__global__ void fitq_codes_swiglu_rows(
    const uint16_t* __restrict__ h,
    const int32_t* __restrict__ ids,
    const int32_t* __restrict__ rows,
    const SignGroups<kCount> groups,
    const ActRows out,
    const int routes,
    const int dim,
    const float limit) {
  extern __shared__ __align__(16) float shared[];
  const int lane = threadIdx.x;
  const int block = threadIdx.y;
  for (int64_t route = blockIdx.x; route < routes; route += gridDim.x) {
    const int expert = ids[route];
    const int at = groups.find(expert);
    if (at < 0) {
      continue;
    }
    const SignGroup& g = groups.g[at];
    const int64_t row = rows == nullptr ? route : rows[route];
    const uint4 in_signs = down_in_signs(g, expert, block);
    const uint16_t* from = h + row * 2 * dim + 128 * block + lane;
    float gate[4], up[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      gate[i] = bf16_value(from[32 * i]);
      up[i] = bf16_value(from[dim + 32 * i]);
    }
    __syncthreads();  // the row before has been read
    codes_swiglu_row(gate, up, limit, in_signs, g.block2, out, row, dim, shared);
  }
}

}  // namespace fitq

/// The activation launches of a layer with kGroup... = 0, 1, ... groups of cold experts in FITQ's codes.
/// Every entry takes the groups first: w13, w2 (uint8, model_loader/fitq_matrix.py), type, first (the
/// first expert of a group, ascending), block2 (the input rotation of its down matrices).
template <int... kGroup>
struct FitqCodesAct {
  static constexpr int kCount = sizeof...(kGroup);
  template <int kG>
  using Weight = fitq_groups_detail::Weight<kG>;
  template <int kG>
  using Int = fitq_groups_detail::Int<kG>;

  static fitq::ActRows rows_of(
      const tvm::ffi::TensorView& values,
      const tvm::ffi::TensorView& scale,
      const tvm::ffi::TensorView& sum,
      host::SymbolicDevice& device,
      const int64_t rows,
      const int64_t k) {
    using namespace host;
    CHECK_HOST(rows <= fitq_groups_detail::kMaxIndex);
    TensorMatcher({rows, k}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(values);
    TensorMatcher({rows}).with_dtype<float>().with_device(device).verify(scale);
    TensorMatcher({rows}).with_dtype<int32_t>().with_device(device).verify(sum);
    return {
        static_cast<uint8_t*>(values.data_ptr()),
        static_cast<float*>(scale.data_ptr()),
        static_cast<int32_t*>(sum.data_ptr())};
  }

  /// \brief The rotated 8-bit rows of `input` for the gate and up matrices, and its Q8_1 rows.
  /// \param input bf16 [tokens, hidden]. dim: the rows of a gate matrix.
  /// \param block The columns the input rotation of every gate and up matrix ties together; their in signs
  ///        are those of the first matrix (the loader checks that all have the same).
  /// \param ids int32 [tokens, top_k] (`with_ids`): a row that no route of these groups reads is not
  ///        rotated, one that no other cold route reads has no Q8_1 row.
  /// \param quantized int32 [tokens, padded hidden / 32 * 9] when `with_q8`, else any int32 tensor.
  static void input_rows(
      Weight<kGroup>... w13,
      Weight<kGroup>... w2,
      Int<kGroup>... type,
      Int<kGroup>... first,
      Int<kGroup>... block2,
      tvm::ffi::TensorView input,
      tvm::ffi::TensorView values,
      tvm::ffi::TensorView scale,
      tvm::ffi::TensorView sum,
      tvm::ffi::TensorView quantized,
      tvm::ffi::TensorView ids,
      int64_t dim,
      int64_t block,
      int64_t with_ids,
      int64_t with_q8) {
    using namespace host;
    auto device = SymbolicDevice{};
    auto tokens = SymbolicSize{"tokens"};
    auto columns = SymbolicSize{"hidden"};
    TensorMatcher({tokens, columns})
        .with_dtype<bf16_t>()
        .template with_device<kDLGPU>(device)
        .ensure_alignment(16)
        .verify(input);
    const int64_t k = columns.unwrap(), rows = tokens.unwrap();
    const tvm::ffi::TensorView up[] = {w13...}, down[] = {w2...};
    const int64_t types[] = {type...}, at[] = {first...}, blocks[] = {block2...};
    const auto groups = fitq_groups_detail::groups_of<kCount>(up, down, types, at, blocks, device, k, dim);
    CHECK_HOST(fitq_groups_detail::rotates(block, k))
        << "FITQ kernels: an input rotation of " << block << " of " << k << " columns";
    int64_t top_k = 0;
    if (with_ids != 0) {
      auto slots = SymbolicSize{"top_k"};
      TensorMatcher({tokens, slots}).with_dtype<int32_t>().with_device(device).verify(ids);
      top_k = slots.unwrap();
    }
    const auto out = rows_of(values, scale, sum, device, rows, k);
    const int64_t stride = (k + 511) / 512 * 512 / 32 * 9;
    if (with_q8 != 0) {
      TensorMatcher({tokens, stride}).with_dtype<int32_t>().with_device(device).verify(quantized);
    }
    if (rows == 0) return;
    const auto stream = LaunchKernel::resolve_device(device.unwrap());
    const int64_t signs = fitq_groups_detail::places_of(types[0], dim, k).in_signs;
    const int warps = static_cast<int>((k / 32 + 31) / 32);
    const int bytes = static_cast<int>(k * 4 + warps * 8);
    const dim3 grid(static_cast<unsigned>(rows), with_q8 != 0 ? 2 : 1);
    const auto launch = [&](auto kernel) {
      kernel<<<grid, dim3(32, warps), bytes, stream>>>(
          static_cast<const uint16_t*>(input.data_ptr()),
          reinterpret_cast<const uint32_t*>(groups.g[0].w13 + signs),
          with_ids != 0 ? static_cast<const int32_t*>(ids.data_ptr()) : nullptr,
          groups,
          out,
          static_cast<int32_t*>(quantized.data_ptr()),
          static_cast<int>(top_k),
          static_cast<int>(k),
          static_cast<int>(stride));
      CHECK_CUDA(cudaGetLastError());
    };
    switch (block) {
      case 128:
        return launch(fitq::fitq_codes_input_rows<128, kCount>);
      case 256:
        return launch(fitq::fitq_codes_input_rows<256, kCount>);
      case 512:
        return launch(fitq::fitq_codes_input_rows<512, kCount>);
      default:
        return launch(fitq::fitq_codes_input_rows<1024, kCount>);
    }
  }

  /// \brief A decode call's SwiGLU: the down projection's rows of the cold routes.
  /// \param rotated float [routes, 2 * dim]: the gate/up rows of the routes of these groups.
  /// \param h bf16 [routes, 2 * dim]: those of the other cold routes (when `with_q8`, else any bf16).
  /// \param ids int32 [routes].
  static void swiglu_routes(
      Weight<kGroup>... w13,
      Weight<kGroup>... w2,
      Int<kGroup>... type,
      Int<kGroup>... first,
      Int<kGroup>... block2,
      tvm::ffi::TensorView rotated,
      tvm::ffi::TensorView h,
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView values,
      tvm::ffi::TensorView scale,
      tvm::ffi::TensorView sum,
      tvm::ffi::TensorView quantized,
      int64_t hidden,
      double limit,
      int64_t with_q8) {
    using namespace host;
    auto device = SymbolicDevice{};
    auto routes = SymbolicSize{"routes"};
    auto pair = SymbolicSize{"gate_up_dim"};
    TensorMatcher({routes, pair}).with_dtype<float>().template with_device<kDLGPU>(device).verify(rotated);
    const int64_t rows = routes.unwrap(), dim = pair.unwrap() / 2;
    CHECK_HOST(pair.unwrap() % 2 == 0 && dim <= 4096) << "FITQ SwiGLU of " << dim;
    const tvm::ffi::TensorView up[] = {w13...}, down[] = {w2...};
    const int64_t types[] = {type...}, at[] = {first...}, blocks[] = {block2...};
    const auto groups = fitq_groups_detail::groups_of<kCount>(up, down, types, at, blocks, device, hidden, dim);
    TensorMatcher({routes}).with_dtype<int32_t>().with_device(device).verify(ids);
    const auto out = rows_of(values, scale, sum, device, rows, dim);
    const int64_t stride = (dim + 511) / 512 * 512 / 32 * 9;
    if (with_q8 != 0) {
      TensorMatcher({routes, pair}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(h);
      TensorMatcher({routes, stride}).with_dtype<int32_t>().with_device(device).verify(quantized);
    }
    if (rows == 0) return;
    const auto stream = LaunchKernel::resolve_device(device.unwrap());
    const int warps = static_cast<int>(dim / 128);
    const int bytes = static_cast<int>(dim * 4 + warps * 8);
    const dim3 grid(static_cast<unsigned>(std::min<int64_t>(rows, fitq::kSwigluMaxGrid)));
    const auto launch = [&](auto kernel) {
      kernel<<<grid, dim3(32, warps), bytes, stream>>>(
          static_cast<const float*>(rotated.data_ptr()),
          static_cast<const uint16_t*>(h.data_ptr()),
          static_cast<const int32_t*>(ids.data_ptr()),
          groups,
          out,
          static_cast<int32_t*>(quantized.data_ptr()),
          static_cast<int>(rows),
          static_cast<int>(dim),
          static_cast<int>(stride),
          static_cast<float>(limit));
      CHECK_CUDA(cudaGetLastError());
    };
    if (with_q8 != 0) {
      launch(fitq::fitq_codes_swiglu_routes<true, kCount>);
    } else {
      launch(fitq::fitq_codes_swiglu_routes<false, kCount>);
    }
  }

  /// \brief The down projection's rows of these groups' routes from bf16 gate/up rows.
  /// \param h bf16 [bound, 2 * dim]; route r's row is rows[r] (compact) or r (`dense`: rows is not read).
  static void swiglu_rows(
      Weight<kGroup>... w13,
      Weight<kGroup>... w2,
      Int<kGroup>... type,
      Int<kGroup>... first,
      Int<kGroup>... block2,
      tvm::ffi::TensorView h,
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView rows,
      tvm::ffi::TensorView values,
      tvm::ffi::TensorView scale,
      tvm::ffi::TensorView sum,
      int64_t hidden,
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
    const int64_t dim = pair.unwrap() / 2;
    CHECK_HOST(pair.unwrap() % 2 == 0 && dim <= 4096) << "FITQ SwiGLU of " << dim;
    CHECK_HOST(routes.unwrap() <= bound.unwrap());
    const tvm::ffi::TensorView up[] = {w13...}, down[] = {w2...};
    const int64_t types[] = {type...}, at[] = {first...}, blocks[] = {block2...};
    const auto groups = fitq_groups_detail::groups_of<kCount>(up, down, types, at, blocks, device, hidden, dim);
    const auto out = rows_of(values, scale, sum, device, bound.unwrap(), dim);
    if (routes.unwrap() == 0) return;
    const auto stream = LaunchKernel::resolve_device(device.unwrap());
    const int warps = static_cast<int>(dim / 128);
    const int bytes = static_cast<int>(dim * 4 + warps * 8);
    const dim3 grid(static_cast<unsigned>(std::min<int64_t>(routes.unwrap(), fitq::kSwigluMaxGrid)));
    fitq::fitq_codes_swiglu_rows<kCount><<<grid, dim3(32, warps), bytes, stream>>>(
        static_cast<const uint16_t*>(h.data_ptr()),
        static_cast<const int32_t*>(ids.data_ptr()),
        dense != 0 ? nullptr : static_cast<const int32_t*>(rows.data_ptr()),
        groups,
        out,
        static_cast<int>(routes.unwrap()),
        static_cast<int>(dim),
        static_cast<float>(limit));
    CHECK_CUDA(cudaGetLastError());
  }
};

}  // namespace sglang
