// SPDX-License-Identifier: Apache-2.0
//
// The fp32 scale a row of GGUF weights carries (NVFP4_KS, F8_E4M3_KS), applied after a GEMM that
// multiplied the rows without it: weight row n becomes output column n, so its scale multiplies
// that column. A GEMM kernel that knows one scale a matrix, or one an expert, serves such rows
// this way. Three places, each one launch and each with the rounding of the launch it takes the
// place of or follows:
//   dense   out = round(y * scale)
//   swiglu  out = round(silu(gate * scale) * (up * scale)), the scales of the route's expert: the
//           SwiGLU of an MoE layer, no launch and no rounding more than without the scales
//   sum     out = round(sum over the token's routes of y * (weight * scale)): the route weights
//           and the sum over top-k, rounded once
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace sglang {

constexpr int kRowScaleVec = 8;  // values a thread and step: 16 bytes of outputs, 32 of scales
constexpr int kRowScaleMaxTopK = 32;

template <typename T>
using RowScaleValues = device::AlignedVector<T, kRowScaleVec>;

// Eight fp32 scales as two 16-byte loads.
struct RowScaleFactors {
  float f[kRowScaleVec];

  static __device__ __forceinline__ RowScaleFactors load(const float* __restrict__ p, const int64_t vec) {
    device::AlignedVector<float, 4> lo, hi;
    lo.load(p, 2 * vec);
    hi.load(p, 2 * vec + 1);
    RowScaleFactors s;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      s.f[i] = lo[i];
      s.f[4 + i] = hi[i];
    }
    return s;
  }
};

// grid (rows, runs of blockDim.x vectors of a row)
template <typename T>
__global__ void gguf_row_scale_kernel(
    const T* __restrict__ y,
    const float* __restrict__ scale,
    T* __restrict__ out,
    const int64_t y_stride,
    const int n) {
  using namespace device;
  const int v = blockIdx.y * blockDim.x + threadIdx.x;
  if (v >= n / kRowScaleVec) {
    return;
  }
  const int64_t row = blockIdx.x;
  RowScaleValues<T> x;
  x.load(y + row * y_stride, v);
  const RowScaleFactors s = RowScaleFactors::load(scale, v);
#pragma unroll
  for (int i = 0; i < kRowScaleVec; ++i) {
    x[i] = cast<T>(cast<fp32_t>(x[i]) * s.f[i]);
  }
  x.store(out + row * n, v);
}

// The row of a scale table a route takes: its expert's, or the one row of a table every expert
// shares (a layer whose rows carry no scale: ones).
static __device__ __forceinline__ int64_t row_scale_expert(const int32_t id, const int experts) {
  return experts == 1 ? 0 : id;
}

// grid (routes, parts of a row): y [routes, 2 n] (gate || up), ids [routes], scale [experts, 2 n] -> out [routes, n].
// A route with a negative id writes zeros.
template <typename T>
__global__ void gguf_moe_swiglu_row_scale_kernel(
    const T* __restrict__ y,
    const int32_t* __restrict__ ids,
    const float* __restrict__ scale,
    T* __restrict__ out,
    const int experts,
    const int n) {
  using namespace device;
  const int64_t route = blockIdx.x;
  const int32_t id = ids[route];
  const int64_t expert = row_scale_expert(id, experts);
  const int vecs = n / kRowScaleVec;
  for (int v = blockIdx.y * blockDim.x + threadIdx.x; v < vecs; v += gridDim.y * blockDim.x) {
    RowScaleValues<T> o;
    if (id >= 0) {
      RowScaleValues<T> gate, up;
      gate.load(y + route * 2 * n, v);
      up.load(y + route * 2 * n, vecs + v);
      const RowScaleFactors sg = RowScaleFactors::load(scale + expert * 2 * n, v);
      const RowScaleFactors su = RowScaleFactors::load(scale + expert * 2 * n, vecs + v);
#pragma unroll
      for (int i = 0; i < kRowScaleVec; ++i) {
        const float g = cast<fp32_t>(gate[i]) * sg.f[i];
        const float u = cast<fp32_t>(up[i]) * su.f[i];
        o[i] = cast<T>(activation::silu<false>(g) * u);
      }
    } else {
#pragma unroll
      for (int i = 0; i < kRowScaleVec; ++i) {
        o[i] = cast<T>(0.0f);
      }
    }
    o.store(out + route * n, v);
  }
}

// grid (tokens, parts of a row): y [tokens * kTopK, n], ids and weights [tokens, kTopK], scale [experts, n] -> out
// [tokens, n]. The row of a route with a negative id is not read.
template <typename T, int kTopK>
__global__ void gguf_moe_sum_row_scale_kernel(
    const T* __restrict__ y,
    const int32_t* __restrict__ ids,
    const float* __restrict__ weights,
    const float* __restrict__ scale,
    T* __restrict__ out,
    const int experts,
    const int n) {
  using namespace device;
  const int64_t token = blockIdx.x;
  int32_t id[kTopK];
  float weight[kTopK];
#pragma unroll
  for (int s = 0; s < kTopK; ++s) {
    id[s] = ids[token * kTopK + s];
    weight[s] = weights[token * kTopK + s];
  }
  for (int v = blockIdx.y * blockDim.x + threadIdx.x; v < n / kRowScaleVec; v += gridDim.y * blockDim.x) {
    float acc[kRowScaleVec];
#pragma unroll
    for (int i = 0; i < kRowScaleVec; ++i) {
      acc[i] = 0.0f;
    }
#pragma unroll
    for (int s = 0; s < kTopK; ++s) {
      if (id[s] < 0) {
        continue;
      }
      RowScaleValues<T> x;
      x.load(y + (token * kTopK + s) * n, v);
      const RowScaleFactors f = RowScaleFactors::load(scale + row_scale_expert(id[s], experts) * n, v);
#pragma unroll
      for (int i = 0; i < kRowScaleVec; ++i) {
        acc[i] += cast<fp32_t>(x[i]) * (weight[s] * f.f[i]);
      }
    }
    RowScaleValues<T> o;
#pragma unroll
    for (int i = 0; i < kRowScaleVec; ++i) {
      o[i] = cast<T>(acc[i]);
    }
    o.store(out + token * n, v);
  }
}

// Threads of one CTA for a row of n values: one step each up to `most`, whole warps.
inline unsigned row_scale_threads(const int64_t n, const int64_t most) {
  const int64_t vecs = n / kRowScaleVec;
  return static_cast<unsigned>(std::clamp<int64_t>((vecs + 31) / 32 * 32, 32, most));
}

// The CTAs of a row in the two MoE kernels: a few rows are spread over more multiprocessors.
struct RowScaleGrid {
  dim3 grid;
  unsigned threads;
};
inline RowScaleGrid row_scale_grid(const int64_t rows, const int64_t n) {
  const unsigned threads = row_scale_threads(n, rows < 64 ? 64 : 512);
  const int64_t parts = rows < 64 ? (n / kRowScaleVec + threads - 1) / threads : 1;
  return {dim3(static_cast<unsigned>(rows), static_cast<unsigned>(parts), 1), threads};
}

/// \brief out[r, c] = y[r, c] * scale[c] for c < n; y may be wider than out (its first n columns count).
/// \param y [rows, columns >= n] bf16 / fp16. \param scale fp32 [n]. \param out [rows, n]; may be y itself.
template <typename T>
void gguf_row_scale(tvm::ffi::TensorView y, tvm::ffi::TensorView scale, tvm::ffi::TensorView out) {
  using namespace host;
  static_assert(sizeof(T) == 2, "bf16 / fp16 outputs");
  auto device = SymbolicDevice{};
  auto rows = SymbolicSize{"rows"};
  auto columns = SymbolicSize{"columns"};
  auto n = SymbolicSize{"n"};
  TensorMatcher({rows, columns}).with_dtype<T>().template with_device<kDLGPU>(device).verify(y);
  TensorMatcher({n}).with_dtype<float>().with_device(device).verify(scale);
  TensorMatcher({rows, n}).with_dtype<T>().with_device(device).verify(out);
  const int64_t width = n.unwrap();
  CHECK_HOST(width > 0 && width % kRowScaleVec == 0 && columns.unwrap() >= width);
  CHECK_HOST(columns.unwrap() % kRowScaleVec == 0 && width <= std::numeric_limits<int32_t>::max());
  if (rows.unwrap() == 0) return;
  const auto stream = LaunchKernel::resolve_device(device.unwrap());
  constexpr int64_t kThreads = 256;
  const int64_t vecs = width / kRowScaleVec;
  const dim3 grid(static_cast<unsigned>(rows.unwrap()), static_cast<unsigned>((vecs + kThreads - 1) / kThreads), 1);
  CHECK_HOST((vecs + kThreads - 1) / kThreads <= 65535);
  gguf_row_scale_kernel<T><<<grid, row_scale_threads(width, kThreads), 0, stream>>>(
      static_cast<const T*>(y.data_ptr()),
      static_cast<const float*>(scale.data_ptr()),
      static_cast<T*>(out.data_ptr()),
      columns.unwrap(),
      static_cast<int>(width));
  CHECK_CUDA(cudaGetLastError());
}

/// \brief The SwiGLU of an MoE layer's routes with the scales of the gate and up rows of each route's expert.
/// \param y [routes, 2 n]: gate || up. \param ids int32 [routes] (any shape of that many): negative = inactive.
/// \param scale fp32 [experts, 2 n], or [1, 2 n] for every expert. \param out [routes, n]; every row is written.
template <typename T>
void gguf_moe_swiglu_row_scale(
    tvm::ffi::TensorView y, tvm::ffi::TensorView ids, tvm::ffi::TensorView scale, tvm::ffi::TensorView out) {
  using namespace host;
  static_assert(sizeof(T) == 2, "bf16 / fp16 outputs");
  auto device = SymbolicDevice{};
  auto routes = SymbolicSize{"routes"};
  auto columns = SymbolicSize{"gate_up"};
  auto experts = SymbolicSize{"experts"};
  auto n = SymbolicSize{"n"};
  TensorMatcher({routes, columns}).with_dtype<T>().template with_device<kDLGPU>(device).verify(y);
  TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device).verify(ids);
  CHECK_HOST(ids.numel() == routes.unwrap());
  TensorMatcher({experts, columns}).with_dtype<float>().with_device(device).verify(scale);
  TensorMatcher({routes, n}).with_dtype<T>().with_device(device).verify(out);
  const int64_t width = n.unwrap();
  CHECK_HOST(width > 0 && width % kRowScaleVec == 0 && columns.unwrap() == 2 * width);
  CHECK_HOST(columns.unwrap() <= std::numeric_limits<int32_t>::max());
  if (routes.unwrap() == 0) return;
  const auto stream = LaunchKernel::resolve_device(device.unwrap());
  const auto launch = row_scale_grid(routes.unwrap(), width);
  gguf_moe_swiglu_row_scale_kernel<T><<<launch.grid, launch.threads, 0, stream>>>(
      static_cast<const T*>(y.data_ptr()),
      static_cast<const int32_t*>(ids.data_ptr()),
      static_cast<const float*>(scale.data_ptr()),
      static_cast<T*>(out.data_ptr()),
      static_cast<int>(experts.unwrap()),
      static_cast<int>(width));
  CHECK_CUDA(cudaGetLastError());
}

/// \brief out[token] = sum over the token's active routes of weight * scale[expert] * y[route].
/// \param y [tokens * kTopK, n], one row a route. \param ids int32 [tokens, kTopK]: negative = inactive.
/// \param weights fp32 [tokens, kTopK]. \param scale fp32 [experts, n], or [1, n] for every expert.
/// \param out [tokens, n].
template <typename T, int kTopK>
void gguf_moe_sum_row_scale(
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView weights,
    tvm::ffi::TensorView scale,
    tvm::ffi::TensorView out) {
  using namespace host;
  static_assert(sizeof(T) == 2, "bf16 / fp16 outputs");
  static_assert(kTopK >= 1 && kTopK <= kRowScaleMaxTopK, "top-k of the sum");
  auto device = SymbolicDevice{};
  auto routes = SymbolicSize{"routes"};
  auto tokens = SymbolicSize{"tokens"};
  auto experts = SymbolicSize{"experts"};
  auto n = SymbolicSize{"n"};
  TensorMatcher({routes, n}).with_dtype<T>().template with_device<kDLGPU>(device).verify(y);
  TensorMatcher({tokens, kTopK}).with_dtype<int32_t>().with_device(device).verify(ids);
  TensorMatcher({tokens, kTopK}).with_dtype<float>().with_device(device).verify(weights);
  TensorMatcher({experts, n}).with_dtype<float>().with_device(device).verify(scale);
  TensorMatcher({tokens, n}).with_dtype<T>().with_device(device).verify(out);
  const int64_t width = n.unwrap();
  CHECK_HOST(routes.unwrap() == tokens.unwrap() * kTopK);
  CHECK_HOST(width > 0 && width % kRowScaleVec == 0 && width <= std::numeric_limits<int32_t>::max());
  if (tokens.unwrap() == 0) return;
  const auto stream = LaunchKernel::resolve_device(device.unwrap());
  const auto launch = row_scale_grid(tokens.unwrap(), width);
  gguf_moe_sum_row_scale_kernel<T, kTopK><<<launch.grid, launch.threads, 0, stream>>>(
      static_cast<const T*>(y.data_ptr()),
      static_cast<const int32_t*>(ids.data_ptr()),
      static_cast<const float*>(weights.data_ptr()),
      static_cast<const float*>(scale.data_ptr()),
      static_cast<T*>(out.data_ptr()),
      static_cast<int>(experts.unwrap()),
      static_cast<int>(width));
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
