// SPDX-License-Identifier: MIT
//
// SiLU-and-multiply of a GGUF MoE layer's gate/up output, written as the Q8_1 rows the down
// projection reads: one launch where silu_and_mul (elementwise/activation.cuh) and quantize_q8_1
// (quantization/gguf/quantize_q8_1.cuh) take two, for the rows of the active routes only.
//
// A value is silu_and_mul's: the same expression on the same functions, whose PTX does not depend
// on the build's flags (sgl_kernel/activation.cuh), rounded to the dtype as it was stored. A block
// is the one quantize_q8_1 makes of 32 of them: d = amax / 127, q = round(v / d), and the block's
// sum as d times the sum of its 32 int8 values (an integer sum: exact in any order).
//
// The clamped SwiGLU of a hot/cold layer has a kernel of its own (gguf_moe_cold_swiglu_q8.cuh). The
// padding blocks of a row (a width that is not a multiple of 512) are left alone: the projection
// reads the blocks of its columns only.
#pragma once

#include <sgl_kernel/quantization/gguf/ggml-common.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace sglang {

// Values a thread holds, and the neighbouring threads that share a Q8_1 block of 32.
constexpr int kMoeSwigluQ8Values = 4;
constexpr int kMoeSwigluQ8Lanes = QK8_1 / kMoeSwigluQ8Values;
static_assert(sizeof(block_q8_1) == 9 * sizeof(int32_t), "a Q8_1 block is 9 words");

struct MoeSwigluQ8Params {
  const void* __restrict__ input;
  int32_t* __restrict__ quantized;
  const int32_t* __restrict__ ids;
  uint32_t vecs;  // vectors of kMoeSwigluQ8Values a row of the result
  uint32_t rows;
  uint32_t q_stride;  // int32 words a row of `quantized`
};

// The largest grid: with at most this many rows every row has a CTA of its own.
constexpr uint32_t kMoeSwigluQ8MaxGrid = 4096;

// grid (min(rows, kMoeSwigluQ8MaxGrid)), block (a multiple of 32 threads). Every thread of a warp
// runs every pass, so the shuffles always see their partners (a thread past the row's width holds
// zeros and stores nothing).
template <typename T, bool kUsePDL>
__global__ __launch_bounds__(1024, 2) void gguf_moe_swiglu_q8_kernel(const __grid_constant__ MoeSwigluQ8Params params) {
  using namespace device;
  static_assert(sizeof(T) == 2, "only fp16/bf16 supported");
  using vec_t = AlignedVector<T, kMoeSwigluQ8Values>;

  const uint32_t passes = (params.vecs + blockDim.x - 1) / blockDim.x;
  const uint32_t lane = threadIdx.x % kMoeSwigluQ8Lanes;  // the thread's place in its block
  PDLWaitPrimary<kUsePDL>();
  const void* input = assume_global(params.input);

  for (uint32_t row = blockIdx.x; row < params.rows; row += gridDim.x) {
    if (params.ids[row] < 0) {
      continue;  // not an active route: nothing reads this row
    }
    const uint64_t gate_row = static_cast<uint64_t>(row) * 2 * params.vecs;
    for (uint32_t pass = 0; pass < passes; ++pass) {
      const uint32_t vec_id = pass * blockDim.x + threadIdx.x;
      const bool live = vec_id < params.vecs;
      float v[kMoeSwigluQ8Values];
      if (live) {
        vec_t gate, up;
        gate.load(input, gate_row + vec_id);
        up.load(input, gate_row + params.vecs + vec_id);
#pragma unroll
        for (int i = 0; i < kMoeSwigluQ8Values; ++i) {
          v[i] = cast<fp32_t>(cast<T>(activation::silu<true>(cast<fp32_t>(gate[i])) * cast<fp32_t>(up[i])));
        }
      } else {
#pragma unroll
        for (int i = 0; i < kMoeSwigluQ8Values; ++i) {
          v[i] = 0.0f;
        }
      }

      float amax = 0.0f;
#pragma unroll
      for (int i = 0; i < kMoeSwigluQ8Values; ++i) {
        amax = fmaxf(amax, fabsf(v[i]));
      }
#pragma unroll
      for (int mask = kMoeSwigluQ8Lanes / 2; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
      }
      const float d = amax / 127;
      uint32_t words[kMoeSwigluQ8Values / 4] = {0u};
      int32_t qsum = 0;
#pragma unroll
      for (int i = 0; i < kMoeSwigluQ8Values; ++i) {
        const int8_t q = amax == 0.0f ? 0 : roundf(v[i] / d);
        words[i / 4] |= static_cast<uint32_t>(static_cast<uint8_t>(q)) << (8 * (i % 4));
        qsum += q;
      }
#pragma unroll
      for (int mask = kMoeSwigluQ8Lanes / 2; mask > 0; mask >>= 1) {
        qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, mask);
      }
      if (live) {
        int32_t* block = params.quantized + static_cast<uint64_t>(row) * params.q_stride +
                         static_cast<uint64_t>(vec_id / kMoeSwigluQ8Lanes) * 9;
#pragma unroll
        for (int i = 0; i < kMoeSwigluQ8Values / 4; ++i) {
          block[1 + (kMoeSwigluQ8Values / 4) * lane + i] = static_cast<int32_t>(words[i]);
        }
        if (lane == 0) {
          const float sum = d * static_cast<float>(qsum);
          block[0] = static_cast<int32_t>(
              static_cast<uint32_t>(__half_as_ushort(__float2half(d))) |
              (static_cast<uint32_t>(__half_as_ushort(__float2half(sum))) << 16));
        }
      }
    }
  }
}

/// \brief The Q8_1 rows of silu(gate) * up for the rows whose id is >= 0.
/// \param input [rows, 2 * M], bf16 / fp16 (gate then up).
/// \param quantized int32 [rows, padded M / 32 * 9] (the vector kernels' Q8_1 rows); the blocks of the
///        columns of a row with a non-negative id are written.
/// \param ids int32 [rows]: the expert of each route (negative: inactive). Not an output of the
///        launch in front of this one: it is read without waiting for that launch.
template <typename T, bool kUsePDL>
void gguf_moe_swiglu_q8(tvm::ffi::TensorView input, tvm::ffi::TensorView quantized, tvm::ffi::TensorView ids) {
  using namespace host;

  auto device = SymbolicDevice{};
  auto M = SymbolicSize{"rows"};
  auto D = SymbolicSize{"gate_up_dim"};
  auto Q = SymbolicSize{"quantized_words"};
  device.set_options<kDLGPU>();
  TensorMatcher({M, D})
      .with_dtype<T>()
      .with_device(device)
      .ensure_alignment(kMoeSwigluQ8Values * sizeof(T))
      .verify(input);
  TensorMatcher({M, Q}).with_dtype<int32_t>().with_device(device).verify(quantized);
  TensorMatcher({M}).with_dtype<int32_t>().with_device(device).verify(ids);
  const int64_t columns = D.unwrap() / 2;
  RuntimeCheck(D.unwrap() % (2 * QK8_1) == 0 && columns > 0, "gate and up must be whole Q8_1 blocks of 32 values");
  RuntimeCheck(columns <= std::numeric_limits<int32_t>::max() - 511, "too many columns");
  RuntimeCheck(
      Q.unwrap() == (columns + 511) / 512 * 512 / 32 * 9, "quantized must hold padded columns / 32 * 9 words a row");
  RuntimeCheck(M.unwrap() <= std::numeric_limits<int32_t>::max(), "too many rows");
  const auto rows = static_cast<uint32_t>(M.unwrap());
  if (rows == 0) return;
  const auto vecs = static_cast<uint32_t>(columns / kMoeSwigluQ8Values);

  const auto params = MoeSwigluQ8Params{
      .input = input.data_ptr(),
      .quantized = static_cast<int32_t*>(quantized.data_ptr()),
      .ids = static_cast<const int32_t*>(ids.data_ptr()),
      .vecs = vecs,
      .rows = rows,
      .q_stride = static_cast<uint32_t>(Q.unwrap()),
  };
  LaunchKernel(std::min(rows, kMoeSwigluQ8MaxGrid), std::min((vecs + 31u) / 32u * 32u, 1024u), device.unwrap())
      .enable_pdl(kUsePDL)(gguf_moe_swiglu_q8_kernel<T, kUsePDL>, params);
}

}  // namespace sglang
