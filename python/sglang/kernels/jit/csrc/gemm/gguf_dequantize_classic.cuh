// SPDX-License-Identifier: Apache-2.0
//
// The dequantise kernel of gguf_dequantize.cuh on ggml's classic types (formats in
// gguf/dequant/classic.cuh): a dense layer of such a type dequantises its matrix into a buffer
// it holds, with the prebuilt dequantiser's bits. A module of its own, so that the modules of
// the ik types keep their sources. A thread's 8 values leave in 16-byte stores when the output
// is on a 16-byte address (the scratch is): past the types' limits the whole model's matrices
// are written at every prefill batch, and 2-byte stores 16 bytes apart across a warp take
// several times the store transactions.
#pragma once

#include <sgl_kernel/quantization/gguf/dequant/classic.cuh>

#include "gguf_dequantize.cuh"
#include <cstdint>
#include <limits>

namespace sglang {

template <typename scalar_t, int kQuantType, bool kVector>
__global__ void __launch_bounds__(kGgufDequantizeThreads) gguf_dequantize_classic_kernel(
    const uint8_t* __restrict__ weight,
    scalar_t* __restrict__ output,
    const int64_t units,
    const int64_t units_per_row,
    const int64_t row_bytes) {
  using namespace device;
  using Format = gguf::dequant::Format<kQuantType>;
  constexpr int kUnit = gguf::dequant::kUnit;
  constexpr int kUnitsPerBlock = Format::kBlock / kUnit;

  const int64_t g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= units) return;
  const int64_t r = g / units_per_row;
  const int c = static_cast<int>(g - r * units_per_row);
  const uint8_t* row = weight + r * row_bytes;
  const uint8_t* blk = row + Format::kRowMeta + static_cast<int64_t>(c / kUnitsPerBlock) * Format::kBlockBytes;

  float v[kUnit];
  Format::unit(row, blk, c % kUnitsPerBlock, v);

  scalar_t* out = output + g * kUnit;
  if constexpr (kVector) {
    constexpr int kVectors = kUnit * static_cast<int>(sizeof(scalar_t)) / 16;
    static_assert(kVectors * 16 == kUnit * static_cast<int>(sizeof(scalar_t)), "a unit is whole 16-byte stores");
    alignas(16) scalar_t packed[kUnit];
#pragma unroll
    for (int i = 0; i < kUnit; ++i) {
      packed[i] = cast<scalar_t>(v[i]);
    }
#pragma unroll
    for (int j = 0; j < kVectors; ++j) {
      reinterpret_cast<uint4*>(out)[j] = reinterpret_cast<const uint4*>(packed)[j];
    }
  } else {
#pragma unroll
    for (int i = 0; i < kUnit; ++i) {
      out[i] = cast<scalar_t>(v[i]);
    }
  }
}

/// \brief gguf_dequantize for a classic type: the same contract (uint8 [rows, row_bytes] -> [rows, columns]
/// in scalar_t, every value written), with 16-byte stores when the output's address allows them.
template <typename scalar_t, int kQuantType>
void gguf_dequantize_classic(tvm::ffi::TensorView weight, tvm::ffi::TensorView output) {
  using namespace host;
  using Format = gguf::dequant::Format<kQuantType>;
  constexpr int kUnit = gguf::dequant::kUnit;
  static_assert(Format::kBlock % kUnit == 0, "a block is a whole number of units");

  auto device = SymbolicDevice{};
  auto rows = SymbolicSize{"rows"};
  auto row_bytes = SymbolicSize{"row_bytes"};
  auto columns = SymbolicSize{"columns"};
  TensorMatcher({rows, row_bytes}).with_dtype<uint8_t>().template with_device<kDLGPU>(device).verify(weight);
  TensorMatcher({rows, columns}).with_dtype<scalar_t>().with_device(device).verify(output);

  const int64_t n = rows.unwrap();
  const int64_t k = columns.unwrap();
  CHECK_HOST(k > 0 && k % Format::kBlock == 0) << "GGUF type " << kQuantType << ": a row of " << k
                                               << " values is not a whole number of blocks of " << Format::kBlock;
  const int64_t expected = Format::kRowMeta + k / Format::kBlock * Format::kBlockBytes;
  CHECK_HOST(row_bytes.unwrap() == expected) << "GGUF type " << kQuantType << ": " << row_bytes.unwrap()
                                             << " bytes a row, expected " << expected << " for " << k << " values";
  if (n == 0) return;

  const int64_t units_per_row = k / kUnit;
  CHECK_HOST(n <= std::numeric_limits<int64_t>::max() / units_per_row);
  const int64_t units = n * units_per_row;
  const int64_t blocks = (units + kGgufDequantizeThreads - 1) / kGgufDequantizeThreads;
  CHECK_HOST(blocks <= std::numeric_limits<int32_t>::max())
      << "GGUF dequantise: the matrix is too large for one launch";

  const auto stream = LaunchKernel::resolve_device(device.unwrap());
  const bool vector = reinterpret_cast<uintptr_t>(output.data_ptr()) % 16 == 0;
  LaunchKernel(dim3(static_cast<unsigned>(blocks), 1, 1), dim3(kGgufDequantizeThreads, 1, 1), stream)(
      vector ? gguf_dequantize_classic_kernel<scalar_t, kQuantType, true>
             : gguf_dequantize_classic_kernel<scalar_t, kQuantType, false>,
      static_cast<const uint8_t*>(weight.data_ptr()),
      static_cast<scalar_t*>(output.data_ptr()),
      units,
      units_per_row,
      row_bytes.unwrap());
}

}  // namespace sglang
