// SPDX-License-Identifier: Apache-2.0
//
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 /
// CC-BY-4.0, Copyright 2026 Morrowmake.
//
// The groups of a layer's cold experts in FITQ's codes, one group a code, for the launches before and
// after the projections: those read a matrix's signs only, so a code is a set of offsets known at launch
// time and not a template argument (a module a NUMBER of groups, whatever their codes).
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/quantization/fitq/fitq.cuh>
#include <sgl_kernel/quantization/fitq/fitq_codes.cuh>

#include <cstdint>
#include <limits>

namespace sglang {
namespace fitq {

// The experts [lo, end) and where their matrices have their signs.
struct SignGroup {
  const char* w13;                        // [experts, 2 matrices: gate, up]
  const char* w2;                         // [experts, 1 matrix]
  int64_t bytes13, out_signs13;           // of a gate or up matrix
  int64_t bytes2, out_signs2, in_signs2;  // of a down matrix
  int lo, end;
  int block2;  // the columns an input rotation of the down matrices ties together
};

template <int kCount>
struct SignGroups {
  SignGroup g[kCount];

  // The group of an expert, or -1.
  __device__ __forceinline__ int find(const int expert) const {
    int at = -1;
#pragma unroll
    for (int i = 0; i < kCount; ++i) {
      if (expert >= g[i].lo && expert < g[i].end) {
        at = i;
      }
    }
    return at;
  }
};

}  // namespace fitq

namespace fitq_groups_detail {

constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();
constexpr int64_t kFirstTwoBits = 1020;  // FITQ 1.0's 2-bit code, whose layout is its own

template <int kGroup>
using Weight = tvm::ffi::TensorView;
template <int kGroup>
using Int = int64_t;

struct Places {
  int64_t out_signs, in_signs, bytes;
};

inline Places places_of(const int64_t type, const int64_t n, const int64_t k) {
  CHECK_HOST(n > 0 && n % fitq::kRowBlock == 0 && k > 0 && k % fitq::kStep == 0 && k <= 32768)
      << "FITQ matrices of " << n << " x " << k;
  if (type == kFirstTwoBits) {
    const fitq::Layout at(static_cast<int>(n), static_cast<int>(k));
    return {at.out_signs, at.in_signs, at.bytes};
  }
  const int code = fitq::code_index(static_cast<int>(type));
  CHECK_HOST(code >= 0) << "no FITQ code has the type number " << type;
  const fitq::CodeLayout at(fitq::kCodes[code].words(), static_cast<int>(n), static_cast<int>(k));
  return {at.out_signs, at.in_signs, at.bytes};
}

inline bool rotates(const int64_t block, const int64_t k) {
  return (block == 128 || block == 256 || block == 512 || block == 1024) && k % block == 0;
}

// w13[g] uint8 [experts, 2 * dim, row bytes], w2[g] uint8 [experts, hidden, row bytes], in the code
// type[g], the first expert of each in first[g] (ascending ranges).
template <int kCount>
fitq::SignGroups<kCount> groups_of(
    const tvm::ffi::TensorView* w13,
    const tvm::ffi::TensorView* w2,
    const int64_t* type,
    const int64_t* first,
    const int64_t* block2,
    host::SymbolicDevice& device,
    const int64_t hidden,
    const int64_t dim) {
  using namespace host;
  fitq::SignGroups<kCount> out{};
  int64_t end = 0;
  for (int i = 0; i < kCount; ++i) {
    const Places at13 = places_of(type[i], dim, hidden);
    const Places at2 = places_of(type[i], hidden, dim);
    auto experts = SymbolicSize{"experts"};
    TensorMatcher({experts, 2 * dim, at13.bytes / dim}).with_dtype<uint8_t>().with_device(device).verify(w13[i]);
    TensorMatcher({experts, hidden, at2.bytes / hidden}).with_dtype<uint8_t>().with_device(device).verify(w2[i]);
    CHECK_HOST(fitq::aligned(w13[i].data_ptr()) && fitq::aligned(w2[i].data_ptr()))
        << "FITQ experts must start on a 16-byte boundary";
    CHECK_HOST(experts.unwrap() > 0 && first[i] >= end && first[i] <= kMaxIndex - experts.unwrap())
        << "the tensors of FITQ codes hold ascending ranges of experts";
    CHECK_HOST(rotates(block2[i], dim)) << "FITQ kernels: an input rotation of " << block2[i] << " of " << dim
                                        << " columns";
    end = first[i] + experts.unwrap();
    out.g[i] = {
        static_cast<const char*>(w13[i].data_ptr()),
        static_cast<const char*>(w2[i].data_ptr()),
        at13.bytes,
        at13.out_signs,
        at2.bytes,
        at2.out_signs,
        at2.in_signs,
        static_cast<int>(first[i]),
        static_cast<int>(end),
        static_cast<int>(block2[i])};
  }
  return out;
}

}  // namespace fitq_groups_detail
}  // namespace sglang
