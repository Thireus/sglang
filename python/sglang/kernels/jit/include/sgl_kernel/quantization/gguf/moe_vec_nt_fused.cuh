// SPDX-License-Identifier: MIT
//
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// GGUF MoE vector projections for weight tensors that include ik_llama.cpp's nibble trellis types
// IQ4_NT (171) and IQ3_NT (172): one tensor of such a type, or several tensors in one launch, each
// of a type of its own. The grids, the walks and the lookup of a block's tensor are those of
// moe_vec_fused.cuh, and a block of another type's tensor is that file's work; a block of these
// types has the body below. It writes the bits of the kernels that serve one tensor (moe_vec_nt.cuh
// for a route, moe_vec_multi_gen.cuh for several routes a CTA): the same decode, products and
// order of the additions.
//
// What differs is when the memory is read. Those kernels add a row's exact columns after its
// blocks: the row's trailer, then the activations the trailer names, two reads one after the other
// behind a loop that is itself 3 (2,304 values) to 5 (5,120 values) reads deep. Here the trailer is
// asked for with the first blocks and the activations with the second ones, so both have come when
// the sum needs them, and a turn of the loop asks for the row's bytes of the next one before its own
// work. The decode is nt_decode.cuh's: the same values in fewer instructions, once for the routes of
// a CTA.
// JIT-only: the AOT build does not include this file.
#pragma once

#include "moe_vec_fused.cuh"
#include "nt_codes.cuh"
#include "nt_decode.cuh"
#include <cstdint>

namespace sglang {
namespace gguf {

// Whether kQuantType is a nibble trellis type.
template <int kQuantType>
inline constexpr bool kMoeVecNt = kVecRowLayout<MoeVecFormat<kQuantType>>;

// A thread's place in a row: the 32 values it takes of a step of 256, and the steps a warp takes
// at once (kStride) further with every `next`.
template <int kCodeBytes>
struct MoeVecNtCursor {
  static constexpr int kUnits = 8;                    // threads a step of 256 values
  static constexpr int kStride = WARP_SIZE / kUnits;  // steps a warp takes at once
  static constexpr int kBlocks = 2 * kStride;         // blocks from one to the next

  const uint32_t* low;   // the code words of the thread's quarter of its block
  const uint8_t* high;   // IQ3_NT: the block's 16 bytes of the high planes
  const uint8_t* scale;  // the block's scale byte
  int left;              // steps from the thread's one to the row's end
  int quarter;           // the quarter of the block the thread takes

  __device__ __forceinline__ MoeVecNtCursor(const char* __restrict__ row, const int ncols) {
    const int step = threadIdx.x / kUnits;
    const int unit = threadIdx.x % kUnits;
    const int block = 2 * step + unit / 4;
    quarter = unit % 4;
    left = ncols / QK_K - step;
    const uint8_t* codes = (const uint8_t*)row + nt::header_bytes(ncols);
    low = (const uint32_t*)codes + (kCodeBytes == 64 ? 16 * block + 4 * quarter : 8 * block + 2 * quarter);
    high = codes + ncols / 4 + 16 * block;
    scale = (const uint8_t*)row + 4 + block;
  }

  __device__ __forceinline__ void next() {
    low += kBlocks * (kCodeBytes == 64 ? 16 : 8);
    high += kBlocks * 16;
    scale += kBlocks;
    left -= kStride;
  }
};

// What the thread reads of the row at the cursor.
template <int kCodeBytes>
struct MoeVecNtBytes {
  nt::Quarter<kCodeBytes> codes;
  uint32_t scale;
};

template <int kCodeBytes>
static __device__ __forceinline__ MoeVecNtBytes<kCodeBytes>
moe_vec_nt_load(const MoeVecNtCursor<kCodeBytes>& at, const bool first) {
  return {nt::load_quarter<kCodeBytes>(at.low, at.high, at.quarter, first), *at.scale};
}

// The thread's values for kN routes: vec_dot_nt_q8_1 (moe_vec_nt.cuh) with the codes decoded once.
// d: the row's float; y[r]: the route's Q8_1 block of the thread's first values (columns
// 16 * quarter .. + 15 of the block; its other values are 64 columns further).
template <int kCodeBytes, int kN>
static __device__ __forceinline__ void moe_vec_nt_add(
    const nt::Tables<kCodeBytes>& tables,
    const MoeVecNtBytes<kCodeBytes>& bytes,
    const int quarter,
    const float d,
    const block_q8_1* const* y,
    float* tmp) {
  uint32_t even[4], odd[4];
  nt::decode_quarter<kCodeBytes>(tables, bytes.codes, even, odd);
  const float s = __fmul_rn(d, nt::q255_of(bytes.scale));
#pragma unroll
  for (int r = 0; r < kN; ++r) {
    const block_q8_1* ya = y[r];
    const block_q8_1* yb = ya + 2;
    const int32_t* qa = (const int*)ya->qs + 4 * (quarter % 2);
    const int32_t* qb = (const int*)yb->qs + 4 * (quarter % 2);
    int sa = 0, sb = 0;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      sa = __dp4a((int)even[m], qa[m], sa);
      sb = __dp4a((int)odd[m], qb[m], sb);
    }
    const float t = __fmaf_rn(__low2float(ya->ds), (float)sa, __fmul_rn(__low2float(yb->ds), (float)sb));
    tmp[r] = __fmaf_rn(s, t, tmp[r]);
  }
}

// The routes sids[0..kN) through the row x of ncols values (moe_vec_multi_gen_routes).
template <typename scalar_t, int kCodeBytes, int kN>
static __device__ __forceinline__ void moe_vec_nt_routes(
    const char* __restrict__ x,
    const void* __restrict__ vy,
    scalar_t* __restrict__ dst,
    const int32_t* __restrict__ sids,
    const int ncols,
    const int nrows,
    const int token_stride,
    const int top_k,
    const int row) {
  using Cursor = MoeVecNtCursor<kCodeBytes>;
  constexpr int kColumnMask = nt::kExactColumns - 1;
  static_assert(nt::kExactColumns == 4, "a thread an exact column");
  // 0: every block of threads of these kernels is flat, which the compiler does not know
  const nt::Tables<kCodeBytes> tables(blockDim.z - 1);
  const float d = *(const float*)x;
  Cursor at(x, ncols);

  // the exact column of this thread (the first four threads of the warp add one each)
  const uint16_t* trailer = (const uint16_t*)(x + nt::row_bytes<kCodeBytes>(ncols) - nt::kExactBytes);
  const uint32_t column = trailer[threadIdx.x & kColumnMask];
  const uint32_t bits = trailer[nt::kExactColumns + (threadIdx.x & kColumnMask)];

  const block_q8_1* y0[kN];
  const block_q8_1* y[kN];
  float tmp[kN];
#pragma unroll
  for (int r = 0; r < kN; ++r) {
    y0[r] = (const block_q8_1*)(((const int*)vy) + (int64_t)(sids[r] / top_k) * token_stride);
    // four Q8_1 blocks of 32 columns a block of codes, two quarters of 16 columns each
    y[r] = y0[r] + 4 * (threadIdx.x / 4) + at.quarter / 2;
    tmp[r] = 0.0f;
  }
  // The row's bytes are asked for one turn of the loop ahead: they come from memory, and a warp that
  // waits for them has the decode of the ones before to do.
  const int quarter = at.quarter;
  int left = at.left;
  MoeVecNtBytes<kCodeBytes> now{}, coming{};
  if (left > 0) {
    now = moe_vec_nt_load(at, threadIdx.x / 4 == 0);
  }
  at.next();
  if (at.left > 0) {
    coming = moe_vec_nt_load(at, false);
  }
  if (left > 0) {
    moe_vec_nt_add<kCodeBytes, kN>(tables, now, quarter, d, y, tmp);
  }

  float activation[kN];
#pragma unroll
  for (int r = 0; r < kN; ++r) {
    const block_q8_1* b = y0[r] + (column >> 5);
    activation[r] = __fmul_rn(__low2float(b->ds), (float)b->qs[column & 31]);
  }

  while (at.left > 0) {
    now = coming;
    at.next();
    if (at.left > 0) {
      coming = moe_vec_nt_load(at, false);
    }
#pragma unroll
    for (int r = 0; r < kN; ++r) {
      y[r] += Cursor::kStride * (QK_K / QK8_1);
    }
    moe_vec_nt_add<kCodeBytes, kN>(tables, now, quarter, d, y, tmp);
  }

  const bool exact = threadIdx.x < nt::kExactColumns && (bits & 0x7fffu) != 0;
  const float value = __uint_as_float(bits << 16);
#pragma unroll
  for (int r = 0; r < kN; ++r) {
    const float with = __fmaf_rn(value, activation[r], tmp[r]);
    float t = exact ? with : tmp[r];
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
      t += SGLANG_SHFL_XOR_SYNC(uint32_t(-1), t, mask);
    }
    if (threadIdx.x == 0) {
      dst[(int64_t)sids[r] * nrows + row] = t;
    }
  }
}

// moe_vec_multi_fused_block (moe_vec_fused.cuh): the block of routes at sids of `expert`, looked
// up from tensor kIndex on, whose type is kType.
template <typename scalar_t, int kRoutes, int kCount, int kIndex, int kType, int... kRest>
static __device__ __forceinline__ void moe_vec_nt_multi_block(
    const MoeVecFusedTensors<kCount>& tensors,
    const int expert,
    const void* __restrict__ vy,
    scalar_t* __restrict__ dst,
    const int32_t* __restrict__ sids,
    const int ncols,
    const int nrows,
    const int token_stride,
    const int top_k,
    const int numel,
    const int row) {
  if constexpr (sizeof...(kRest) > 0) {
    if (expert >= tensors.lo[kIndex + 1]) {
      moe_vec_nt_multi_block<scalar_t, kRoutes, kCount, kIndex + 1, kRest...>(
          tensors, expert, vy, dst, sids, ncols, nrows, token_stride, top_k, numel, row);
      return;
    }
  }
  if constexpr (!kMoeVecNt<kType>) {
    const MoeVecFusedTensors<1> one = {{tensors.weight[kIndex]}, {tensors.lo[kIndex]}, tensors.end};
    moe_vec_multi_fused_block<scalar_t, kRoutes, 1, 0, kType>(
        one, expert, vy, dst, sids, ncols, nrows, token_stride, top_k, numel, row);
  } else {
    constexpr int kCodeBytes = MoeVecFormat<kType>::kBlockBytes / 2;
    const char* x = (const char*)tensors.weight[kIndex] +
                    ((int64_t)(expert - tensors.lo[kIndex]) * nrows + row) * nt::row_bytes<kCodeBytes>(ncols);
    int valid = 0;   // routes of the block
    int prefix = 0;  // leading routes of the block
#pragma unroll
    for (int r = 0; r < kRoutes; ++r) {
      const bool ok = sids[r] >= 0 && sids[r] < numel;
      valid += ok;
      prefix += ok && prefix == r;
    }
    if (prefix == valid) {
#define SGLANG_VEC_NT_CASE(N)                                                                               \
  case N:                                                                                                   \
    if constexpr (N <= kRoutes) {                                                                           \
      moe_vec_nt_routes<scalar_t, kCodeBytes, N>(x, vy, dst, sids, ncols, nrows, token_stride, top_k, row); \
    }                                                                                                       \
    break;
      switch (valid) {
        SGLANG_VEC_NT_CASE(1)
        SGLANG_VEC_NT_CASE(2)
        SGLANG_VEC_NT_CASE(3)
        SGLANG_VEC_NT_CASE(4)
        SGLANG_VEC_NT_CASE(5)
        SGLANG_VEC_NT_CASE(6)
        SGLANG_VEC_NT_CASE(7)
        SGLANG_VEC_NT_CASE(8)
        default:
          break;  // no route in the block
      }
#undef SGLANG_VEC_NT_CASE
      return;
    }
#pragma unroll 1
    for (int r = 0; r < kRoutes; ++r) {
      if (sids[r] >= 0 && sids[r] < numel) {
        moe_vec_nt_routes<scalar_t, kCodeBytes, 1>(x, vy, dst, sids + r, ncols, nrows, token_stride, top_k, row);
      }
    }
  }
}

// moe_vec_multi_fused (moe_vec_fused.cuh) for tensors that include a nibble trellis type.
template <typename scalar_t, int kRoutes, int... kTypes>
static __global__ void moe_vec_nt_multi_fused(
    const MoeVecFusedTensors<sizeof...(kTypes)> tensors,
    const void* __restrict__ vy,
    scalar_t* __restrict__ dst,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_post_padded,
    const int ncols,
    const int nrows,
    const int token_stride,
    const int top_k,
    const int numel,
    const int max_blocks) {
  static_assert(kRoutes == 2 || kRoutes == 4 || kRoutes == 8, "2, 4 or 8 routes a block");
  static_assert((kMoeVecNt<kTypes> || ...), "a list without IQ4_NT and IQ3_NT has moe_vec_fused.cuh");
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= nrows) {
    return;
  }
  const int num_blocks = min(num_post_padded[0] / kRoutes, max_blocks);

  for (int jb = blockIdx.y; jb < num_blocks; jb += gridDim.y) {
    const int expert = expert_ids[jb];
    if (expert < tensors.lo[0] || expert >= tensors.end) {
      continue;
    }
    moe_vec_nt_multi_block<scalar_t, kRoutes, sizeof...(kTypes), 0, kTypes...>(
        tensors, expert, vy, dst, sorted_ids + jb * kRoutes, ncols, nrows, token_stride, top_k, numel, row);
  }
}

// moe_vec_fused_route (moe_vec_fused.cuh): one route of `expert`, looked up from tensor kIndex on.
template <typename scalar_t, int kCount, int kIndex, int kType, int... kRest>
static __device__ __forceinline__ void moe_vec_nt_route(
    const MoeVecFusedTensors<kCount>& tensors,
    const int expert,
    const void* __restrict__ vy,
    scalar_t* __restrict__ dst,
    const int32_t* __restrict__ route,
    const int ncols,
    const int nrows,
    const int token_stride,
    const int top_k,
    const int row) {
  if constexpr (sizeof...(kRest) > 0) {
    if (expert >= tensors.lo[kIndex + 1]) {
      moe_vec_nt_route<scalar_t, kCount, kIndex + 1, kRest...>(
          tensors, expert, vy, dst, route, ncols, nrows, token_stride, top_k, row);
      return;
    }
  }
  if constexpr (!kMoeVecNt<kType>) {
    const MoeVecFusedTensors<1> one = {{tensors.weight[kIndex]}, {tensors.lo[kIndex]}, tensors.end};
    moe_vec_fused_route<scalar_t, 1, 0, kType>(one, expert, vy, dst, route, ncols, nrows, token_stride, top_k, row);
  } else {
    constexpr int kCodeBytes = MoeVecFormat<kType>::kBlockBytes / 2;
    const char* x = (const char*)tensors.weight[kIndex] +
                    ((int64_t)(expert - tensors.lo[kIndex]) * nrows + row) * nt::row_bytes<kCodeBytes>(ncols);
    moe_vec_nt_routes<scalar_t, kCodeBytes, 1>(x, vy, dst, route, ncols, nrows, token_stride, top_k, row);
  }
}

// moe_vec_fused (moe_vec_fused.cuh) for tensors that include a nibble trellis type.
template <typename scalar_t, int... kTypes>
static __global__ void moe_vec_nt_fused(
    const MoeVecFusedTensors<sizeof...(kTypes)> tensors,
    const void* __restrict__ vy,
    scalar_t* __restrict__ dst,
    const int32_t* __restrict__ topk_ids,
    const int top_k,
    const int ncols,
    const int nrows,
    const int token_stride) {
  static_assert((kMoeVecNt<kTypes> || ...), "a list without IQ4_NT and IQ3_NT has moe_vec_fused.cuh");
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= nrows) {
    return;
  }
  const int32_t route = blockIdx.z;
  const int expert = topk_ids[route];
  if (expert < 0) {
    if (threadIdx.x == 0) {
      dst[(int64_t)route * nrows + row] = scalar_t(0.0f);
    }
    return;
  }
  if (expert < tensors.lo[0] || expert >= tensors.end) {
    return;
  }
  moe_vec_nt_route<scalar_t, sizeof...(kTypes), 0, kTypes...>(
      tensors, expert, vy, dst, &route, ncols, nrows, token_stride, top_k, row);
}

}  // namespace gguf
}  // namespace sglang
