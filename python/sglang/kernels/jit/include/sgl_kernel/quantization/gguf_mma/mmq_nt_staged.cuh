// SPDX-License-Identifier: MIT
//
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// The staged GGUF MoE MMQ kernel (mmq_staged.cuh) for ik_llama.cpp's nibble trellis types IQ4_NT
// (171) and IQ3_NT (172), alone or beside tensors of other types in one launch
// (mmq_staged_fused.cuh). The template of the other types copies a tile out of a row that is a
// header and whole blocks; a row of these types is not (gguf/nt_codes.cuh), so its copy is
// described here. The rest is the template's: the grid, the 16 warps of a CTA, the activations in
// shared memory, the products (vec_dot_q8_0_q8_1_mma_staged) and their order. The codes decode to
// the values the 16-route kernel's tile holds (mmq_nt.cuh), the sums of a tile start from the exact
// columns of its rows as they do there, and the bits of an output are that kernel's.
//
// The staged copy of a tile, for the 256 values kb0 of a row (its blocks 2 kb0 and 2 kb0 + 1):
//   - the code bytes the two blocks hold and the 4 bytes before them (the word before a row's
//     first code word is its header's last one). IQ4_NT: 128 + 4 bytes. IQ3_NT: 64 + 4 bytes of
//     the low planes, and 32 + 12 bytes of the high planes (a block's first symbols read two of
//     the 16 high-plane bytes of the block before; for a row's first block these 12 bytes are
//     codes of the low planes, which the decode drops for the row's start state);
//   - the two scale bytes, in the 16 bytes that hold them (a row starts on 4 bytes, so an even
//     address is not the last byte of such a vector).
// Every piece keeps its memory address modulo 16 (cp.async takes aligned vectors), in a slot of
// whole vectors a row: 160 bytes for both types. The float of a row does not move along K: it is
// read once. The decode (gguf/nt_decode.cuh) reads no table: the unpack makes no global load.
#pragma once

#include <sgl_kernel/quantization/gguf/nt_codes.cuh>
#include <sgl_kernel/quantization/gguf/nt_decode.cuh>
#include <sgl_kernel/quantization/gguf_mma/mmq_nt.cuh>
#include <sgl_kernel/quantization/gguf_mma/mmq_staged_fused.cuh>

#include <algorithm>
#include <cstdint>

namespace sglang {
namespace gguf_mma {

// The code bytes a block of the nibble trellis type kType holds; 0: another type.
template <int kType>
inline constexpr int kNtCodeBytes = kType == GGML_TYPE_IQ4_NT_ID   ? 64
                                    : kType == GGML_TYPE_IQ3_NT_ID ? 48
                                                                   : 0;

// The staged copy of a tile of a type of kCodeBytes code bytes a block.
template <int kCodeBytes>
struct MmqNtStage {
  static_assert(kCodeBytes == 64 || kCodeBytes == 48, "IQ4_NT has 64 code bytes a block, IQ3_NT 48");
  static constexpr bool kPlanes = kCodeBytes == 48;   // the codes sit in two planes
  static constexpr int kStep = kPlanes ? 64 : 128;    // bytes of codes (of the low planes) a step of 256 values
  static constexpr int kHighStep = kPlanes ? 32 : 0;  // bytes of the high planes a step
  static constexpr int kBefore = 4;                   // bytes copied before a step's codes
  static constexpr int kHighBefore = 12;              // and before its bytes of the high planes
  static constexpr int kCodeVecs = pad_to(kStep + kBefore + 12, kStVecBytes) / kStVecBytes;  // from any 4-byte address
  static constexpr int kHighVecs = kPlanes ? pad_to(kHighStep + kHighBefore + 12, kStVecBytes) / kStVecBytes : 0;
  static constexpr int kRowVecs = kCodeVecs + kHighVecs + 1;  // the last one: the scale bytes
  static constexpr int kRowBytes = kRowVecs * kStVecBytes;
  static constexpr int kStageWords = kMmqY * kRowBytes / 4;
};

// The shared memory of a CTA in words: ids_dst + ids_src, the rows' floats, two staged tiles, the
// y tile of both halves, the x tile.
template <int kCodeBytes, int kWide>
constexpr __host__ __device__ int mmq_nt_staged_words() {
  return 2 * kWide + kMmqY + 2 * MmqNtStage<kCodeBytes>::kStageWords + 2 * kWide * kTileYK + kMmqY * kTileXK_Q8_0;
}

// Where the pieces of row `row` (its first byte) for the 256 values kb0 start, before the bytes
// copied ahead of them. header: nt::header_bytes(K), blocks: K / 128.
template <int kCodeBytes>
static __device__ __forceinline__ uintptr_t mmq_nt_codes_addr(const uintptr_t row, const int header, const int kb0) {
  using Stage = MmqNtStage<kCodeBytes>;
  return row + header + kb0 * Stage::kStep - Stage::kBefore;
}
template <int kCodeBytes>
static __device__ __forceinline__ uintptr_t
mmq_nt_high_addr(const uintptr_t row, const int header, const int blocks, const int kb0) {
  using Stage = MmqNtStage<kCodeBytes>;
  return row + header + 32 * blocks + kb0 * Stage::kHighStep - Stage::kHighBefore;
}

// Issue the copies of tile kb0 into a staging buffer: piece `piece` of row i to the vector
// kRowVecs * i + piece. The caller closes the group. A thread takes one vector of a row in each of
// three turns, four threads a row in the first two and two in the last, so what a turn copies is
// known when it is compiled: the vectors a region holds from any start are copied without a test,
// IQ3_NT's last one of the high planes only where the region reaches it. Every vector holds a byte
// of the row it is copied for, so with the tensor on a 16-byte boundary and its experts whole
// vectors (the host entry checks both) none leaves the tensor.
template <int kCodeBytes, bool need_check>
static __device__ __forceinline__ void mmq_nt_stage_copy_x(
    const char* __restrict__ xt,
    char* __restrict__ stage,
    const int kb0,
    const int i_max,
    const int stride,
    const int header,
    const int blocks) {
  using Stage = MmqNtStage<kCodeBytes>;
  static_assert(kMmqY == kStThreads / 4 && Stage::kRowVecs == 10, "ten vectors a row in three turns");
  static_assert(
      kStVecBytes * (Stage::kCodeVecs - 1) < Stage::kStep + Stage::kBefore &&
          (!Stage::kPlanes || kStVecBytes * (Stage::kHighVecs - 2) < Stage::kHighStep + Stage::kHighBefore),
      "the vectors copied without a test hold a byte of their region from any start");
  constexpr uintptr_t kLow = kStVecBytes - 1;
  const int tid = threadIdx.y * kWarpSize + threadIdx.x;

  // the first 16-byte vector of the code bytes and of the bytes of the high planes of row i
  const auto codes_of = [&](const int i) {
    return mmq_nt_codes_addr<kCodeBytes>((uintptr_t)xt + (uintptr_t)((int64_t)i * stride), header, kb0) & ~kLow;
  };
  const auto high_of = [&](const int i) {
    return mmq_nt_high_addr<kCodeBytes>((uintptr_t)xt + (uintptr_t)((int64_t)i * stride), header, blocks, kb0);
  };

  {
    const int i = tid / 4;
    if (!need_check || i <= i_max) {
      char* slot = stage + i * Stage::kRowBytes;
      const int t = tid % 4;
      const uintptr_t codes = codes_of(i);
      // turn 1: vectors 0 .. 3 of the code bytes
      mmq_staged_cp_async_16(slot + kStVecBytes * t, (const void*)(codes + kStVecBytes * t));
      // turn 2: vectors 4 .. 7 of the row's ten
      uintptr_t from = codes + kStVecBytes * (4 + t);
      if constexpr (Stage::kPlanes) {
        static_assert(!Stage::kPlanes || Stage::kCodeVecs == 5, "one of code bytes, three of the high planes");
        from = t == 0 ? from : (high_of(i) & ~kLow) + kStVecBytes * (t - 1);
      }
      mmq_staged_cp_async_16(slot + kStVecBytes * (4 + t), (const void*)from);
    }
  }
  if (tid < 2 * kMmqY) {
    const int i = tid / 2;
    if (!need_check || i <= i_max) {
      char* slot = stage + i * Stage::kRowBytes;
      if (tid % 2 == 0) {
        // turn 3: vector 8, the last of the code bytes or of the bytes of the high planes
        if constexpr (Stage::kPlanes) {
          const uintptr_t high = high_of(i);
          if (kStVecBytes * (Stage::kHighVecs - 1) < (int)(high & kLow) + Stage::kHighStep + Stage::kHighBefore) {
            mmq_staged_cp_async_16(
                slot + kStVecBytes * 8, (const void*)((high & ~kLow) + kStVecBytes * (Stage::kHighVecs - 1)));
          }
        } else {
          mmq_staged_cp_async_16(slot + kStVecBytes * 8, (const void*)(codes_of(i) + kStVecBytes * 8));
        }
      } else {
        // and vector 9, the one that holds the two scale bytes
        const uintptr_t scales = (uintptr_t)xt + (uintptr_t)((int64_t)i * stride) + 4 + 2 * kb0;
        mmq_staged_cp_async_16(slot + kStVecBytes * 9, (const void*)(scales & ~kLow));
      }
    }
  }
}

// load_tiles_nt (mmq_nt.cuh) on the staged copy of tile kb0, the 16 warps sharing the rows.
template <int kCodeBytes, bool need_check>
static __device__ __forceinline__ void mmq_nt_stage_unpack(
    const gguf::nt::Tables<kCodeBytes>& tables,
    const char* __restrict__ xt,
    const char* __restrict__ stage,
    const float* __restrict__ row_scale,
    int* __restrict__ x_tile,
    const int kb0,
    const int i_max,
    const int stride,
    const int header,
    const int blocks) {
  namespace nt = gguf::nt;
  using Stage = MmqNtStage<kCodeBytes>;
  constexpr uintptr_t kLow = kStVecBytes - 1;
  float* x_df = (float*)(x_tile + 2 * kTileNeK);

  const int kqsx = threadIdx.x / 4;
  const int half = kqsx / 4;
  const int quarter = kqsx % 4;
  const bool first = kb0 == 0 && half == 0;

#pragma unroll
  for (int i0 = 0; i0 < kMmqY; i0 += 4 * kStWarps) {
    int i = i0 + 4 * threadIdx.y + threadIdx.x % 4;
    if (need_check) {
      i = min(i, i_max);
    }
    const uintptr_t row = (uintptr_t)xt + (uintptr_t)((int64_t)i * stride);
    const char* slot = stage + i * Stage::kRowBytes;
    const char* codes = slot + (mmq_nt_codes_addr<kCodeBytes>(row, header, kb0) & kLow) + Stage::kBefore;
    const char* high = slot + kStVecBytes * Stage::kCodeVecs + Stage::kHighBefore;
    if constexpr (Stage::kPlanes) {
      high += mmq_nt_high_addr<kCodeBytes>(row, header, blocks, kb0) & kLow;
    }
    // a block's code words (IQ3_NT: of its low plane), four quarters of a thread each
    constexpr int kBlockWords = Stage::kStep / 8;
    StVec16 even, odd;
    nt::decode_quarter<kCodeBytes>(
        tables,
        (const uint32_t*)codes + kBlockWords * half + kBlockWords / 4 * quarter,
        (const uint8_t*)high + 16 * half,
        quarter,
        first,
        even.w,
        odd.w);
    int* qs = x_tile + i * kTileXK_Q8_0 + 32 * half + 4 * quarter;
    *(StVec16*)qs = even;
    *(StVec16*)(qs + 16) = odd;

    const uint8_t* scales = (const uint8_t*)(slot + kStVecBytes * (Stage::kRowVecs - 1) + ((row + 4 + 2 * kb0) & kLow));
    x_df[i * kTileXK_Q8_0 + kqsx] = __fmul_rn(row_scale[i], nt::q255_of(scales[half]));
  }
}

// mmq_nt_begin (mmq_nt.cuh) for the column groups of this warp (vec_dot_q8_0_q8_1_mma_staged's
// sharing): the sums of the tile's outputs start from the exact columns of their rows, in the same
// order from zero. scratch: the x tile's memory; every thread of the CTA calls it, and a barrier
// follows before the first unpack writes that memory.
template <int kCodeBytes, int kGroups, bool need_check>
static __device__ __forceinline__ void mmq_nt_stage_begin(
    const char* __restrict__ xt,
    const int stride,
    const int i_max,
    const int* __restrict__ y,
    const int nrows_y,
    const int* __restrict__ ids_src,
    int* __restrict__ scratch,
    float* __restrict__ sum) {
  namespace nt = gguf::nt;
  typedef tile<16, 8, int> tile_C;
  constexpr int kMine = (kGroups + 1) / 2;
  constexpr int kColumns = kGroups * kWideGroup;
  static_assert(nt::kExactColumns == 4, "four exact columns a row");
  static_assert(5 * kMmqY + 4 * kColumns <= kMmqY * kTileXK_Q8_0, "the staging fits the x tile");

  StFloat4* values = (StFloat4*)scratch;  // [kMmqY]: a row's exact values, 0 where it has none
  int* same = scratch + 4 * kMmqY;        // [kMmqY]: the row names the first row's columns
  float* acts = (float*)(same + kMmqY);   // [kColumns][4]: a column's activations of those columns

  const int tid = threadIdx.y * kWarpSize + threadIdx.x;
  const nt::Exact first = nt::load_exact(xt, stride);
  if (tid < kMmqY) {
    const int row = need_check ? min(tid, i_max) : tid;
    const nt::Exact e = nt::load_exact(xt + (int64_t)row * stride, stride);
    StFloat4 v;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      v.f[c] = e.has(c) ? e.value(c) : 0.0f;
    }
    values[tid] = v;
    same[tid] = e.w[0] == first.w[0] && e.w[1] == first.w[1];
  }
  static_assert(4 * kColumns <= kStThreads, "an activation a thread");
  if (tid < 4 * kColumns) {
    acts[tid] = mmq_nt_activation(y, nrows_y, ids_src[tid / 4], first.column(tid % 4));
  }
  __syncthreads();

  const int part = threadIdx.y / kNWarps;
  const int i0 = (threadIdx.y % kNWarps) * tile_C::I;
#pragma unroll
  for (int n = 0; n < kMine; ++n) {
    const int group = 2 * n + part;
#pragma unroll
    for (int l = 0; l < tile_C::ne; ++l) {
      float e = 0.0f;
      if (group < kGroups) {
        const int j = group * kWideGroup + tile_C::get_j(l);
        const int i = i0 + tile_C::get_i(l);
        if (same[i]) {
          const StFloat4 v = values[i];
          const StFloat4 a = *(const StFloat4*)(acts + 4 * j);
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            e = __fmaf_rn(v.f[c], a.f[c], e);
          }
        } else {
          const int row = need_check ? min(i, i_max) : i;
          const nt::Exact own = nt::load_exact(xt + (int64_t)row * stride, stride);
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const float value = own.has(c) ? own.value(c) : 0.0f;
            e = __fmaf_rn(value, mmq_nt_activation(y, nrows_y, ids_src[j], own.column(c)), e);
          }
        }
      }
      sum[n * tile_C::ne + l] = e;
    }
  }
}

// mmq_stage_block (mmq_staged.cuh) with two staging buffers, for these rows. The copies of the
// first tile are on their way while the sums start from the exact columns.
template <typename scalar_t, int kCodeBytes, int kWide, int kGroups, bool need_check>
static __device__ __forceinline__ void mmq_nt_stage_block(
    const char* __restrict__ xt,
    const int* __restrict__ y,
    const int* __restrict__ ids_dst,
    const int* __restrict__ ids_src,
    const float* __restrict__ row_scale,
    char* __restrict__ stage,
    int* __restrict__ tile_y,
    int* __restrict__ tile_x,
    scalar_t* __restrict__ out,
    const int ncols_x,
    const int nrows_x,
    const int stride_row_x,
    const int nrows_y,
    const int tile_x_max_i) {
  namespace nt = gguf::nt;
  typedef tile<16, 8, int> tile_C;
  constexpr int kMine = (kGroups + 1) / 2;
  constexpr int kStageBytes = MmqNtStage<kCodeBytes>::kStageWords * 4;
  const int steps = ncols_x / QK_K;
  const int blocks = ncols_x / nt::kBlock;
  const int header = static_cast<int>(nt::header_bytes(ncols_x));
  // 0: the kernel's block is (32, 16, 1), which the compiler does not know
  const nt::Tables<kCodeBytes> tables(blockDim.z - 1);

  float sum[kMine * tile_C::ne];

  if constexpr (kGroups <= kWide / (2 * kWideGroup)) {
    // At most half the columns in use: the activations travel one tile ahead with the packed rows.
    constexpr int kHalfWords = (kWide / 2) * kTileYK;
    mmq_nt_stage_copy_x<kCodeBytes, need_check>(xt, stage, 0, tile_x_max_i, stride_row_x, header, blocks);
    mmq_staged_copy_y<kGroups>(y, ids_src, tile_y, 0, nrows_y, kHalfWords);
    mmq_staged_cp_async_commit();
    mmq_nt_stage_begin<kCodeBytes, kGroups, need_check>(
        xt, stride_row_x, tile_x_max_i, y, nrows_y, ids_src, tile_x, sum);
    mmq_staged_cp_async_wait<0>();

    __syncthreads();  // every thread's copies of the first tile have landed, the scratch is read

    for (int kb0 = 0; kb0 < steps; ++kb0) {
      const char* cur = stage + (kb0 & 1) * kStageBytes;
      const int* y_cur = tile_y + (kb0 & 1) * 2 * kHalfWords;
      if (kb0 + 1 < steps) {
        // the next tile, into the buffers the previous one left
        const int other = (kb0 + 1) & 1;
        mmq_nt_stage_copy_x<kCodeBytes, need_check>(
            xt, stage + other * kStageBytes, kb0 + 1, tile_x_max_i, stride_row_x, header, blocks);
        mmq_staged_copy_y<kGroups>(y, ids_src, tile_y + other * 2 * kHalfWords, kb0 + 1, nrows_y, kHalfWords);
        mmq_staged_cp_async_commit();
      }

      mmq_nt_stage_unpack<kCodeBytes, need_check>(
          tables, xt, cur, row_scale, tile_x, kb0, tile_x_max_i, stride_row_x, header, blocks);

      __syncthreads();

      vec_dot_q8_0_q8_1_mma_staged<kGroups>(tile_x, y_cur, sum, 0);
      vec_dot_q8_0_q8_1_mma_staged<kGroups>(tile_x, y_cur + kHalfWords, sum, kTileNeK);

      if (kb0 + 1 < steps) {
        mmq_staged_cp_async_wait<0>();
      }

      __syncthreads();  // the products have read the x tile; the next tile has landed
    }
  } else {
    StVec16 regs_y[mmq_staged_y_regs<kGroups>()];

    mmq_nt_stage_copy_x<kCodeBytes, need_check>(xt, stage, 0, tile_x_max_i, stride_row_x, header, blocks);
    mmq_staged_cp_async_commit();
    mmq_staged_fetch_y<kGroups>(y, ids_src, regs_y, 0, nrows_y);
    mmq_nt_stage_begin<kCodeBytes, kGroups, need_check>(
        xt, stride_row_x, tile_x_max_i, y, nrows_y, ids_src, tile_x, sum);
    mmq_staged_cp_async_wait<0>();
    mmq_staged_store_y<kGroups, kWide>(tile_y, regs_y);

    __syncthreads();

    for (int kb0 = 0; kb0 < steps; ++kb0) {
      const char* cur = stage + (kb0 & 1) * kStageBytes;
      if (kb0 + 1 < steps) {
        // the next tile's packed rows, and its activations into registers (stored after the products)
        mmq_nt_stage_copy_x<kCodeBytes, need_check>(
            xt, stage + ((kb0 + 1) & 1) * kStageBytes, kb0 + 1, tile_x_max_i, stride_row_x, header, blocks);
        mmq_staged_cp_async_commit();
        mmq_staged_fetch_y<kGroups>(y, ids_src, regs_y, kb0 + 1, nrows_y);
      }

      mmq_nt_stage_unpack<kCodeBytes, need_check>(
          tables, xt, cur, row_scale, tile_x, kb0, tile_x_max_i, stride_row_x, header, blocks);

      __syncthreads();

      vec_dot_q8_0_q8_1_mma_staged<kGroups>(tile_x, tile_y, sum, 0);
      vec_dot_q8_0_q8_1_mma_staged<kGroups>(tile_x, tile_y + kWide * kTileYK, sum, kTileNeK);

      __syncthreads();  // every product has read this tile's activations

      if (kb0 + 1 < steps) {
        mmq_staged_cp_async_wait<0>();
        mmq_staged_store_y<kGroups, kWide>(tile_y, regs_y);

        __syncthreads();
      }
    }
  }

  const int part = threadIdx.y / kNWarps;
  const int i0 = (threadIdx.y % kNWarps) * tile_C::I;
#pragma unroll
  for (int n = 0; n < kMine; ++n) {
    const int group = 2 * n + part;
    if (group >= kGroups) {
      continue;
    }
#pragma unroll
    for (int l = 0; l < tile_C::ne; ++l) {
      const int route = ids_dst[group * kWideGroup + tile_C::get_j(l)];
      if (route < 0) {
        continue;
      }
      const int i = i0 + tile_C::get_i(l);
      if (need_check && i > tile_x_max_i) {
        continue;
      }
      out[(int64_t)route * nrows_x + i] = static_cast<scalar_t>(sum[n * tile_C::ne + l]);
    }
  }
}

// mmq_stage_cta (mmq_staged.cuh) for these rows: tile `it` of expert `expert` of the tensor at x.
// `shared`: the CTA's dynamic shared memory (mmq_nt_staged_words<kCodeBytes, kWide>() words).
template <typename scalar_t, int kCodeBytes, int kWide, bool need_check>
static __device__ __forceinline__ void mmq_nt_stage_cta(
    const char* __restrict__ x,
    const int expert,
    const int* __restrict__ y,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ sorted_rows,
    scalar_t* __restrict__ dst,
    int* __restrict__ shared,
    const int ncols_x,
    const int nrows_x,
    const int nrows_y,
    const int top_k,
    const int numel,
    const int col0,
    const int it) {
  constexpr int kMaxGroups = kWide / kWideGroup;
  int* ids_dst = shared;
  int* ids_src = ids_dst + kWide;
  float* row_scale = (float*)(ids_src + kWide);
  char* stage = (char*)(row_scale + kMmqY);
  int* tile_y = (int*)(stage + 2 * 4 * MmqNtStage<kCodeBytes>::kStageWords);
  int* tile_x = tile_y + 2 * kWide * kTileYK;

  const int stride_row_x = static_cast<int>(gguf::nt::row_bytes<kCodeBytes>(ncols_x));
  const char* xt = x + ((int64_t)expert * nrows_x + (int64_t)it * kMmqY) * stride_row_x;
  const int tile_x_max_i = nrows_x - it * kMmqY - 1;

  const int tid = threadIdx.y * kWarpSize + threadIdx.x;
  for (int j = tid; j < kWide; j += kStThreads) {
    const int sid = sorted_ids[col0 + j];
    const bool valid = sid >= 0 && sid < numel;
    ids_dst[j] = valid ? (sorted_rows != nullptr ? sorted_rows[col0 + j] : sid) : -1;
    ids_src[j] = valid ? sid / top_k : 0;
  }
  if (tid < kMmqY) {
    const int i = need_check ? min(tid, tile_x_max_i) : tid;
    row_scale[tid] = *(const float*)(xt + (int64_t)i * stride_row_x);
  }
  __syncthreads();

  // Groups in use: up to the last column that holds a route.
  int groups = 0;
#pragma unroll
  for (int g = 0; g < kMaxGroups; ++g) {
    bool any = false;
#pragma unroll
    for (int j = 0; j < kWideGroup; ++j) {
      any = any || ids_dst[g * kWideGroup + j] >= 0;
    }
    if (any) {
      groups = g + 1;
    }
  }

  scalar_t* out = dst + it * kMmqY;

// One straight-line body per group count; the count is the same for every thread of the CTA.
#define SGLANG_MMQ_NT_STAGE_CASE(G)                                   \
  case G:                                                             \
    if constexpr (G <= kMaxGroups) {                                  \
      mmq_nt_stage_block<scalar_t, kCodeBytes, kWide, G, need_check>( \
          xt,                                                         \
          y,                                                          \
          ids_dst,                                                    \
          ids_src,                                                    \
          row_scale,                                                  \
          stage,                                                      \
          tile_y,                                                     \
          tile_x,                                                     \
          out,                                                        \
          ncols_x,                                                    \
          nrows_x,                                                    \
          stride_row_x,                                               \
          nrows_y,                                                    \
          tile_x_max_i);                                              \
    }                                                                 \
    break;
  switch (groups) {
    SGLANG_MMQ_NT_STAGE_CASE(1)
    SGLANG_MMQ_NT_STAGE_CASE(2)
    SGLANG_MMQ_NT_STAGE_CASE(3)
    SGLANG_MMQ_NT_STAGE_CASE(4)
    SGLANG_MMQ_NT_STAGE_CASE(5)
    SGLANG_MMQ_NT_STAGE_CASE(6)
    SGLANG_MMQ_NT_STAGE_CASE(7)
    SGLANG_MMQ_NT_STAGE_CASE(8)
    default:
      break;  // no route in the block
  }
#undef SGLANG_MMQ_NT_STAGE_CASE
}

// ----------------------------------------------------------------------------------------------
// One launch for the tensors of kTypes, one of them at least a nibble trellis type: the fused
// staged kernel (mmq_staged_fused.cuh) with the CTA above for these types. A list of one type is
// a layer whose experts sit in one tensor.

// Bytes of a packed row of k values of any type with a staged kernel.
template <int kType>
constexpr __host__ __device__ int64_t mmq_nt_staged_row_bytes(const int64_t k) {
  return mmq_row_bytes<MmqTraits<kType>>(k);
}

template <int kType, int kWide>
constexpr __host__ __device__ int mmq_nt_staged_type_words() {
  if constexpr (kNtCodeBytes<kType> > 0) {
    return mmq_nt_staged_words<kNtCodeBytes<kType>, kWide>();
  } else {
    return mmq_staged_fused_type_words<kType, kWide>();
  }
}

// The shared memory of a CTA of the kernel: the most any of its types needs.
template <int kWide, int... kTypes>
constexpr __host__ __device__ int mmq_nt_staged_shared_words() {
  return std::max({mmq_nt_staged_type_words<kTypes, kWide>()...});
}

template <int kType, int kWide>
constexpr __host__ __device__ bool mmq_nt_staged_type_fits() {
  if constexpr (kNtCodeBytes<kType> > 0) {
    return true;  // the shared memory is asserted for the list
  } else {
    return mmq_staged_fused_fits<kWide, kType>();
  }
}

template <int kWide, int... kTypes>
constexpr __host__ __device__ bool mmq_nt_staged_fits() {
  return (mmq_nt_staged_type_fits<kTypes, kWide>() && ...) &&
         mmq_nt_staged_shared_words<kWide, kTypes...>() * 4 <= kStSharedMax;
}

// The CTA's work for `expert` (inside the tensors' experts), looked up from tensor kIndex on,
// whose type is kType.
template <typename scalar_t, int kWide, bool need_check, int kCount, int kIndex, int kType, int... kRest>
static __device__ __forceinline__ void mmq_nt_staged_cta(
    const MmqStagedFusedTensors<kCount>& tensors,
    const int expert,
    const int* __restrict__ y,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ sorted_rows,
    scalar_t* __restrict__ dst,
    int* __restrict__ shared,
    const int ncols_x,
    const int nrows_x,
    const int nrows_y,
    const int top_k,
    const int numel,
    const int col0,
    const int it) {
  if constexpr (sizeof...(kRest) > 0) {
    if (expert >= tensors.lo[kIndex + 1]) {
      mmq_nt_staged_cta<scalar_t, kWide, need_check, kCount, kIndex + 1, kRest...>(
          tensors, expert, y, sorted_ids, sorted_rows, dst, shared, ncols_x, nrows_x, nrows_y, top_k, numel, col0, it);
      return;
    }
  }
  if constexpr (kNtCodeBytes<kType> > 0) {
    mmq_nt_stage_cta<scalar_t, kNtCodeBytes<kType>, kWide, need_check>(
        tensors.x[kIndex],
        expert - tensors.lo[kIndex],
        y,
        sorted_ids,
        sorted_rows,
        dst,
        shared,
        ncols_x,
        nrows_x,
        nrows_y,
        top_k,
        numel,
        col0,
        it);
  } else {
    // a tensor of another type: its CTA as the fused kernel runs it
    const MmqStagedFusedTensors<1> one = {{tensors.x[kIndex]}, {tensors.lo[kIndex]}, tensors.end};
    mmq_staged_fused_cta<scalar_t, kWide, need_check, 1, 0, kType>(
        one, expert, y, sorted_ids, sorted_rows, dst, shared, ncols_x, nrows_x, nrows_y, top_k, numel, col0, it);
  }
}

// gguf_moe_mmq_staged_fused_kernel for these types: its grid, its arguments, its checks.
template <typename scalar_t, int kWide, bool need_check, int... kTypes>
__global__ void __launch_bounds__(kStThreads, 1) gguf_moe_mmq_nt_staged_kernel(
    const MmqStagedFusedTensors<sizeof...(kTypes)> tensors,
    const int* __restrict__ y,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ sorted_rows,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    scalar_t* __restrict__ dst,
    const int ncols_x,
    const int nrows_x,
    const int nrows_y,
    const int top_k,
    const int numel) {
  static_assert(kWide == 32 || kWide == 64, "kWide: 32 or 64");
  static_assert(((kNtCodeBytes<kTypes> > 0) || ...), "a list without IQ4_NT and IQ3_NT has mmq_staged_fused.cuh");
  static_assert(mmq_nt_staged_fits<kWide, kTypes...>(), "a type whose staged tiles do not fit one CTA");

  extern __shared__ int data_mul_mat_q[];
  const int jt = blockIdx.x;
  const int it = blockIdx.y;
  const int col0 = jt * kWide;
  if (col0 >= num_tokens_post_padded[0]) {
    return;
  }
  const int expert = expert_ids[jt];
  if (expert < tensors.lo[0] || expert >= tensors.end) {
    return;
  }
  mmq_nt_staged_cta<scalar_t, kWide, need_check, sizeof...(kTypes), 0, kTypes...>(
      tensors,
      expert,
      y,
      sorted_ids,
      sorted_rows,
      dst,
      data_mul_mat_q,
      ncols_x,
      nrows_x,
      nrows_y,
      top_k,
      numel,
      col0,
      it);
}

}  // namespace gguf_mma
}  // namespace sglang
