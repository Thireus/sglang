// SPDX-License-Identifier: MIT
//
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// int8 tensor-core matmul (MMQ) for ik_llama.cpp's nibble trellis types IQ4_NT (171) and IQ3_NT
// (172): their tile loader, after ik_llama.cpp 789e8921
// ggml/src/ggml-cuda/template-instances/mmq-instance-iq4_nt_id.cu and -iq3_nt_id.cu
// (load_tiles_iq4_nt, load_tiles_iq3_nt), and the exact columns of their rows. The decode of the
// codes is gguf/nt_codes.cuh, which describes a row. A file that instantiates a kernel on
// MmqTraits for these types includes this file; the kernels that do not are not built for them.
//
// The tile is the Q8_0 tile (int8 values, 8 fp32 scales a row, one a 32 values) and its product:
// a thread decodes 32 values of a row, the quarter of a block the vector kernel's thread takes,
// and the scale of a 32 values is its block's.
//
// The loader takes a row's stride and no value count, as every loader: the blocks of a row, and
// with them where its codes start, follow from the stride (nt::blocks_of_row_bytes). A thread
// that starts inside a row reads the code word before its own in the row, so a tile and a
// stream-k range may start at any 256 values.
//
// ik_llama.cpp adds the exact columns of a tensor in a launch of its own from the fp32
// activations. Here a tile's sums start from them: before the first 256 values, the sum of an
// output is the sum over its row's exact columns, in their order, of the value times the rounded
// activation of the column, as fused multiply-adds from zero; the blocks are added to it. A
// stream-k range that starts a tile holds them, so the pieces of a cut tile still add up in the
// order of the blocks. The rows of a tile mostly name the same columns (a matrix has one set,
// a merged layer one a part): then a row's values and a tile column's four activations are staged
// once in the x tile's memory; a row of other columns reads its own. The value of an output does
// not depend on which of the two it took.
#pragma once

#include <sgl_kernel/quantization/gguf/nt_codes.cuh>
#include <sgl_kernel/quantization/gguf_mma/mmq_id.cuh>

#include <cstdint>

namespace sglang {
namespace gguf_mma {

#define GGML_TYPE_IQ4_NT_ID 171
#define GGML_TYPE_IQ3_NT_ID 172

// One call fills x_tile with mmq_y rows x 256 values (two blocks) of int8 values and 8 scales a
// row. x: the first row of the tile; stride: the bytes of a served row; kbx0: the 256 values.
template <int kCodeBytes, int mmq_y, bool need_check, int kWarps = kNWarps>
static __device__ __forceinline__ void
load_tiles_nt(const char* __restrict__ x, int* __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
  namespace nt = gguf::nt;
  int* x_qs = (int*)x_tile;
  float* x_df = (float*)(x_qs + 2 * kTileNeK);

  const int kqsx = threadIdx.x / 4;
  const int half = kqsx / 4;
  const int quarter = kqsx % 4;
  const int blocks = nt::blocks_of_row_bytes<kCodeBytes>(stride);
  const int header = static_cast<int>(nt::header_bytes(int64_t{nt::kBlock} * blocks));
  const int block = 2 * kbx0 + half;

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += 4 * kWarps) {
    int i = i0 + 4 * threadIdx.y + threadIdx.x % 4;

    if (need_check) {
      i = min(i, i_max);
    }

    const char* row = x + (int64_t)i * stride;
    // each decoded word goes to the tile as it is made: the even positions, then the columns 64 further
    uint32_t* qs = (uint32_t*)(x_qs + i * kTileXK_Q8_0 + 32 * half + 4 * quarter);
    nt::labels_quarter<kCodeBytes>((const uint32_t*)(row + header), blocks, block, quarter, qs, qs + 16);
    x_df[i * kTileXK_Q8_0 + kqsx] = nt::block_scale(row, block);
  }
}

// The rounded activation of column `column` of activation row `src`: y is [K / 128][nrows_y]
// block_q8_1_mmq, four fp32 scales then 128 int8.
static __device__ __forceinline__ float
mmq_nt_activation(const int* __restrict__ y, const int nrows_y, const int src, const uint32_t column) {
  const int* b = y + ((int64_t)(column >> 7) * nrows_y + src) * kTileYK;
  const float d = ((const float*)b)[(column & 127u) >> 5];
  const int q = ((const int8_t*)(b + 4))[column & 127u];
  return __fmul_rn(d, (float)q);
}

// Start the sums of a tile from the exact columns of its rows. x: the first row of the tile;
// ids_src: the activation row of each tile column, or nullptr for the rows col0, col0 + 1, ...
// (a column past the last row reads the last one: it is never written back); scratch: the x
// tile's memory. Every thread of the CTA calls it, before the first tile load.
template <int kCodeBytes, int mmq_x, int mmq_y, bool need_check>
static __device__ __forceinline__ void mmq_nt_begin(
    const char* __restrict__ x,
    const int stride,
    const int i_max,
    const int* __restrict__ y,
    const int nrows_y,
    const int* __restrict__ ids_src,
    const int col0,
    int* __restrict__ scratch,
    float* __restrict__ sum) {
  namespace nt = gguf::nt;
  typedef tile<16, 8, int> tile_C;
  constexpr int granularity = mmq_granularity(mmq_x);
  constexpr int rows_per_warp = 2 * granularity;
  constexpr int ntx = rows_per_warp / tile_C::I;
  constexpr int kThreads = kNWarps * kWarpSize;
  static_assert(nt::kExactColumns == 4, "four exact columns a row");
  static_assert((5 * mmq_y + 4 * mmq_x) <= mmq_y * kTileXK_Q8_0, "the staging fits the x tile");

  float* values = (float*)scratch;       // [mmq_y][4]: a row's exact values, 0 where it has none
  int* same = scratch + 4 * mmq_y;       // [mmq_y]: the row names the first row's columns
  float* acts = (float*)(same + mmq_y);  // [mmq_x][4]: a tile column's activations of those columns

  const int tid = threadIdx.y * kWarpSize + threadIdx.x;
  const nt::Exact first = nt::load_exact(x, stride);

#pragma unroll
  for (int i = tid; i < mmq_y; i += kThreads) {
    const int row = need_check ? min(i, i_max) : i;
    const nt::Exact e = nt::load_exact(x + (int64_t)row * stride, stride);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      values[4 * i + c] = e.has(c) ? e.value(c) : 0.0f;
    }
    same[i] = e.w[0] == first.w[0] && e.w[1] == first.w[1];
  }
#pragma unroll
  for (int l0 = 0; l0 < 4 * mmq_x; l0 += kThreads) {
    const int l = l0 + tid;
    if (l < 4 * mmq_x) {
      const int j = l / 4;
      const int src = ids_src != nullptr ? ids_src[j] : min(col0 + j, nrows_y - 1);
      acts[l] = mmq_nt_activation(y, nrows_y, src, first.column(l % 4));
    }
  }
  __syncthreads();

  // the outputs of a thread, as mmq_write_back_mma_id finds them
  const int i0 = (threadIdx.y / ntx) * (ntx * tile_C::I);
#pragma unroll
  for (int j0 = 0; j0 < mmq_x; j0 += ntx * tile_C::J) {
#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
      for (int l = 0; l < tile_C::ne; ++l) {
        const int j = j0 + (threadIdx.y % ntx) * tile_C::J + tile_C::get_j(l);
        const int i = i0 + n * tile_C::I + tile_C::get_i(l);
        float e = 0.0f;
        if (same[i]) {
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            e = __fmaf_rn(values[4 * i + c], acts[4 * j + c], e);
          }
        } else {
          const int row = need_check ? min(i, i_max) : i;
          const nt::Exact own = nt::load_exact(x + (int64_t)row * stride, stride);
          const int src = ids_src != nullptr ? ids_src[j] : min(col0 + j, nrows_y - 1);
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const float value = own.has(c) ? own.value(c) : 0.0f;
            e = __fmaf_rn(value, mmq_nt_activation(y, nrows_y, src, own.column(c)), e);
          }
        }
        sum[(j0 / tile_C::J + n) * tile_C::ne + l] = e;
      }
    }
  }
  __syncthreads();  // the staging is read: the x tile's memory is the loader's again
}

// MmqTraits of the type of kCodeBytes code bytes a block of 128 values (64: IQ4_NT, 48: IQ3_NT).
// kRowMeta and kBlockBytes name the row's float and the codes of 256 values; the bytes of a row
// are row_bytes(k) (kMmqRowLayout, mmq_id.cuh).
template <int kCodeBytes>
struct MmqNtTraits {
  static constexpr int kTileXK = kTileXK_Q8_0;
  static constexpr int kRowMeta = 4;
  static constexpr int kBlockBytes = 2 * kCodeBytes;
  static constexpr int kAlignment = 4;

  __host__ __device__ static constexpr int64_t row_bytes(const int64_t k) {
    return gguf::nt::row_bytes<kCodeBytes>(k);
  }

  template <int mmq_y, bool need_check, int kWarps = kNWarps>
  static __device__ __forceinline__ void load(const char* x, int* t, int kb, int i_max, int stride) {
    load_tiles_nt<kCodeBytes, mmq_y, need_check, kWarps>(x, t, kb, i_max, stride);
  }
  template <int mmq_x, int mmq_y>
  static __device__ __forceinline__ void dot(const int* x, const int* y, float* sum, int k00) {
    vec_dot_q8_0_q8_1_mma<mmq_x, mmq_y>(x, y, sum, k00);
  }
  template <int mmq_x, int mmq_y, bool need_check>
  static __device__ __forceinline__ void begin(
      const char* x,
      int stride,
      int i_max,
      const int* y,
      int nrows_y,
      const int* ids_src,
      int col0,
      int* scratch,
      float* sum) {
    mmq_nt_begin<kCodeBytes, mmq_x, mmq_y, need_check>(x, stride, i_max, y, nrows_y, ids_src, col0, scratch, sum);
  }
};

template <>
struct MmqTraits<GGML_TYPE_IQ4_NT_ID> : MmqNtTraits<64> {};
template <>
struct MmqTraits<GGML_TYPE_IQ3_NT_ID> : MmqNtTraits<48> {};

}  // namespace gguf_mma
}  // namespace sglang
