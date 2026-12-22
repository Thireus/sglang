// SPDX-License-Identifier: MIT
//
// Copyright (C) 2023-2024 The ggml authors
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// The staged GGUF MoE MMQ template (mmq_staged.cuh) for an expert with more routes than one block.
//
// moe_align_block_size gives an expert its routes as consecutive blocks of kWide sorted columns: a
// run of blocks, every one full but the last. gguf_moe_mmq_staged_kernel takes each block in a CTA
// of its own, so a tile of the expert (128 rows x 256 values) travels to shared memory and is
// unpacked once a block: with 128 routes an expert twice, with 129 three times. Here a CTA takes up
// to kRun blocks of the run. Per QK_K block the tile is staged and unpacked ONCE, then multiplied
// with the activations of each of its blocks in turn: the x tile of 128 rows on the outside, the y
// tiles of kWide columns inside. The CTA of a run's first block takes the blocks 0 .. kRun - 1, the
// CTA of block kRun the next kRun, and so on; the CTAs of the blocks in between leave at once.
//
// What a CTA holds is the one-block kernel's: the staged packed rows (two buffers or one, the count
// that kernel takes for the type), the x tile, and the y tile of ONE block (two halves of kWide
// columns). Only the sums grow, kRun blocks of them in a thread's registers. So every type that
// fits one CTA at kWide routes fits here with the same staging, which a y tile of 2 kWide columns
// does not: its 18 KiB more leave no room for the longer blocks even with one staging buffer.
//
// The activations of a block cannot wait in shared memory for their turn, so they travel while
// another product runs, one half of the y tile at a time: the half a product has just read is
// refilled by asynchronous copies with the next block's (or the next QK_K block's) while the other
// half is multiplied. No load of the loop stalls a warp, whatever the columns in use.
//
// A run of one block (an expert with at most kWide routes, or the last CTA of a longer run) takes
// the one-block kernel's own body, mmq_stage_block, on the same buffers: where no expert has a
// second block this kernel does what gguf_moe_mmq_staged_kernel does.
//
// The arithmetic of a (route, row) is unchanged: the type's own tile loader on the staged copy, the
// type's product, the same float expression accumulated in the same order (QK_K block, half,
// 32-value group). A block's products do not read another block's sums, so the order of the blocks
// inside a QK_K block does not reach a sum: the output bits are those of gguf_moe_mmq_kernel.
#pragma once

#include <sgl_kernel/quantization/gguf_mma/mmq_staged.cuh>

#include <cstdint>

namespace sglang {
namespace gguf_mma {

constexpr int kStRunMax = 4;  // the blocks of one expert a CTA takes at most

template <int kType, int kWide, int kRun, int kStages>
constexpr __host__ __device__ int mmq_staged_run_words() {
  // the activation row of every column of the run, the row headers, the staged tiles, the y tile of both
  // halves of one block, the x tile
  return kRun * kWide + MmqStage<kType>::kHdrWords + kStages * MmqStage<kType>::kStageWords + 2 * kWide * kTileYK +
         kMmqY * MmqTraits<kType>::kTileXK;
}

// The staging buffers of (type, routes a block, blocks a CTA): mmq_stage_count's rule on this layout.
template <int kType, int kWide, int kRun>
constexpr __host__ __device__ int mmq_stage_run_count() {
  return mmq_staged_run_words<kType, kWide, kRun, 2>() * 4 <= kStSharedMax   ? 2
         : mmq_staged_run_words<kType, kWide, kRun, 1>() * 4 <= kStSharedMax ? 1
                                                                             : 0;
}

template <int kType, int kWide, int kRun>
constexpr __host__ __device__ int mmq_staged_run_shared_words() {
  // with no fit: the two-buffer size, which the callers' checks against kStSharedMax refuse
  constexpr int kStages = mmq_stage_run_count<kType, kWide, kRun>() == 1 ? 1 : 2;
  return mmq_staged_run_words<kType, kWide, kRun, kStages>();
}

// Whether the run form is built for (type, routes a block, blocks a CTA): the template's product,
// its shared memory, and the staging of the one-block kernel (the activation rows of two more
// blocks must not cost a type its second buffer).
template <int kType, int kWide, int kRun>
constexpr __host__ __device__ bool mmq_staged_run_fits() {
  return mmq_product<kType>() != MmqProduct::kOther && kRun >= 2 && kRun <= kStRunMax &&
         mmq_staged_run_shared_words<kType, kWide, kRun>() * 4 <= kStSharedMax &&
         mmq_stage_run_count<kType, kWide, kRun>() == mmq_stage_count<kType, kWide>();
}

// Issue the copies of the activations of a block's first kGroups column groups for half h of QK_K
// block kb0 into one half of the y tile. rows: the activation row of each column of the block, -1
// for a column without a route (it reads row 0 and is never written). The caller closes the group.
template <int kGroups>
static __device__ __forceinline__ void mmq_stage_run_copy_y(
    const int* __restrict__ y,
    const int* __restrict__ rows,
    int* __restrict__ half,
    const int kb0,
    const int h,
    const int nrows_y) {
  constexpr int kVecs = kGroups * kWideGroup * kStYVecs;
  const int tid = threadIdx.y * kWarpSize + threadIdx.x;
#pragma unroll
  for (int m = 0; m < (kVecs + kStThreads - 1) / kStThreads; ++m) {
    const int l = tid + m * kStThreads;
    if (l < kVecs) {
      const int col = l / kStYVecs;
      const int v = l - col * kStYVecs;
      mmq_staged_cp_async_16(
          half + 4 * l, (const StVec16*)(y + ((int64_t)(2 * kb0 + h) * nrows_y + max(rows[col], 0)) * kTileYK) + v);
    }
  }
}

// The rows of one block of the run: its sums to the output rows of its routes (the statements of
// mmq_stage_block's write, the route read from the sorted columns instead of shared memory).
template <typename scalar_t, int kGroups, bool need_check>
static __device__ __forceinline__ void mmq_stage_run_write(
    const float* __restrict__ sum,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ sorted_rows,
    scalar_t* __restrict__ out,
    const int col0,
    const int numel,
    const int nrows_x,
    const int tile_x_max_i) {
  typedef tile<16, 8, int> tile_C;
  constexpr int kMine = (kGroups + 1) / 2;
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
      const int col = col0 + group * kWideGroup + tile_C::get_j(l);
      const int sid = sorted_ids[col];
      if (sid < 0 || sid >= numel) {
        continue;
      }
      const int route = sorted_rows != nullptr ? sorted_rows[col] : sid;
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

// One tile of an expert for `run` blocks of its routes (2 .. kRun): the blocks 0 .. run - 2 with every
// column group in use, the last one with its first kGroups (a compile-time count, as in
// mmq_stage_block: one straight-line body per count). Per QK_K block: the next tile's packed rows as
// in mmq_stage_block (issued before this tile's unpack into the other buffer, or after it into the
// same one), the unpack, then the products of the last block and of the blocks before it, one half
// of the y tile after the other.
//
// The y tile: half 0 at tile_y, half 1 kWide columns behind. A product reads one half; behind the
// barrier that follows it the half is refilled with what its next reader needs, and the copies fly
// during the product of the other half:
//
//   product            half 0 holds        half 1 holds        issued before the product
//   last block, 0      last, kb0           (in flight)         half 1 <- last, kb0 (before the unpack)
//   last block, 1      (in flight)         last, kb0           half 0 <- block 0, kb0
//   block 0, 0         block 0, kb0        (in flight)         half 1 <- block 0, kb0
//   block 0, 1         (in flight)         block 0, kb0        half 0 <- block 1, kb0
//   ...
//   block run - 2, 1   (in flight)         block run - 2, kb0  half 0 <- last, kb0 + 1
//
// A thread waits for its own copies of a half before the barrier in front of the half's product.
template <typename scalar_t, int kType, int kWide, int kRun, int kGroups, bool need_check>
static __device__ __forceinline__ void mmq_stage_run_block(
    const char* __restrict__ xt,
    const int* __restrict__ y,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ sorted_rows,
    const int* __restrict__ rows,
    const uint16_t* __restrict__ hdr,
    char* __restrict__ stage,
    int* __restrict__ tile_y,
    int* __restrict__ tile_x,
    scalar_t* __restrict__ out,
    const int blocks_per_row,
    const int nrows_x,
    const int stride_row_x,
    const int nrows_y,
    const int numel,
    const int col0,
    const int tile_x_max_i,
    const int run) {
  typedef tile<16, 8, int> tile_C;
  constexpr int kMaxGroups = kWide / kWideGroup;
  constexpr int kLastSums = (kGroups + 1) / 2 * tile_C::ne;
  constexpr int kFullSums = (kMaxGroups + 1) / 2 * tile_C::ne;
  constexpr int kStageBytes = MmqStage<kType>::kStageWords * 4;
  // two staging buffers or one: mmq_stage_block's two forms
  constexpr bool kAhead = mmq_stage_run_count<kType, kWide, kRun>() == 2;
  constexpr int kOther = kAhead ? kStageBytes : 0;
  constexpr int kHalfWords = kWide * kTileYK;

  const int* rows_last = rows + (run - 1) * kWide;
  int* y0 = tile_y;
  int* y1 = tile_y + kHalfWords;

  float sum_last[kLastSums] = {0.0f};
  float sum_full[kRun - 1][kFullSums] = {};

  mmq_stage_copy_x<kType, need_check>(xt, stage, 0, tile_x_max_i, stride_row_x);
  mmq_stage_run_copy_y<kGroups>(y, rows_last, y0, 0, 0, nrows_y);
  mmq_stage_run_copy_y<kGroups>(y, rows_last, y1, 0, 1, nrows_y);
  mmq_staged_cp_async_commit();
  mmq_staged_cp_async_wait<0>();
  mmq_stage_put_headers<kType, need_check>(xt, stage, hdr, 0, tile_x_max_i, stride_row_x);

  __syncthreads();  // the first tile has landed with its headers, and both halves of the last block's activations

  for (int kb0 = 0; kb0 < blocks_per_row; ++kb0) {
    char* cur = stage + (kb0 & 1) * kOther;
    char* next = stage + ((kb0 + 1) & 1) * kOther;
    const bool more = kb0 + 1 < blocks_per_row;

    if (kb0 > 0) {
      // half 1 of the last block (its half 0 came during the last product of the previous QK_K block)
      mmq_stage_run_copy_y<kGroups>(y, rows_last, y1, kb0, 1, nrows_y);
      mmq_staged_cp_async_commit();
    }
    if (kAhead && more) {
      mmq_stage_copy_x<kType, need_check>(xt, next, kb0 + 1, tile_x_max_i, stride_row_x);
      mmq_staged_cp_async_commit();
    }

    mmq_stage_unpack<kType, need_check>(xt, cur, tile_x, kb0, tile_x_max_i, stride_row_x);

    __syncthreads();

    if (!kAhead && more) {
      // One buffer: the unpack has left it, the next tile's rows travel while this one is multiplied.
      mmq_stage_copy_x<kType, need_check>(xt, next, kb0 + 1, tile_x_max_i, stride_row_x);
      mmq_staged_cp_async_commit();
    }

    mmq_stage_dot<kType, kGroups>(tile_x, y0, sum_last, 0);

    if (kb0 > 0) {
      // this thread's copies of half 1. The next tile's group is the most recent one and stays in flight.
      if (more) {
        mmq_staged_cp_async_wait<1>();
      } else {
        mmq_staged_cp_async_wait<0>();
      }
    }

    __syncthreads();  // half 0 has been read, half 1 has landed

    mmq_stage_run_copy_y<kMaxGroups>(y, rows, y0, kb0, 0, nrows_y);
    mmq_staged_cp_async_commit();

    mmq_stage_dot<kType, kGroups>(tile_x, y1, sum_last, kTileNeK);

#pragma unroll
    for (int b = 0; b < kRun - 1; ++b) {
      if (b < run - 1) {
        const int* rows_b = rows + b * kWide;

        mmq_staged_cp_async_wait<0>();

        __syncthreads();  // half 1 has been read, half 0 of this block has landed

        mmq_stage_run_copy_y<kMaxGroups>(y, rows_b, y1, kb0, 1, nrows_y);
        mmq_staged_cp_async_commit();

        mmq_stage_dot<kType, kMaxGroups>(tile_x, y0, sum_full[b], 0);

        mmq_staged_cp_async_wait<0>();

        __syncthreads();  // half 0 has been read, half 1 has landed

        if (b + 1 < run - 1) {
          mmq_stage_run_copy_y<kMaxGroups>(y, rows_b + kWide, y0, kb0, 0, nrows_y);
          mmq_staged_cp_async_commit();
        } else if (more) {
          mmq_stage_run_copy_y<kGroups>(y, rows_last, y0, kb0 + 1, 0, nrows_y);
          mmq_staged_cp_async_commit();
        }

        mmq_stage_dot<kType, kMaxGroups>(tile_x, y1, sum_full[b], kTileNeK);
      }
    }

    if (more) {
      mmq_staged_cp_async_wait<0>();
      mmq_stage_put_headers<kType, need_check>(xt, next, hdr, kb0 + 1, tile_x_max_i, stride_row_x);
    }

    // the products have read the x tile and half 1; the next tile has landed with its headers, and half 0 of
    // the last block's activations for it
    __syncthreads();
  }

  mmq_stage_run_write<scalar_t, kGroups, need_check>(
      sum_last, sorted_ids, sorted_rows, out, col0 + (run - 1) * kWide, numel, nrows_x, tile_x_max_i);
#pragma unroll
  for (int b = 0; b < kRun - 1; ++b) {
    if (b < run - 1) {
      mmq_stage_run_write<scalar_t, kMaxGroups, need_check>(
          sum_full[b], sorted_ids, sorted_rows, out, col0 + b * kWide, numel, nrows_x, tile_x_max_i);
    }
  }
}

// The work of one CTA of gguf_moe_mmq_staged_run_kernel: tile `it` of expert `expert` of the tensor
// at x for the `run` blocks of sorted columns from col0 (1 .. kRun). `shared`: the CTA's dynamic
// shared memory (mmq_staged_run_shared_words<kType, kWide, kRun>() words): the one-block kernel's
// layout with kRun blocks of activation rows where it has the two id tables of its block.
template <typename scalar_t, int kType, int kWide, int kRun, bool need_check>
static __device__ __forceinline__ void mmq_stage_run_cta(
    const char* __restrict__ x,
    const int expert,
    const int64_t stride_expert_x,
    const int* __restrict__ y,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ sorted_rows,
    scalar_t* __restrict__ dst,
    int* __restrict__ shared,
    const int ncols_x,
    const int nrows_x,
    const int stride_row_x,
    const int nrows_y,
    const int top_k,
    const int numel,
    const int col0,
    const int it,
    const int run) {
  using Traits = MmqTraits<kType>;
  using Stage = MmqStage<kType>;
  constexpr int kMaxGroups = kWide / kWideGroup;
  int* rows = shared;
  uint16_t* hdr = (uint16_t*)(rows + kRun * kWide);
  char* stage = (char*)(rows + kRun * kWide + Stage::kHdrWords);
  int* tile_y = rows + kRun * kWide + Stage::kHdrWords + mmq_stage_run_count<kType, kWide, kRun>() * Stage::kStageWords;
  int* tile_x = tile_y + 2 * kWide * kTileYK;

  const char* xt = x + (int64_t)expert * stride_expert_x + (int64_t)it * kMmqY * stride_row_x;
  const int tile_x_max_i = nrows_x - it * kMmqY - 1;

  const int tid = threadIdx.y * kWarpSize + threadIdx.x;
  if (run == 1) {
    // the two id tables of mmq_stage_cta (kRun >= 2: they fit the rows of two blocks)
    int* ids_dst = rows;
    int* ids_src = rows + kWide;
    for (int j = tid; j < kWide; j += kStThreads) {
      const int sid = sorted_ids[col0 + j];
      const bool valid = sid >= 0 && sid < numel;
      ids_dst[j] = valid ? (sorted_rows != nullptr ? sorted_rows[col0 + j] : sid) : -1;
      ids_src[j] = valid ? sid / top_k : 0;
    }
  } else {
    for (int j = tid; j < run * kWide; j += kStThreads) {
      const int sid = sorted_ids[col0 + j];
      rows[j] = sid >= 0 && sid < numel ? sid / top_k : -1;
    }
  }
  if constexpr (Traits::kRowMeta > 0) {
    // the row headers of the tile, once: they do not depend on the QK_K block
    constexpr int kHdr16 = Traits::kRowMeta / 2;
#pragma unroll
    for (int n = tid; n < kMmqY * kHdr16; n += kStThreads) {
      int i = n / kHdr16;
      if (need_check) {
        i = min(i, tile_x_max_i);
      }
      hdr[n] = ((const uint16_t*)(xt + (int64_t)i * stride_row_x))[n % kHdr16];
    }
  }
  __syncthreads();

  // Groups in use of the last block: up to its last column that holds a route (the align kernel puts
  // an expert's routes first and its padding last). A column without a route is negative in the
  // table read here, the output rows of one block or the activation rows of the last of several.
  const int* rows_last = rows + (run - 1) * kWide;
  int groups = 0;
#pragma unroll
  for (int g = 0; g < kMaxGroups; ++g) {
    bool any = false;
#pragma unroll
    for (int j = 0; j < kWideGroup; ++j) {
      any = any || rows_last[g * kWideGroup + j] >= 0;
    }
    if (any) {
      groups = g + 1;
    }
  }

  const int blocks_per_row = ncols_x / QK_K;
  scalar_t* out = dst + it * kMmqY;

  if (run == 1) {
// mmq_stage_cta's cases on this CTA's buffers.
#define SGLANG_MMQ_STAGE_RUN_ONE(G)                           \
  case G:                                                     \
    if constexpr (G <= kMaxGroups) {                          \
      mmq_stage_block<scalar_t, kType, kWide, G, need_check>( \
          xt,                                                 \
          y,                                                  \
          rows,                                               \
          rows + kWide,                                       \
          hdr,                                                \
          stage,                                              \
          tile_y,                                             \
          tile_x,                                             \
          out,                                                \
          blocks_per_row,                                     \
          nrows_x,                                            \
          stride_row_x,                                       \
          nrows_y,                                            \
          tile_x_max_i);                                      \
    }                                                         \
    break;
    switch (groups) {
      SGLANG_MMQ_STAGE_RUN_ONE(1)
      SGLANG_MMQ_STAGE_RUN_ONE(2)
      SGLANG_MMQ_STAGE_RUN_ONE(3)
      SGLANG_MMQ_STAGE_RUN_ONE(4)
      SGLANG_MMQ_STAGE_RUN_ONE(5)
      SGLANG_MMQ_STAGE_RUN_ONE(6)
      SGLANG_MMQ_STAGE_RUN_ONE(7)
      SGLANG_MMQ_STAGE_RUN_ONE(8)
      default:
        break;  // no route in the block
    }
#undef SGLANG_MMQ_STAGE_RUN_ONE
    return;
  }
  if (groups == 0) {
    groups = 1;  // no route in the last block (the align kernel leaves none such): its sums are not written
  }

// One straight-line body per group count of the last block; the count is the same for every thread of the CTA.
#define SGLANG_MMQ_STAGE_RUN_CASE(G)                                    \
  case G:                                                               \
    if constexpr (G <= kMaxGroups) {                                    \
      mmq_stage_run_block<scalar_t, kType, kWide, kRun, G, need_check>( \
          xt,                                                           \
          y,                                                            \
          sorted_ids,                                                   \
          sorted_rows,                                                  \
          rows,                                                         \
          hdr,                                                          \
          stage,                                                        \
          tile_y,                                                       \
          tile_x,                                                       \
          out,                                                          \
          blocks_per_row,                                               \
          nrows_x,                                                      \
          stride_row_x,                                                 \
          nrows_y,                                                      \
          numel,                                                        \
          col0,                                                         \
          tile_x_max_i,                                                 \
          run);                                                         \
    }                                                                   \
    break;
  switch (groups) {
    SGLANG_MMQ_STAGE_RUN_CASE(1)
    SGLANG_MMQ_STAGE_RUN_CASE(2)
    SGLANG_MMQ_STAGE_RUN_CASE(3)
    SGLANG_MMQ_STAGE_RUN_CASE(4)
    SGLANG_MMQ_STAGE_RUN_CASE(5)
    SGLANG_MMQ_STAGE_RUN_CASE(6)
    SGLANG_MMQ_STAGE_RUN_CASE(7)
    SGLANG_MMQ_STAGE_RUN_CASE(8)
    default:
      break;  // no route in the block
  }
#undef SGLANG_MMQ_STAGE_RUN_CASE
}

// grid (num_blocks of kWide sorted rows, ceil(N / 128)), block (32, 16): gguf_moe_mmq_staged_kernel's
// launch and arguments. A CTA whose block is not the first of kRun of its expert's run leaves; the
// first takes the blocks of the run from its own on, kRun at most.
template <typename scalar_t, int kType, int kWide, int kRun, bool need_check>
__global__ void __launch_bounds__(kStThreads, 1) gguf_moe_mmq_staged_run_kernel(
    const char* __restrict__ x,
    const int* __restrict__ y,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ sorted_rows,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    scalar_t* __restrict__ dst,
    const int ncols_x,
    const int nrows_x,
    const int stride_row_x,
    const int64_t stride_expert_x,
    const int nrows_y,
    const int top_k,
    const int numel,
    const int expert_lo,
    const int expert_hi) {
  static_assert(kWide == 64, "the run form takes blocks of 64 routes");
  static_assert(kRun >= 2 && kRun <= kStRunMax, "kRun: 2 to kStRunMax blocks a CTA");
  static_assert(mmq_product<kType>() != MmqProduct::kOther, "no staged product for this type");
  static_assert(
      mmq_staged_run_shared_words<kType, kWide, kRun>() * 4 <= kStSharedMax,
      "not even one staged tile of this type fits one CTA with this many routes");
  static_assert(
      mmq_stage_run_count<kType, kWide, kRun>() == mmq_stage_count<kType, kWide>(),
      "the run form must keep the staging buffers of the one-block kernel");

  extern __shared__ int data_mul_mat_q[];
  const int jt = blockIdx.x;
  const int it = blockIdx.y;
  const int padded = num_tokens_post_padded[0];
  if (jt * kWide >= padded) {
    return;
  }
  const int expert = expert_ids[jt];
  if (expert < expert_lo || expert >= expert_hi) {
    return;
  }
  // the place of this block in its expert's run (the align kernel keeps an expert's blocks together)
  int first = jt;
  while (first > 0 && expert_ids[first - 1] == expert) {
    --first;
  }
  if ((jt - first) % kRun != 0) {
    return;  // a block of the CTA that took the run's block before it
  }
  int run = 1;
  while (run < kRun && jt + run < (int)gridDim.x && (jt + run) * kWide < padded && expert_ids[jt + run] == expert) {
    ++run;
  }
  mmq_stage_run_cta<scalar_t, kType, kWide, kRun, need_check>(
      x,
      expert - expert_lo,
      stride_expert_x,
      y,
      sorted_ids,
      sorted_rows,
      dst,
      data_mul_mat_q,
      ncols_x,
      nrows_x,
      stride_row_x,
      nrows_y,
      top_k,
      numel,
      jt * kWide,
      it,
      run);
}

}  // namespace gguf_mma
}  // namespace sglang
