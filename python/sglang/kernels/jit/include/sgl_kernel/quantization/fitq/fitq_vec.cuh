// SPDX-License-Identifier: Apache-2.0
//
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 /
// CC-BY-4.0, Copyright 2026 Morrowmake (the 2-bit code and its integer product).
//
// The vector projections (decode batches) of cold experts in FITQ's 2-bit code (fitq.cuh), alone or
// beside the layer's experts of ggml types in ONE launch. The two kinds do not share a block of
// threads: the first blocks of a grid line are the ggml types' (moe_vec_nt_fused.cuh's walks and dot
// products, for tensors that need not hold consecutive experts here), the others this code's.
//
// A block of this code owns 32 rows a pair of tile rows, `split` warps a pair, each taking every
// split-th step of 256 columns: the 32 lanes hold the 16 tiles of a step for both tile rows (16 words a
// lane, four 16-byte loads), decode the 64 steps of their tile once for the routes of the block, and
// the sums of the tiles' rows meet through shuffles, those of the warps in shared memory. The rows leave
// rotated, as floats: a block that also rotated back would have to own 128 rows, a quarter of the
// blocks, and the next launch of the route (the SwiGLU, the weighted sum) does it on its way.
#pragma once

#include <sgl_kernel/quantization/fitq/fitq.cuh>
#include <sgl_kernel/quantization/gguf/moe_vec_nt_fused.cuh>

#include <cstdint>

namespace sglang {
namespace fitq {

// This code's experts of a launch and its activations.
struct VecWeight {
  const char* __restrict__ weight;     // [experts, matrices, a matrix]
  const uint8_t* __restrict__ values;  // [tokens, k], + 128
  const float* __restrict__ scale;     // [tokens]
  const int32_t* __restrict__ sum;     // [tokens]
  float* __restrict__ rotated;         // [routes, matrices * n]
  int lo, end;                         // the experts it holds
  int n, k;                            // a matrix's rows and columns
  int split;                           // warps a pair of tile rows

  __device__ __forceinline__ bool has(const int expert) const {
    return expert >= lo && expert < end;
  }
};

// The sums over the thread's steps (part, part + split, ...) of the tile rows at `words`, for kN routes
// whose activations are at y: sums[r] = the row of the pair that the thread's lane stands for.
template <int kN>
static __device__ __forceinline__ void vec_sums(
    const uint4* __restrict__ words,
    const uint4* const* y,
    const int steps,
    const int part,
    const int split,
    int* sums) {
  const int tile = threadIdx.x & 15;
  const uint4* mine = words + (size_t)(threadIdx.x >> 4) * steps * kStepVecs + tile;
  uint32_t s[kN][16];
#pragma unroll
  for (int r = 0; r < kN; ++r) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      s[r][i] = 0;
    }
  }
  for (int g = part; g < steps; g += split) {
    uint32_t w[16];
    uint4 a[kN];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 v = mine[g * kStepVecs + 16 * i];
      w[4 * i] = v.x;
      w[4 * i + 1] = v.y;
      w[4 * i + 2] = v.z;
      w[4 * i + 3] = v.w;
    }
#pragma unroll
    for (int r = 0; r < kN; ++r) {
      a[r] = y[r][16 * g + tile];
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const uint32_t before = w[(i + 15) & 15];
      const uint32_t q0 = values<0>(w[i], before);
      const uint32_t q1 = values<1>(w[i], before);
      const uint32_t q2 = values<2>(w[i], before);
      const uint32_t q3 = values<3>(w[i], before);
#pragma unroll
      for (int r = 0; r < kN; ++r) {
        uint32_t t = s[r][i];
        t = __dp4a(q0, a[r].x, t);
        t = __dp4a(q1, a[r].y, t);
        t = __dp4a(q2, a[r].z, t);
        s[r][i] = __dp4a(q3, a[r].w, t);
      }
    }
  }
  // 16 sums a lane over 16 lanes: halved and exchanged, a lane ends with the whole sum of row `tile`
#pragma unroll
  for (int r = 0; r < kN; ++r) {
#pragma unroll
    for (int h = 8; h > 0; h >>= 1) {
      const bool upper = tile & h;
#pragma unroll
      for (int i = 0; i < h; ++i) {
        const uint32_t send = upper ? s[r][i] : s[r][i + h];
        const uint32_t keep = upper ? s[r][i + h] : s[r][i];
        s[r][i] = keep + __shfl_xor_sync(0xffffffffu, send, h);
      }
    }
    sums[r] = (int)s[r][0];
  }
}

// The routes sids[0 .. kN) of the expert at `expert_words` through the block's rows, from out_row on.
// partial: kN * warps * 32 words of shared memory. Every thread of the block calls it.
template <int kN>
static __device__ __forceinline__ void vec_routes(
    const VecWeight& f,
    const char* __restrict__ expert_weight,
    const int out_row,
    const int nrows,
    const int32_t* __restrict__ sids,
    const int top_k,
    int* __restrict__ partial) {
  const Layout at(f.n, f.k);
  const int matrix = out_row / f.n;
  const char* x = expert_weight + matrix * at.bytes;
  const int steps = f.k / kStep;
  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int part = warp % f.split;
  const int row = out_row - matrix * f.n + 32 * (warp / f.split) + lane;  // the thread's row of the matrix

  int64_t route[kN];
  const uint4* y[kN];
  int sum_a[kN];
  float act_scale[kN];
#pragma unroll
  for (int r = 0; r < kN; ++r) {
    route[r] = sids[r];
    const int64_t token = sids[r] / top_k;
    y[r] = (const uint4*)(f.values + token * f.k);
    sum_a[r] = f.sum[token];
    act_scale[r] = f.scale[token];
  }
  const float row_scale =
      __fmul_rn(__half2float(((const __half*)(x + at.scales))[row]), ((const float*)(x + at.header))[1]);
  const int offset = 128 * ((const int32_t*)(x + at.sums))[row];

  int sums[kN];
  vec_sums<kN>((const uint4*)x + (size_t)(row / 32) * 2 * steps * kStepVecs, y, steps, part, f.split, sums);
#pragma unroll
  for (int r = 0; r < kN; ++r) {
    partial[(r * blockDim.y + warp) * 32 + lane] = sums[r];
  }
  __syncthreads();
  if (part == 0) {
#pragma unroll
    for (int r = 0; r < kN; ++r) {
      int total = 0;
      for (int p = 0; p < f.split; ++p) {
        total += partial[(r * blockDim.y + warp + p) * 32 + lane];
      }
      f.rotated[route[r] * nrows + matrix * f.n + row] = finish_sum(total - offset, sum_a[r], act_scale[r], row_scale);
    }
  }
  __syncthreads();
}

// The ggml types' tensors of a launch and their activations. The tensors' experts ascend but need not
// be consecutive: this code's may sit between them (VecWeight::has is asked first).
template <int kCount>
struct OtherWeights {
  gguf::MoeVecFusedTensors<kCount> tensors;
  const void* quantized;  // [tokens, stride] Q8_1 blocks
  uint16_t* out;          // bf16 [routes, rows]
  int stride;
};

template <>
struct OtherWeights<0> {};

// The registers a thread of the two kernels may have. Left alone the compiler gives them 68 and 96, for
// this code's body; beside IQ3_NT and IQ1_KT the caps let a multiprocessor hold one more block and take
// 3 % (one route a block) and 2 to 5 % (several) off a decode call.
constexpr int kVecRegisters = 56;
constexpr int kVecMultiRegisters = 80;

// Several routes of one expert a block (moe_vec_multi_fused's walk). grid (blocks of the ggml types + of
// this code, lanes), block (32, warps): a block of the ggml types owns `warps` rows, one of this code
// 32 * warps / split.
template <int kRoutes, int... kTypes>
__global__ void __maxnreg__(kVecMultiRegisters) fitq_vec_multi_kernel(
    const VecWeight f,
    const OtherWeights<sizeof...(kTypes)> others,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_post_padded,
    const int nrows,
    const int top_k,
    const int numel,
    const int max_blocks) {
  static_assert(kRoutes == 2 || kRoutes == 4 || kRoutes == 8, "2, 4 or 8 routes a block");
  constexpr bool kOthers = sizeof...(kTypes) > 0;
  const int num_blocks = min(num_post_padded[0] / kRoutes, max_blocks);
  const int other_blocks = kOthers ? (nrows + blockDim.y - 1) / blockDim.y : 0;
  if constexpr (kOthers) {
    if (blockIdx.x < other_blocks) {
      const int row = blockIdx.x * blockDim.y + threadIdx.y;
      if (row >= nrows) {
        return;
      }
      for (int jb = blockIdx.y; jb < num_blocks; jb += gridDim.y) {
        const int expert = expert_ids[jb];
        if (f.has(expert) || expert < others.tensors.lo[0] || expert >= others.tensors.end) {
          continue;
        }
        gguf::moe_vec_nt_multi_block<bf16_t, kRoutes, sizeof...(kTypes), 0, kTypes...>(
            others.tensors,
            expert,
            others.quantized,
            (bf16_t*)others.out,
            sorted_ids + jb * kRoutes,
            f.k,
            nrows,
            others.stride,
            top_k,
            numel,
            row);
      }
      return;
    }
  }
  extern __shared__ int partial[];
  const int rows_a_block = 32 * (blockDim.y / f.split);
  const int out_row = (blockIdx.x - other_blocks) * rows_a_block;
  const int64_t expert_bytes = nrows / f.n * Layout(f.n, f.k).bytes;
  for (int jb = blockIdx.y; jb < num_blocks; jb += gridDim.y) {
    const int expert = expert_ids[jb];
    if (!f.has(expert)) {
      continue;
    }
    const char* weight = f.weight + (expert - f.lo) * expert_bytes;
    const int32_t* sids = sorted_ids + jb * kRoutes;
    // Two routes at a time: 16 sums a lane and route stay in registers, and the registers of the
    // hungriest block decide how many blocks of every type a multiprocessor holds.
#pragma unroll 1
    for (int r = 0; r < kRoutes; r += 2) {
      const bool first = sids[r] >= 0 && sids[r] < numel;
      const bool second = sids[r + 1] >= 0 && sids[r + 1] < numel;
      if (first && second) {
        vec_routes<2>(f, weight, out_row, nrows, sids + r, top_k, partial);
      } else if (first || second) {
        vec_routes<1>(f, weight, out_row, nrows, first ? sids + r : sids + r + 1, top_k, partial);
      }
    }
  }
}

// One route a block (moe_vec_fused's walk): grid (as above, 1, routes). A route that is not cold and
// one of an expert in no tensor are not written.
template <int... kTypes>
__global__ void __maxnreg__(kVecRegisters) fitq_vec_kernel(
    const VecWeight f,
    const OtherWeights<sizeof...(kTypes)> others,
    const int32_t* __restrict__ ids,
    const int nrows,
    const int top_k) {
  constexpr bool kOthers = sizeof...(kTypes) > 0;
  const int32_t route = blockIdx.z;
  const int expert = ids[route];
  if (expert < 0) {
    return;
  }
  const int other_blocks = kOthers ? (nrows + blockDim.y - 1) / blockDim.y : 0;
  if constexpr (kOthers) {
    if (blockIdx.x < other_blocks) {
      const int row = blockIdx.x * blockDim.y + threadIdx.y;
      if (row < nrows && !f.has(expert) && expert >= others.tensors.lo[0] && expert < others.tensors.end) {
        gguf::moe_vec_nt_route<bf16_t, sizeof...(kTypes), 0, kTypes...>(
            others.tensors,
            expert,
            others.quantized,
            (bf16_t*)others.out,
            &route,
            f.k,
            nrows,
            others.stride,
            top_k,
            row);
      }
      return;
    }
  }
  if (!f.has(expert)) {
    return;
  }
  extern __shared__ int partial[];
  const int out_row = (blockIdx.x - other_blocks) * 32 * (blockDim.y / f.split);
  const int64_t expert_bytes = nrows / f.n * Layout(f.n, f.k).bytes;
  vec_routes<1>(f, f.weight + (expert - f.lo) * expert_bytes, out_row, nrows, &route, top_k, partial);
}

}  // namespace fitq
}  // namespace sglang
