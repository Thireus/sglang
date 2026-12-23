// SPDX-License-Identifier: Apache-2.0
//
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 /
// CC-BY-4.0, Copyright 2026 Morrowmake (the rotation and the 8-bit activations with one scale a vector).
//
// The activations of the cold experts in FITQ's 2-bit code (fitq.cuh): signs, Hadamard blocks, 8 bits.
// A vector is stored as its values + 128 (there is no dot product of unsigned and signed bytes on
// every GPU; the kernels take 128 times the row sums of the matrix off again), its scale and the sum of
// its signed values. A layer whose other cold experts are of ggml types needs those types' Q8_1 rows
// too: the same launch makes them, in blocks of threads of their own, with the bits of quantize_q8_1
// (gguf/quantize_q8_1.cuh) and of gguf_moe_cold_swiglu_q8 (which this file's SwiGLU repeats).
#pragma once

#include <sgl_kernel/quantization/gguf/ggml-common.h>

#include <sgl_kernel/quantization/fitq/fitq.cuh>

#include "../deepseek_v4/silu_and_mul_masked_post_quant.cuh"
#include <cstdint>

namespace sglang {
namespace fitq {

// The vectors' rows a launch writes.
struct ActRows {
  uint8_t* __restrict__ values;  // [rows, k]
  float* __restrict__ scale;     // [rows]
  int32_t* __restrict__ sum;     // [rows]
};

// The experts [lo, end) of a launch hold matrices in this code; the others' routes take Q8_1 rows.
struct ExpertRange {
  int lo, end;
  __device__ __forceinline__ bool has(const int expert) const {
    return expert >= lo && expert < end;
  }
};

// The largest magnitude over the CTA. Every thread calls it.
static __device__ __forceinline__ float block_max(float peak, float* __restrict__ warp_peaks) {
#pragma unroll
  for (int h = 16; h > 0; h >>= 1) {
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, h));
  }
  if (threadIdx.x == 0) {
    warp_peaks[threadIdx.y] = peak;
  }
  __syncthreads();
  peak = 1e-8f;
  for (int i = 0; i < blockDim.y; ++i) {
    peak = fmaxf(peak, warp_peaks[i]);
  }
  return peak;
}

// The k rotated values at `rotated` in 8 bits as row `row` of `out`. Every thread calls it, behind a
// barrier.
static __device__ __forceinline__ void quantize_row(
    const float* __restrict__ rotated,
    const int k,
    const float peak,
    const ActRows& out,
    const int64_t row,
    int* __restrict__ warp_sums) {
  const float to_code = __fdiv_rn(127.0f, peak);
  int sum = 0;
  for (int u = threadIdx.y * 32 + threadIdx.x; u < k / 16; u += blockDim.y * 32) {
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      w[i] = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int q = __float2int_rn(fminf(fmaxf(__fmul_rn(rotated[u * 16 + 4 * i + j], to_code), -127.0f), 127.0f));
        sum += q;
        w[i] |= (uint32_t)(q & 255) << (8 * j);
      }
      w[i] ^= 0x80808080u;  // + 128
    }
    ((uint4*)(out.values + row * k))[u] = make_uint4(w[0], w[1], w[2], w[3]);
  }
#pragma unroll
  for (int h = 16; h > 0; h >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, h);
  }
  if (threadIdx.x == 0) {
    warp_sums[threadIdx.y] = sum;
  }
  __syncthreads();
  if (threadIdx.x == 0 && threadIdx.y == 0) {
    int total = 0;
    for (int i = 0; i < blockDim.y; ++i) {
      total += warp_sums[i];
    }
    out.sum[row] = total;
    out.scale[row] = __fdiv_rn(peak, 127.0f);
  }
}

// The 32 neighbouring bf16 values of a row that thread u takes.
struct Run {
  uint4 q[4];

  __device__ __forceinline__ void load(const uint16_t* __restrict__ x) {
    const uint4* from = (const uint4*)x;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      q[i] = from[i];
    }
  }
  __device__ __forceinline__ void values(float* v) const {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t w[4] = {q[i].x, q[i].y, q[i].z, q[i].w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        v[8 * i + 2 * j] = bf16_value(w[j]);
        v[8 * i + 2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
      }
    }
  }
};

// One row of k bf16 activations: a thread holds 32 neighbouring values, then the 32nd part of a
// block. kBlock: the matrix's input block (256, 512 or 1,024). signs: those of the thread's values.
// shared: k floats + 2 words a warp.
template <int kBlock>
static __device__ __forceinline__ void rotate_input_row(
    const Run& x,
    const uint32_t signs,
    const ActRows& out,
    const int64_t row,
    const int k,
    float* __restrict__ shared) {
  static_assert(kBlock == 256 || kBlock == 512 || kBlock == 1024, "the input blocks of these kernels");
  constexpr int kRuns = kBlock / 32;
  constexpr float kNorm = kBlock == 256 ? 0.0625f : kBlock == 512 ? 0.04419417382415922f : 0.03125f;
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
  for (int c = u; c < k / kRuns; c += blockDim.y * 32) {
    float* at = shared + (c / 32) * kBlock + c % 32;
    float v[kRuns];
#pragma unroll
    for (int i = 0; i < kRuns; ++i) {
      v[i] = at[32 * i];
    }
    rotate_own<kRuns>(v);
#pragma unroll
    for (int i = 0; i < kRuns; ++i) {
      v[i] = __fmul_rn(v[i], kNorm);
      peak = fmaxf(peak, fabsf(v[i]));
      at[32 * i] = v[i];
    }
  }
  float* warp_words = shared + k;
  peak = block_max(peak, warp_words);
  quantize_row(shared, k, peak, out, row, (int*)(warp_words + blockDim.y));
}

// One row of k bf16 activations as quantize_q8_1 writes it (the blocks of its k columns): a thread
// takes a block of 32 values.
static __device__ __forceinline__ void q8_1_input_row(const Run& x, int32_t* __restrict__ row, const int k) {
  const int u = threadIdx.y * 32 + threadIdx.x;
  if (u >= k / 32) {
    return;
  }
  float v[32];
  x.values(v);
  float peak = 0.0f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    peak = fmaxf(peak, fabsf(v[i]));
  }
  const float d = __fdiv_rn(peak, 127.0f);
  int sum = 0;
  int32_t* block = row + 9 * u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    uint32_t w = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int8_t c = peak == 0.0f ? 0 : roundf(__fdiv_rn(v[4 * i + j], d));
      sum += c;
      w |= (uint32_t)(uint8_t)c << (8 * j);
    }
    block[1 + i] = (int32_t)w;
  }
  block[0] = (int32_t)((uint32_t)__half_as_ushort(__float2half(d)) |
                       ((uint32_t)__half_as_ushort(__float2half(__fmul_rn(d, (float)sum))) << 16));
}

// Whether a token has a route of this code's experts, and one of the other cold experts.
struct RouteKinds {
  bool mine, others;
};
static __device__ __forceinline__ RouteKinds
kinds_of(const int32_t* __restrict__ ids, const int top_k, const ExpertRange& experts) {
  RouteKinds k = {false, false};
  for (int r = 0; r < top_k; ++r) {
    const bool mine = experts.has(ids[r]);
    k.mine = k.mine || mine;
    k.others = k.others || (ids[r] >= 0 && !mine);
  }
  return k;
}

// grid (rows, 1) or, with Q8_1 rows wanted (q8 not null), (rows, 2): the CTAs of the first line rotate a
// row, those of the second quantise it. block (32, k / 1024 warps, rounded up). ids [rows, top_k]: a row
// no route of a kind reads is left alone (null: every row is made).
template <int kBlock>
__global__ void fitq_input_rows(
    const uint16_t* __restrict__ x,
    const char* __restrict__ matrix,
    const int32_t* __restrict__ ids,
    const ExpertRange experts,
    const ActRows out,
    int32_t* __restrict__ q8,
    const int top_k,
    const int k,
    const int n,
    const int q8_stride) {
  extern __shared__ __align__(16) float shared[];
  const int64_t row = blockIdx.x;
  const bool rotates = blockIdx.y == 0;
  const int u = threadIdx.y * 32 + threadIdx.x;
  // every load is issued before the first one is waited for: at one row the launch is its latency
  Run run;
  uint32_t signs = 0;
  if (u < k / 32) {
    run.load(x + row * k + 32 * u);
    if (rotates) {
      signs = ((const uint32_t*)(matrix + Layout(n, k).in_signs))[u];
    }
  }
  if (ids != nullptr) {
    const RouteKinds kinds = kinds_of(ids + row * top_k, top_k, experts);
    if (rotates ? !kinds.mine : !kinds.others) {
      return;
    }
  }
  if (rotates) {
    rotate_input_row<kBlock>(run, signs, out, row, k, shared);
  } else {
    q8_1_input_row(run, q8 + row * q8_stride, k);
  }
}

// The down projection's input of one route: the clamped SwiGLU of 128 gate and 128 up values a warp
// (v[i] = value 32 * i + lane of the warp's block), the expert's in signs, the Hadamard blocks of
// kBlock values, 8 bits. dim values, a warp a block of 128. shared: dim floats + 2 words a warp.
template <int kBlock>
static __device__ __forceinline__ void rotate_swiglu_row(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float limit,
    const uint4 in_signs,
    const ActRows& out,
    const int64_t row,
    const int dim,
    float* __restrict__ shared) {
  using namespace device;
  static_assert(kBlock == 256 || kBlock == 512 || kBlock == 1024, "the input blocks of these kernels");
  constexpr float kNorm = kBlock == 256 ? 0.0625f : kBlock == 512 ? 0.04419417382415922f : 0.03125f;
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
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    shared[128 * block + 32 * i + lane] = v[i];
  }
  __syncthreads();
#pragma unroll
  for (int h = 1; h < kBlock / 128; h <<= 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float o = shared[128 * (block ^ h) + 32 * i + lane];
      v[i] = (block & h) ? o - v[i] : v[i] + o;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      shared[128 * block + 32 * i + lane] = v[i];
    }
    __syncthreads();
  }
  float peak = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = __fmul_rn(v[i], kNorm);
    peak = fmaxf(peak, fabsf(v[i]));
    shared[128 * block + 32 * i + lane] = v[i];
  }
  float* warp_words = shared + dim;
  peak = block_max(peak, warp_words);
  quantize_row(shared, dim, peak, out, row, (int*)(warp_words + blockDim.y));
}

// gguf_moe_cold_swiglu_q8_kernel's row for a route of another type: its Q8_1 blocks only (what the
// vector kernels read). in_row: gate then up, bf16.
static __device__ __forceinline__ void
q8_1_swiglu_row(const uint16_t* __restrict__ in_row, int32_t* __restrict__ q_row, const int dim, const float limit) {
  using namespace device;
  using Vec = AlignedVector<bf16x2_t, 4>;
  const int vecs = dim / 8;
  const int vec = threadIdx.y * 32 + threadIdx.x;
  if (threadIdx.y >= (vecs + 31) / 32) {
    return;  // whole warps
  }
  const int lane = vec & 3;
  float v[8];
  if (vec < vecs) {
    const auto gate = ((const Vec*)in_row)[vec];
    const auto up = ((const Vec*)in_row)[vecs + vec];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const auto [v0, v1] = cast<fp32x2_t>(cast<bf16x2_t>(silu_and_mul<true>(gate[i], up[i], limit)));
      v[2 * i] = v0;
      v[2 * i + 1] = v1;
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = 0.0f;
    }
  }
  float peak = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    peak = fmaxf(peak, fabsf(v[i]));
  }
  peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2));
  peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 1));
  const float d = __fdiv_rn(peak, 127.0f);
  uint32_t words[2] = {0u, 0u};
  int sum = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int8_t c = peak == 0.0f ? 0 : roundf(__fdiv_rn(v[i], d));
    words[i / 4] |= (uint32_t)(uint8_t)c << (8 * (i % 4));
    sum += c;
  }
  sum += __shfl_xor_sync(0xffffffffu, sum, 2);
  sum += __shfl_xor_sync(0xffffffffu, sum, 1);
  if (vec < vecs) {
    int32_t* block = q_row + (vec / 4) * 9;
    block[1 + 2 * lane] = (int32_t)words[0];
    block[2 + 2 * lane] = (int32_t)words[1];
    if (lane == 0) {
      block[0] = (int32_t)((uint32_t)__half_as_ushort(__float2half(d)) |
                           ((uint32_t)__half_as_ushort(__float2half(__fmul_rn(d, (float)sum))) << 16));
    }
  }
}

// The matrices a SwiGLU launch reads the signs of: the gate/up tensor (two matrices an expert, dim rows
// each, hidden columns) and the down tensor (hidden rows, dim columns).
struct SwigluWeights {
  const char* __restrict__ w13;
  const char* __restrict__ w2;
  ExpertRange experts;
  int hidden;
};

// The largest grid: with at most this many rows every row has a CTA of its own.
constexpr int kSwigluMaxGrid = 4096;

// A decode call: row r of the gate/up output belongs to route r, whose expert is ids[r] (negative: no
// cold route). An expert of this code left its row in `rotated` (still rotated, float), one of another
// type in `h` (bf16). grid (min(rows, kSwigluMaxGrid)), block (32, dim / 128).
template <int kBlock, bool kOthers>
__global__ void fitq_swiglu_routes(
    const float* __restrict__ rotated,
    const uint16_t* __restrict__ h,
    const int32_t* __restrict__ ids,
    const SwigluWeights w,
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
    if (!w.experts.has(expert)) {
      if constexpr (kOthers) {
        q8_1_swiglu_row(h + row * 2 * dim, q8 + row * q8_stride, dim, limit);
      }
      continue;
    }
    const Layout at13(dim, w.hidden);
    const Layout at2(w.hidden, dim);
    const char* gate_matrix = w.w13 + (int64_t)(expert - w.experts.lo) * 2 * at13.bytes;
    const char* down_matrix = w.w2 + (int64_t)(expert - w.experts.lo) * at2.bytes;
    const uint4 gate_signs = ((const uint4*)(gate_matrix + at13.out_signs))[block];
    const uint4 up_signs = ((const uint4*)(gate_matrix + at13.bytes + at13.out_signs))[block];
    const uint4 in_signs = ((const uint4*)(down_matrix + at2.in_signs))[block];
    const float* from = rotated + row * 2 * dim + 128 * block;
    float gate[4], up[4];
    unrotate_block128(gate, from, gate_signs, lane);
    unrotate_block128(up, from + dim, up_signs, lane);
    __syncthreads();  // the row before has been read
    rotate_swiglu_row<kBlock>(gate, up, limit, in_signs, out, row, dim, shared);
  }
}

// A call on the tensor-core kernels: route r's row of the gate/up output is h[rows[r]] (bf16, in the
// matrices' basis; rows null: h[r]), and its vector goes to row rows[r] of `out`.
template <int kBlock>
__global__ void fitq_swiglu_rows(
    const uint16_t* __restrict__ h,
    const int32_t* __restrict__ ids,
    const int32_t* __restrict__ rows,
    const char* __restrict__ w2,
    const ExpertRange experts,
    const ActRows out,
    const int routes,
    const int hidden,
    const int dim,
    const float limit) {
  extern __shared__ __align__(16) float shared[];
  const int lane = threadIdx.x;
  const int block = threadIdx.y;
  for (int64_t route = blockIdx.x; route < routes; route += gridDim.x) {
    const int expert = ids[route];
    if (!experts.has(expert)) {
      continue;
    }
    const int64_t row = rows == nullptr ? route : rows[route];
    const Layout at2(hidden, dim);
    const uint4 in_signs = ((const uint4*)(w2 + (int64_t)(expert - experts.lo) * at2.bytes + at2.in_signs))[block];
    const uint16_t* from = h + row * 2 * dim + 128 * block + lane;
    float gate[4], up[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      gate[i] = bf16_value(from[32 * i]);
      up[i] = bf16_value(from[dim + 32 * i]);
    }
    __syncthreads();  // the row before has been read
    rotate_swiglu_row<kBlock>(gate, up, limit, in_signs, out, row, dim, shared);
  }
}

}  // namespace fitq
}  // namespace sglang
