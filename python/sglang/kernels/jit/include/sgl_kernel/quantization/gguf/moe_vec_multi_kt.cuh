// SPDX-License-Identifier: MIT
//
// GGUF MoE vector projection for several routes of one expert per CTA, for ik_llama.cpp's trellis
// types IQ1_KT (158), IQ2_KT (153), IQ3_KT (154) and IQ4_KT (155), with the dot product of a row
// split in two as the IQ2_S kernel's is (moe_vec_multi.cuh): the 32 values a thread takes of a
// weight block are made once (eight words of int8 and the scale of the sub-block), then
// multiplied with the activations of each route. The four types share the body; a type gives its
// unpack. The grid, the walk over the blocks of routes and the code built per route count are
// those of the kernel template (moe_vec_multi_gen.cuh), which stays the kernel of these types
// for blocks of more than kMoeVecMultiKtMaxBlock routes.
//
// A route's result is the value the single-route kernel writes for it (moe_vec_iqk with
// vec_dot_iq{1,2,3,4}_kt_q8_1, moe_vec_iqk.cuh):
//   - integers: the eight words are the generator's values for the same seeds (kt_trellis4 below
//     is iqk_trellis4 with another packing, an identity on integers), and a route's sum is the
//     same eight dp4a over them;
//   - floats, in the single-route kernel's order: the row scale (times 1.01f for IQ3_KT) times
//     the sub-block's integer scale, that product times the activation block's scale, that times
//     the integer sum added to the thread's running sum; a thread adds its blocks in the same
//     order and the warp reduction is the same.
// The index and scale bytes are read as the aligned 32-bit words that hold them: a trellis row is
// a float and blocks of whole words, so a row that starts on 4 bytes has every word on 4 bytes.
// JIT-only: the AOT build does not include this file.
#pragma once

#include "moe_vec_iqk.cuh"
#include <cstdint>

namespace sglang {
namespace gguf {

// Four steps of the generator of iqk_types.cuh from the state x, the first value in the low
// byte, each byte being the value plus 128. A value is s - 126, s the sum of the state's four
// 6-bit fields (0 to 252); its byte plus 128 is s + 2, which fits a byte without a carry, so the
// four ride the accumulator of the next step's dp4a (shifted one byte up, plus 2) in place of a
// shift and two masks per value.
static __device__ __forceinline__ uint32_t kt_trellis4_biased(uint32_t& x) {
  const uint32_t x1 = x * 0xCBAC1FEDu;
  const uint32_t x2 = x1 * 0xCBAC1FEDu;
  const uint32_t x3 = x2 * 0xCBAC1FEDu;
  const uint32_t x4 = x3 * 0xCBAC1FEDu;
  x = x4;
  uint32_t u = __dp4a(x4 & 0x3F3F3F3Fu, 0x01010101u, 2u);
  u = __dp4a(x3 & 0x3F3F3F3Fu, 0x01010101u, (u << 8) + 2u);
  u = __dp4a(x2 & 0x3F3F3F3Fu, 0x01010101u, (u << 8) + 2u);
  u = __dp4a(x1 & 0x3F3F3F3Fu, 0x01010101u, (u << 8) + 2u);
  return u;
}

// The word iqk_trellis4 returns: adding 128 to a byte flips its top bit.
static __device__ __forceinline__ int kt_trellis4(uint32_t& x) {
  return static_cast<int>(kt_trellis4_biased(x) ^ 0x80808080u);
}

// The word iqk_trellis4_signed returns (IQ3_KT: the magnitudes, negated where `signs` holds 0xff
// in the value's byte). A value is negative where the top bit of its biased byte is clear, and
// the byte wanted is the value negated where that and its sign differ: (v ^ c) - c per byte, c
// being 0xff there.
static __device__ __forceinline__ int kt_trellis4_signed(uint32_t& x, const uint32_t signs) {
  const uint32_t u = kt_trellis4_biased(x);
  const uint32_t c = (((~u ^ signs) & 0x80808080u) >> 7) * 0xFFu;
  return static_cast<int>(__vsub4((u ^ 0x80808080u) ^ c, c));
}

// A trellis type's half of the split.
// row_scale(row): the float the single-route kernel multiplies the sub-block's scale with.
// unpack(row, scale, i, ib32, w): the 32 values of sub-block ib32 of block i of the row as eight
// int8 words in w, in the order the single-route kernel multiplies them; returns the scale of
// the sub-block (row scale times its integer scale).
template <int kQuantType>
struct MoeVecMultiKt {
  static constexpr bool kServes = false;
};

// The largest block of routes the split body is taken for. Measured against the kernel template
// on an RTX 5090 (an expert of 4608 x 5120 and 5120 x 2304 values, 1 to 8 routes an expert): in
// kernels built for blocks of 4 routes the split body is 2 to 15 % faster at every route count
// for the four types; in kernels built for blocks of 8 it is faster for blocks of 1 or 2 routes
// and up to 14 % slower for full blocks.
constexpr int kMoeVecMultiKtMaxBlock = 4;

// The scale nibble of sub-block ib32 in the four scale bytes of an IQ2_KT or IQ3_KT block.
static __device__ __forceinline__ uint32_t kt_scale_nibble(const uint32_t scales, const int ib32) {
  return (scales >> (8 * (ib32 % 4) + 4 * (ib32 / 4))) & 0xf;
}

// IQ2_KT: four 16-bit indices in two words, the scale iq4k[4 bits].
template <>
struct MoeVecMultiKt<153> {
  static constexpr bool kServes = true;
  static constexpr int kBlockBytes = sizeof(block_iq2_kt);
  static __device__ __forceinline__ float row_scale(const void* __restrict__ row) {
    return *(const float*)row;
  }
  static __device__ __forceinline__ float
  unpack(const void* __restrict__ row, const float scale, const int i, const int ib32, int* w) {
    const block_iq2_kt* bq2 = (const block_iq2_kt*)((const char*)row + IQK_KT_ROW_META) + i;
    const uint32_t* ql = (const uint32_t*)(bq2->ql + 8 * ib32);
    const uint32_t q[2] = {ql[0], ql[1]};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t val = ((q[j / 2] >> 16 * (j % 2)) & 0xffff) + 4096;
      w[2 * j + 0] = kt_trellis4(val);
      w[2 * j + 1] = kt_trellis4(val);
    }
    const int ls = iqk_iq4k_values[kt_scale_nibble(*(const uint32_t*)bq2->scales, ib32)];
    return scale * ls;
  }
};

// IQ1_KT: four 13-bit indices (a byte of ql, 4 bits of qh, 1 bit of sh), the scale iq4k[4 bits
// of sh].
template <>
struct MoeVecMultiKt<158> {
  static constexpr bool kServes = true;
  static constexpr int kBlockBytes = sizeof(block_iq1_kt);
  static __device__ __forceinline__ float row_scale(const void* __restrict__ row) {
    return *(const float*)row;
  }
  static __device__ __forceinline__ float
  unpack(const void* __restrict__ row, const float scale, const int i, const int ib32, int* w) {
    const block_iq1_kt* bq1 = (const block_iq1_kt*)((const char*)row + IQK_KT_ROW_META) + i;
    const uint32_t sh = bq1->sh[ib32];
    const uint32_t ql = *(const uint32_t*)(bq1->ql + 4 * ib32);
    const uint32_t qh = *(const uint32_t*)(bq1->qh + 4 * (ib32 % 4));
    const int nibble = 4 * (ib32 / 4);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t val =
          ((ql >> 8 * j) & 0xff) + 4096 + (((qh >> (8 * j + nibble)) & 0xf) << 8) + (((sh >> (4 + j)) & 1) << 12);
      w[2 * j + 0] = kt_trellis4(val);
      w[2 * j + 1] = kt_trellis4(val);
    }
    const int ls = iqk_iq4k_values[sh & 0xf];
    return scale * ls;
  }
};

// IQ3_KT: the 16-bit indices of IQ2_KT for the magnitudes, a 4-bit scale, one sign bit a weight
// (bit w / 32 of qh[w % 32]); the row scale times 1.01f.
template <>
struct MoeVecMultiKt<154> {
  static constexpr bool kServes = true;
  static constexpr int kBlockBytes = sizeof(block_iq3_kt);
  static __device__ __forceinline__ float row_scale(const void* __restrict__ row) {
    return *(const float*)row * 1.01f;
  }
  static __device__ __forceinline__ float
  unpack(const void* __restrict__ row, const float scale, const int i, const int ib32, int* w) {
    const block_iq3_kt* bq3 = (const block_iq3_kt*)((const char*)row + IQK_KT_ROW_META) + i;
    const uint32_t* ql = (const uint32_t*)(bq3->ql + 8 * ib32);
    const uint32_t q[2] = {ql[0], ql[1]};
    const uint32_t* qh = (const uint32_t*)bq3->qh;
    const uint32_t mask = 0x01010101u << ib32;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      uint32_t val = ((q[j / 2] >> 16 * (j % 2)) & 0xffff) + 4096;
      w[2 * j + 0] = kt_trellis4_signed(val, __vcmpne4(qh[2 * j + 0] & mask, 0));
      w[2 * j + 1] = kt_trellis4_signed(val, __vcmpne4(qh[2 * j + 1] & mask, 0));
    }
    const int ls = kt_scale_nibble(*(const uint32_t*)bq3->scales, ib32);
    return scale * ls;
  }
};

// IQ4_KT: an index stands for 4 values, so a sub-block is eight 15-bit indices (a byte of ql, 4
// bits of qh, 3 bits of the sub-block's word); the word's bit 0 adds 32768 to the seeds and its
// bits 1-7 are the scale plus 64.
template <>
struct MoeVecMultiKt<155> {
  static constexpr bool kServes = true;
  static constexpr int kBlockBytes = sizeof(block_iq4_kt);
  static __device__ __forceinline__ float row_scale(const void* __restrict__ row) {
    return *(const float*)row;
  }
  static __device__ __forceinline__ float
  unpack(const void* __restrict__ row, const float scale, const int i, const int ib32, int* w) {
    const block_iq4_kt* bq4 = (const block_iq4_kt*)((const char*)row + IQK_KT_ROW_META) + i;
    const uint32_t sh = bq4->qs[ib32];
    const uint32_t idx0 = ((sh & 1) << 15) + 4096;
    // 8 words of sub-blocks, then 64 bytes of ql and 32 of qh
    const uint32_t ql[2] = {bq4->qs[8 + 2 * ib32], bq4->qs[9 + 2 * ib32]};
    const uint32_t qh[2] = {bq4->qs[24 + 2 * (ib32 % 4)], bq4->qs[25 + 2 * (ib32 % 4)]};
    const int nibble = 4 * (ib32 / 4);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      uint32_t val = ((ql[j / 4] >> 8 * (j % 4)) & 0xff) + (((qh[j / 4] >> (8 * (j % 4) + nibble)) & 0xf) << 8) +
                     (((sh >> (8 + 3 * j)) & 7) << 12) + idx0;
      w[j] = kt_trellis4(val);
    }
    const int ls = (sh & 0xff) >> 1;
    return scale * (ls - 64);
  }
};

// The words of a row the unpacks read: a row header of 4 bytes and blocks of whole words.
static_assert(IQK_KT_ROW_META == 4, "a trellis row starts with a float");
static_assert(
    sizeof(block_iq1_kt) % 4 == 0 && sizeof(block_iq2_kt) % 4 == 0 && sizeof(block_iq3_kt) % 4 == 0 &&
        sizeof(block_iq4_kt) % 4 == 0,
    "trellis blocks are whole 4-byte words");

// Whether a kernel built for blocks of `block` routes takes the split body for a tensor of type
// kQuantType (a launch for several weight tensors asks; the kernel below is the split body's).
template <int kQuantType>
constexpr __host__ __device__ bool moe_vec_multi_kt_serves(const int block) {
  return MoeVecMultiKt<kQuantType>::kServes && block <= kMoeVecMultiKtMaxBlock;
}

// The sum of one route over the unpacked sub-block w: the eight dp4a of the single-route kernel.
static __device__ __forceinline__ int kt_dot(const int* w, const block_q8_1* __restrict__ bq8_1) {
  const int* q8 = (const int*)bq8_1->qs;
  int sumi = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    sumi = __dp4a(w[j], q8[j], sumi);
  }
  return sumi;
}

// The routes sids[0..kN) of one expert through the weight row at `x` (its header first): the
// sub-block of the thread is unpacked once and multiplied with each route's activations. kN is a
// compile-time count: no test inside the loops. The arguments of moe_vec_multi_gen_routes.
template <typename scalar_t, int kQuantType, int kN>
static __device__ __forceinline__ void moe_vec_multi_kt_routes(
    const void* __restrict__ x,
    const void* __restrict__ vy,
    scalar_t* __restrict__ dst,
    const int32_t* __restrict__ sids,
    const int blocks_per_row,
    const int nrows,
    const int token_stride,
    const int top_k,
    const int row) {
  using Kt = MoeVecMultiKt<kQuantType>;
  constexpr int kSub = QK_K / QK8_1;  // sub-blocks of 32 values per block: one a thread, as moe_vec_iqk
  const int ib32 = threadIdx.x % kSub;
  const block_q8_1* y[kN];
  float tmp[kN];
#pragma unroll
  for (int r = 0; r < kN; ++r) {
    y[r] = (const block_q8_1*)(((const int*)vy) + (int64_t)(sids[r] / top_k) * token_stride);
    tmp[r] = 0.0f;
  }

  const float scale = Kt::row_scale(x);
  for (int i = threadIdx.x / kSub; i < blocks_per_row; i += WARP_SIZE / kSub) {
    int w[8];
    const float dl = Kt::unpack(x, scale, i, ib32, w);
#pragma unroll
    for (int r = 0; r < kN; ++r) {
      const block_q8_1* bq8_1 = y[r] + i * kSub + ib32;
      const int sumi = kt_dot(w, bq8_1);
      tmp[r] += dl * __low2float(bq8_1->ds) * sumi;
    }
  }

#pragma unroll
  for (int r = 0; r < kN; ++r) {
    float t = tmp[r];
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
      t += SGLANG_SHFL_XOR_SYNC(uint32_t(-1), t, mask);
    }
    if (threadIdx.x == 0) {
      dst[(int64_t)sids[r] * nrows + row] = t;
    }
  }
}

// The same for a block of kRoutes ids of which each is tested (a block with a hole, or a build
// without the per-count code): the sub-block is still unpacked once for the block.
template <typename scalar_t, int kQuantType, int kRoutes>
static __device__ __forceinline__ void moe_vec_multi_kt_tested(
    const void* __restrict__ x,
    const void* __restrict__ vy,
    scalar_t* __restrict__ dst,
    const int32_t* __restrict__ sids,
    const int blocks_per_row,
    const int nrows,
    const int token_stride,
    const int top_k,
    const int numel,
    const int row) {
  using Kt = MoeVecMultiKt<kQuantType>;
  constexpr int kSub = QK_K / QK8_1;
  const int ib32 = threadIdx.x % kSub;
  int route[kRoutes];
  const block_q8_1* y[kRoutes];
  float tmp[kRoutes];
#pragma unroll
  for (int r = 0; r < kRoutes; ++r) {
    const int sid = sids[r];
    const bool ok = sid >= 0 && sid < numel;
    route[r] = ok ? sid : -1;
    y[r] = (const block_q8_1*)(((const int*)vy) + (int64_t)(ok ? sid / top_k : 0) * token_stride);
    tmp[r] = 0.0f;
  }

  const float scale = Kt::row_scale(x);
  for (int i = threadIdx.x / kSub; i < blocks_per_row; i += WARP_SIZE / kSub) {
    int w[8];
    const float dl = Kt::unpack(x, scale, i, ib32, w);
#pragma unroll
    for (int r = 0; r < kRoutes; ++r) {
      if (route[r] < 0) {
        continue;
      }
      const block_q8_1* bq8_1 = y[r] + i * kSub + ib32;
      const int sumi = kt_dot(w, bq8_1);
      tmp[r] += dl * __low2float(bq8_1->ds) * sumi;
    }
  }

#pragma unroll
  for (int r = 0; r < kRoutes; ++r) {
    float t = tmp[r];
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
      t += SGLANG_SHFL_XOR_SYNC(uint32_t(-1), t, mask);
    }
    if (threadIdx.x == 0 && route[r] >= 0) {
      dst[(int64_t)route[r] * nrows + row] = t;
    }
  }
}

// grid (ceil(nrows / blockDim.y), lanes), block (32, rows per CTA): the launch and the arguments
// of moe_vec_multi_gen, whose comment describes them, for a trellis type. A block whose routes
// come first runs the split body built for its count; any other block (and every block of a
// build without kPrefix) is unpacked once and its ids are tested.
template <typename scalar_t, int kQuantType, int kRoutes, bool kPrefix>
static __global__ void moe_vec_multi_kt(
    const void* __restrict__ vx,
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
    const int expert_lo,
    const int expert_hi,
    const int max_blocks) {
  static_assert(kRoutes == 2 || kRoutes == 4 || kRoutes == 8, "2, 4 or 8 routes a block");
  using Kt = MoeVecMultiKt<kQuantType>;
  static_assert(Kt::kServes, "a trellis type");
  const int row = blockIdx.x * blockDim.y + threadIdx.y;
  if (row >= nrows) {
    return;
  }
  const int num_blocks = min(num_post_padded[0] / kRoutes, max_blocks);
  const int blocks_per_row = ncols / QK_K;
  const int64_t row_size = IQK_KT_ROW_META + (int64_t)blocks_per_row * Kt::kBlockBytes;

  for (int jb = blockIdx.y; jb < num_blocks; jb += gridDim.y) {
    const int expert = expert_ids[jb];
    if (expert < expert_lo || expert >= expert_hi) {
      continue;
    }
    const int32_t* sids = sorted_ids + jb * kRoutes;
    const void* x = (const char*)vx + ((int64_t)(expert - expert_lo) * nrows + row) * row_size;

    int valid = 0;   // routes of the block
    int prefix = 0;  // leading routes of the block
#pragma unroll
    for (int r = 0; r < kRoutes; ++r) {
      const bool ok = sids[r] >= 0 && sids[r] < numel;
      valid += ok;
      prefix += ok && prefix == r;
    }
    if (valid == 0) {
      continue;
    }

    if (kPrefix && prefix == valid) {
// One straight-line body per route count; the count is the same for every thread of the warp.
#define SGLANG_VEC_MULTI_KT_CASE(N)                                           \
  case N:                                                                     \
    if constexpr (N <= kRoutes) {                                             \
      moe_vec_multi_kt_routes<scalar_t, kQuantType, N>(                       \
          x, vy, dst, sids, blocks_per_row, nrows, token_stride, top_k, row); \
    }                                                                         \
    break;
      switch (valid) {
        SGLANG_VEC_MULTI_KT_CASE(1)
        SGLANG_VEC_MULTI_KT_CASE(2)
        SGLANG_VEC_MULTI_KT_CASE(3)
        SGLANG_VEC_MULTI_KT_CASE(4)
        SGLANG_VEC_MULTI_KT_CASE(5)
        SGLANG_VEC_MULTI_KT_CASE(6)
        SGLANG_VEC_MULTI_KT_CASE(7)
        SGLANG_VEC_MULTI_KT_CASE(8)
        default:
          break;
      }
#undef SGLANG_VEC_MULTI_KT_CASE
      continue;
    }

    moe_vec_multi_kt_tested<scalar_t, kQuantType, kRoutes>(
        x, vy, dst, sids, blocks_per_row, nrows, token_stride, top_k, numel, row);
  }
}

}  // namespace gguf
}  // namespace sglang
