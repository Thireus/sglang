// SPDX-License-Identifier: Apache-2.0
//
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 /
// CC-BY-4.0, Copyright 2026 Morrowmake (the codes of FITQ 2.0 and their integer product).
//
// The tensor-core projection (prompts) of cold experts in FITQ 2.0's codes (fitq_codes.cuh), the code a
// template parameter, for a layer whose experts are in any number of these codes and in ggml types
// beside them: ONE launch, a list of tensors, each of one type. A block of threads owns up to kWide
// routes of one expert and kHalves times 128 of its output rows; eight warps, a half, own 128 rows (one
// output rotation block), and the halves share the activations. A block of a ggml type's expert is the
// staged kernel's (gguf_mma/mmq_nt_staged.cuh, unchanged).
//
// The packed words and the 8-bit activations of the next steps of columns travel to shared memory by
// asynchronous copies while the current step is multiplied: as many steps as the block's memory holds
// for the code and the routes in use (CodeStage). A lane decodes whole rows of a tile (CodeRow) straight
// into the registers the products want: no unpacked tile is stored, and a stored word is read once or
// twice, not once for every four values. The sums stay exact int32 over the whole row; the rows are then
// centred, scaled, rotated back and written as bf16.
#pragma once

#include <sgl_kernel/quantization/fitq/fitq_codes.cuh>
#include <sgl_kernel/quantization/fitq/fitq_mmq.cuh>
#include <sgl_kernel/quantization/gguf_mma/mmq_nt_staged.cuh>

#include <cstdint>

namespace sglang {
namespace fitq {

constexpr bool is_code(const int type) {
  return code_index(type) >= 0;
}

// The tensors of a launch: tensor g holds the experts lo[g] .. end[g] - 1, all of one type.
template <int kCount>
struct CodesArgs {
  const char* x[kCount];               // [experts, matrices, a matrix] or [experts, matrices * n, a ggml row]
  int lo[kCount], end[kCount];         // ascending
  const uint8_t* __restrict__ values;  // [tokens, k], + 128: the rotated activations of the codes
  const float* __restrict__ scale;     // [tokens]
  const int32_t* __restrict__ sum;     // [tokens], of the signed values
  const int* __restrict__ others;      // block_q8_1_mmq [k / 128][tokens]: the ggml types' activations
  const int32_t* __restrict__ sorted_ids;
  const int32_t* __restrict__ sorted_rows;  // null: a route's row is its id
  const int32_t* __restrict__ expert_ids;
  const int32_t* __restrict__ num_post_padded;
  uint16_t* __restrict__ out;  // bf16 [rows, matrices * n]
  int n, k, matrices, top_k, tokens, numel;
};

// The shared memory of a block: the routes' output rows, activation rows, sums and scales, then a pool
// for the staged steps, which the rotation at the end uses again. One block of two halves or two blocks
// of one half fill a multiprocessor.
template <int kWide>
constexpr int kCodesHeadBytes = 4 * kWide * 4;
template <int kWide, int kHalves>
constexpr int kCodesPoolBytes = gguf_mma::kStSharedMax / (3 - kHalves) / 256 * 256 - kCodesHeadBytes<kWide>;

// How a block stages the words of a code and the activations of kGroups * 8 routes.
template <int kType, int kWide, int kHalves, int kGroups>
struct CodeStage {
  static constexpr int kWords = Code<kType>::kWords;
  static constexpr int kPool = kCodesPoolBytes<kWide, kHalves>;
  static constexpr int kMaxDepth = 4;
  static constexpr int step_bytes(const int tiles) {
    return kHalves * 8 * tiles * kWords * 4 + kGroups * 8 * tiles * 16;
  }
  // The tiles of 16 columns a step: 16, or 8 where the pool holds too few steps of 16.
  static constexpr int kTiles = kWords % 4 != 0 || kPool / step_bytes(16) >= 3 ? 16 : 8;
  static constexpr int kColumns = 16 * kTiles;
  static constexpr int kHalfWords = 8 * kTiles * kWords;  // of a half and a step
  static constexpr int kStepBytes = step_bytes(kTiles);
  // The steps in shared memory: one is multiplied while the others are on their way.
  static constexpr int kDepth = kPool / kStepBytes < kMaxDepth ? kPool / kStepBytes : kMaxDepth;
  static_assert(kDepth >= 2, "two staged steps do not fit the block");

  // Word `word` of the step's first tile in the staged words of a tile row, and what a tile adds.
  static constexpr __device__ __forceinline__ int word_first(const int word) {
    return 4 * kTiles * (word / 4) + word % 4;
  }
  static constexpr __device__ __forceinline__ int word_stride(const int word) {
    return code_word_stride(kWords, word);
  }
};

template <int kPending>
static __device__ __forceinline__ void copy_wait_but() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(kPending) : "memory");
}

// The words of step g of the 8 tile rows at `words`: whole vectors of 16 bytes, in the packed order.
template <class Stage>
static __device__ __forceinline__ void stage_code_words(
    const uint4* __restrict__ words, uint32_t* __restrict__ stage, const int k, const int g, const int tid) {
  constexpr int kRowVecs = Stage::kTiles * Stage::kWords / 4;  // of a tile row and a step
  constexpr int kChunkVecs = 4 * Stage::kWords;                // of a tile row and 256 columns
  constexpr int kVecs = 8 * kRowVecs;
  const size_t row_vecs = (size_t)(k / kStep) * kChunkVecs;
#pragma unroll
  for (int m = 0; m < (kVecs + kMmqThreads - 1) / kMmqThreads; ++m) {
    const int v = tid + kMmqThreads * m;
    if (kVecs % kMmqThreads == 0 || v < kVecs) {
      const int at = v % kRowVecs;
      size_t from;
      if constexpr (Stage::kTiles == 16) {
        from = (size_t)g * kChunkVecs + at;
      } else {  // a half of the 16 tiles of each group of words
        from = (size_t)(g / 2) * kChunkVecs + 16 * (at / 8) + 8 * (g % 2) + at % 8;
      }
      copy_async(stage + 4 * v, words + (v / kRowVecs) * row_vecs + from);
    }
  }
}

// The activations of step g of the first kGroups * 8 routes, by all threads of the block.
template <class Stage, int kGroups, int kHalves>
static __device__ __forceinline__ void stage_code_values(
    const uint8_t* __restrict__ values,
    const int* __restrict__ from,
    char* __restrict__ stage,
    const int k,
    const int g) {
  constexpr int kRowVecs = Stage::kColumns / 16;
  constexpr int kVecs = kGroups * 8 * kRowVecs;
  constexpr int kThreads = kHalves * kMmqThreads;
#pragma unroll
  for (int m = 0; m < (kVecs + kThreads - 1) / kThreads; ++m) {
    const int v = threadIdx.y * 32 + threadIdx.x + kThreads * m;
    if (v < kVecs) {
      const int j = v / kRowVecs;
      copy_async(stage + 16 * v, values + (size_t)from[j] * k + g * Stage::kColumns + 16 * (v % kRowVecs));
    }
  }
}

// How a thread makes the 16 neighbouring values of a tile's row: all it has to know before its loop. The
// windows of a row's steps lie in the 64 stream bits that end with the row, so two or three coded words
// give them all; the rows r and r + 8 of a tile differ in the word numbers only.
template <int kType>
struct CodeRow {
  static constexpr CodeInfo kC = Code<kType>::kInfo;
  static constexpr int kSteps = 16 / kC.values;      // of a row
  static constexpr int kQuads = kC.values / 4;       // registers of four values a step
  static constexpr int kRowBits = kSteps * kC.bits;  // new stream bits a row
  static constexpr int kSpan = kC.window + (kSteps - 1) * kC.bits;
  static constexpr bool kAligned = kRowBits % 32 == 0;  // a row ends with a word
  // the rows' shifts (below) are multiples of this
  static constexpr int kShiftStep = kRowBits % 32 == 0 ? 32 : kRowBits % 16 == 0 ? 16 : kRowBits % 8 == 0 ? 8 : 4;
  static_assert(kRowBits % 4 == 0 && kSpan <= 64);
  static constexpr int kCoded = kAligned || 32 - kShiftStep + kSpan <= 64 ? 2 : 3;
  static constexpr int kPlain = kC.plain == 4 ? 2 : kC.plain > 0 && kC.plain != 3 ? 1 : 0;

  int shift;  // the row's end lies so many bits before the end of its last word
  uint32_t mul[kSteps], mul_b[kSteps];
  int plain_shift;                         // 1 plain bit: the row is the low or the high half of its word's bytes
  CodePlace split[kC.plain == 3 ? 4 : 1];  // 3 plain bits: a register's two pieces

  __device__ __forceinline__ explicit CodeRow(const int row) {
    shift = (32 - (row + 1) * kRowBits % 32) % 32;
#pragma unroll
    for (int s = 0; s < kSteps; ++s) {
      mul[s] = code_multiplier(0, (row * kSteps + s) % 4);
      mul_b[s] = code_multiplier(1, (row * kSteps + s) % 4);
    }
    plain_shift = 4 * (row % 2);
    if constexpr (kC.plain == 3) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        split[c] = code_place<kType>(row, c);
      }
    }
  }

  // Coded word i of a row, the last one first, and its plain word i, numbered in the whole tile.
  static __device__ __forceinline__ int coded(const int row, const int i) {
    return (((row + 1) * kRowBits - 1) / 32 + kC.coded_words() - i) % kC.coded_words();
  }
  static __device__ __forceinline__ int plain(const int row, const int i) {
    return kC.coded_words() + (kC.plain == 1 ? row / 2 : kC.plain == 2 ? row : 2 * row + i);
  }

  // The row's values, four a register. w: the words coded(row, i); f: the words plain(row, i); fine(word): any
  // word of the row's tile, for 3 plain bits (hi: the row is one of the tile's last 8).
  template <class Fine>
  __device__ __forceinline__ void
  values(uint32_t* __restrict__ q, const uint32_t* w, const uint32_t* f, const Fine& fine, const int hi) const {
    uint32_t last = w[0], before = w[1];  // the 64 bits that end with the row
    if constexpr (!kAligned) {
      last = __funnelshift_r(w[0], w[1], shift);
      before = kCoded == 3 ? __funnelshift_r(w[1], w[kCoded - 1], shift) : w[1] >> shift;
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int s = c / kQuads;
      const int back = (kSteps - 1 - s) * kC.bits;
      CodePlace p{};
      uint32_t plain_a = 0, plain_b = 0;
      if constexpr (kC.plain == 3) {
        p = split[c];
        plain_a = fine(p.plain + 12 * hi);
        plain_b = fine(p.plain_b + 12 * hi);
      } else if constexpr (kC.plain > 0) {
        plain_a = kC.plain == 1 ? f[0] >> plain_shift : f[kC.plain == 4 ? c / 2 : 0];
        p.plain_shift = kC.plain == 1 ? c : kC.plain == 2 ? 2 * c : 4 * (c % 2);
        p.plain_mask = kC.plain == 1 ? 0x01010101u : kC.plain == 2 ? 0x03030303u : 0x0F0F0F0Fu;
      }
      const int part = c % kQuads;
      p.shift = 0;
      p.mul = kC.rule == CodeRule::kTwoNibbles && part == 1 ? mul_b[s] : mul[s];
      p.mul_b = mul_b[s];
      p.pick = (kC.rule == CodeRule::kNibble ? 4 : 2) * part;
      const uint32_t x = back == 0 ? last : __funnelshift_r(last, before, back);
      q[c] = code_values<kType>(p, x, 0u, plain_a, plain_b);
    }
  }
};

// The integer sums of the block: c[4 * group ..] as an m16n8k32 product leaves them for the warp's tile row.
// A lane holds the values of the tile's rows lane / 4 and lane / 4 + 8 for a whole tile, every fourth one:
// the 64 columns of two products are taken in the order that puts a tile's 16 columns with one lane, in both
// operands alike, so the lane decodes whole rows and reads its activations as one vector.
template <int kType, class Stage, int kGroups, int kHalves>
static __device__ __forceinline__ void code_mmq_sums(
    const uint8_t* __restrict__ values,
    const int k,
    const MmqPlace& at,
    const uint4* __restrict__ words,
    const int* __restrict__ from,
    char* __restrict__ pool,
    int* c) {
  using Row = CodeRow<kType>;
  constexpr int kDepth = Stage::kDepth;
  const int steps = k / Stage::kColumns;
  const int lane = at.lane;
  const Row code(lane / 4);
  // where a word of the lane's first tile lies in the half's staged words, and what four tiles add
  struct Word {
    int first, stride;
  };
  const auto place = [&](const int word) {
    const int stride = Stage::word_stride(word);
    return Word{at.warp * Stage::kTiles * Stage::kWords + Stage::word_first(word) + (lane & 3) * stride, 4 * stride};
  };
  Word coded[2][Row::kCoded], plain[2][Row::kPlain + 1];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
#pragma unroll
    for (int i = 0; i < Row::kCoded; ++i) {
      coded[r][i] = place(Row::coded(lane / 4 + 8 * r, i));
    }
#pragma unroll
    for (int i = 0; i < Row::kPlain; ++i) {
      plain[r][i] = place(Row::plain(lane / 4 + 8 * r, i));
    }
  }

  // a step in the pool: the words of each half, then the activations
  const auto stage_step = [&](const int buffer, const int g) {
    char* to = pool + buffer * Stage::kStepBytes;
    if (g < steps) {
      stage_code_words<Stage>(words, (uint32_t*)to + at.half * Stage::kHalfWords, k, g, at.tid);
      stage_code_values<Stage, kGroups, kHalves>(values, from, to + kHalves * Stage::kHalfWords * 4, k, g);
    }
    copy_commit();
  };
#pragma unroll
  for (int i = 0; i < kDepth - 1; ++i) {
    stage_step(i, i);
  }
  copy_wait_but<kDepth - 2>();
  __syncthreads();
  int buffer = 0;
  for (int g = 0; g < steps; ++g) {
    // the step before left its buffer
    stage_step(buffer == 0 ? kDepth - 1 : buffer - 1, g + kDepth - 1);
    const uint32_t* x = (const uint32_t*)(pool + buffer * Stage::kStepBytes) + at.half * Stage::kHalfWords;
    const char* y = pool + buffer * Stage::kStepBytes + kHalves * Stage::kHalfWords * 4;
#pragma unroll
    for (int q = 0; q < Stage::kTiles / 4; ++q) {  // 64 columns: four tiles, two products a route group
      const auto word = [&](const Word& w) { return x[w.first + (Stage::kWords % 4 == 0 ? 16 : w.stride) * q]; };
      uint32_t v[2][4];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        uint32_t w[Row::kCoded], f[Row::kPlain + 1];
#pragma unroll
        for (int i = 0; i < Row::kCoded; ++i) {
          w[i] = word(coded[r][i]);
        }
#pragma unroll
        for (int i = 0; i < Row::kPlain; ++i) {
          f[i] = word(plain[r][i]);
        }
        const auto fine = [&](const int number) { return word(place(number)); };
        code.values(v[r], w, f, fine, r);
      }
      const uint32_t a0[4] = {v[0][0], v[1][0], v[0][1], v[1][1]};
      const uint32_t a1[4] = {v[0][2], v[1][2], v[0][3], v[1][3]};
#pragma unroll
      for (int i = 0; i < kGroups; ++i) {
        const uint4 b = *(const uint4*)(y + (i * 8 + lane / 4) * Stage::kColumns + q * 64 + (lane & 3) * 16);
        const uint32_t b0[2] = {b.x, b.y}, b1[2] = {b.z, b.w};
        multiply(c + 4 * i, a0, b0);
        multiply(c + 4 * i, a1, b1);
      }
    }
    buffer = buffer + 1 == kDepth ? 0 : buffer + 1;
    copy_wait_but<kDepth - 2>();
    __syncthreads();  // this step's stage has been read, the next step's has landed
  }
}

// What the sums of the thread's two rows need, read while the block multiplies.
struct CodeRows {
  float scale[2];
  int32_t offset[2];
};

// The sums as rows: centred and scaled, the 128 rows of each route rotated back, bf16.
// scratch: kGroups * 8 * 128 floats.
template <int kType, int kGroups>
static __device__ __forceinline__ void code_mmq_finish(
    uint16_t* __restrict__ out,
    const int width,
    const MmqPlace& at,
    const CodeRows& rows,
    const uint4 signs,
    const int out_row0,
    const int* __restrict__ to,
    const int* __restrict__ sum_a,
    const float* __restrict__ act_scale,
    float* __restrict__ scratch,
    const int* c) {
  const int lane = at.lane;
  const int row = 16 * at.warp + lane / 4;  // of the 128: this one and the one 8 further
  const int pair = 2 * (lane & 3);          // the group's routes: this one and the next
#pragma unroll
  for (int g = 0; g < kGroups; ++g) {
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {  // bit 0: the route, bit 1: the row
      const int j = 8 * g + pair + (i & 1);
      const int acc = (int)((uint32_t)c[4 * g + i] - (uint32_t)rows.offset[i >> 1]);
      v[i] = code_finish<kType>(acc, sum_a[j], act_scale[j], rows.scale[i >> 1]);
    }
    // the bits of the row's index in ascending order: 0 to 2 are the lane's, 3 is the pair of rows
#pragma unroll
    for (int h = 4; h < 32; h <<= 1) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float o = __shfl_xor_sync(0xffffffffu, v[i], h);
        v[i] = (lane & h) ? o - v[i] : v[i] + o;
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int j = 8 * g + pair + i;
      scratch[j * kRowBlock + row] = v[i] + v[i + 2];
      scratch[j * kRowBlock + row + 8] = v[i] - v[i + 2];
    }
  }
  const uint32_t word[4] = {signs.x, signs.y, signs.z, signs.w};
  __syncthreads();
  // bits 4 to 6: a thread takes the 8 values 16 apart of two neighbouring rows of a route
#pragma unroll
  for (int m = 0; m < (kGroups * 64 + kMmqThreads - 1) / kMmqThreads; ++m) {
    const int u = at.tid + kMmqThreads * m;
    if (u >= kGroups * 64) {
      continue;
    }
    const int j = u / 8;
    const int first = 2 * (u & 7);
    if (to[j] < 0) {
      continue;
    }
    float v0[8], v1[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float2 z = *(const float2*)(scratch + j * kRowBlock + 16 * i + first);
      v0[i] = z.x;
      v1[i] = z.y;
    }
    rotate_own<8>(v0);
    rotate_own<8>(v1);
    uint32_t* row_out = (uint32_t*)(out + (size_t)to[j] * width + out_row0 + first);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int bit = (i & 1) * 16 + first;
      const uint32_t a = bf16_bits(flip_sign(__fmul_rn(v0[i], kOutNorm), word[i / 2], bit));
      const uint32_t b = bf16_bits(flip_sign(__fmul_rn(v1[i], kOutNorm), word[i / 2], bit + 1));
      row_out[8 * i] = a | (b << 16);
    }
  }
}

// The work of a block for the routes from col0 on of `expert`, the tensor's: rows 128 * kHalves * it on.
template <int kType, int kWide, int kHalves, int kCount>
static __device__ __forceinline__ void code_mmq_block(
    const CodesArgs<kCount>& p,
    const char* __restrict__ tensor,
    const int expert,
    char* __restrict__ shared,
    const int col0,
    const int it) {
  static_assert(kWide == 16 || kWide == 32 || kWide == 64, "16, 32 or 64 routes a block");
  // at 0.5 bits this is more than two staged steps take
  static_assert(
      kHalves * kWide * kRowBlock * 4 <= kCodesPoolBytes<kWide, kHalves>, "the rotation's scratch fits the pool");
  int* to = (int*)shared;
  int* from = to + kWide;
  int* sum_a = from + kWide;
  float* act_scale = (float*)(sum_a + kWide);
  char* pool = shared + kCodesHeadBytes<kWide>;

  const MmqPlace at;
  const int out_row0 = (kHalves * it + at.half) * kRowBlock;
  const int matrix = out_row0 / p.n;
  const int row0 = out_row0 - matrix * p.n;
  const CodeLayout parts(Code<kType>::kWords, p.n, p.k);
  const char* x = tensor + ((int64_t)expert * p.matrices + matrix) * parts.bytes;
  const uint4* words = (const uint4*)x + (size_t)(row0 / 16) * (p.k / kStep) * (4 * Code<kType>::kWords);

  const int j0 = threadIdx.y * 32 + threadIdx.x;
  if (j0 < kWide) {
    const int id = p.sorted_ids[col0 + j0];
    const bool ok = id >= 0 && id < p.numel;
    const int row = ok ? id / p.top_k : 0;
    from[j0] = row;
    to[j0] = ok ? (p.sorted_rows != nullptr ? p.sorted_rows[col0 + j0] : id) : -1;
    sum_a[j0] = p.sum[row];
    act_scale[j0] = p.scale[row];
  }
  // the thread's rows of the matrix: of the 128, this one and the one 8 further
  const int row = row0 + 16 * at.warp + at.lane / 4;
  const float unit = ((const float*)(x + parts.header))[1];
  const float* scales = (const float*)(x + parts.scales) + row;
  const int32_t* sums = (const int32_t*)(x + parts.sums) + row;
  const CodeRows rows = {{__fmul_rn(scales[0], unit), __fmul_rn(scales[8], unit)}, {128 * sums[0], 128 * sums[8]}};
  const uint4 signs = ((const uint4*)(x + parts.out_signs))[row0 / kRowBlock];
  __syncthreads();
  // groups of 8 routes in use: up to the last column that holds a route
  int groups = 0;
#pragma unroll
  for (int g = 0; g < kWide / 8; ++g) {
    bool any = false;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      any = any || to[8 * g + j] >= 0;
    }
    if (any) {
      groups = g + 1;
    }
  }
  float* scratch = (float*)pool + at.half * kWide * kRowBlock;
// One straight-line body per group count; the count is the same for every thread of the block.
#define SGLANG_FITQ_CODE_CASE(G)                                                                                       \
  case G:                                                                                                              \
    if constexpr (G <= kWide / 8) {                                                                                    \
      int c[4 * G];                                                                                                    \
      for (int i = 0; i < 4 * G; ++i) {                                                                                \
        c[i] = 0;                                                                                                      \
      }                                                                                                                \
      using Stage = CodeStage<kType, kWide, kHalves, G>;                                                               \
      code_mmq_sums<kType, Stage, G, kHalves>(p.values, p.k, at, words, from, pool, c);                                \
      code_mmq_finish<kType, G>(p.out, p.matrices * p.n, at, rows, signs, out_row0, to, sum_a, act_scale, scratch, c); \
    }                                                                                                                  \
    break;
  switch (groups) {
    SGLANG_FITQ_CODE_CASE(1)
    SGLANG_FITQ_CODE_CASE(2)
    SGLANG_FITQ_CODE_CASE(3)
    SGLANG_FITQ_CODE_CASE(4)
    SGLANG_FITQ_CODE_CASE(5)
    SGLANG_FITQ_CODE_CASE(6)
    SGLANG_FITQ_CODE_CASE(7)
    SGLANG_FITQ_CODE_CASE(8)
    default:
      break;  // no route in the block
  }
#undef SGLANG_FITQ_CODE_CASE
}

// The bytes of a block for a tensor of kType.
template <int kType, int kWide, int kHalves>
constexpr __host__ __device__ int codes_type_shared_bytes() {
  if constexpr (is_code(kType)) {
    return kCodesHeadBytes<kWide> + kCodesPoolBytes<kWide, kHalves>;
  } else {
    return gguf_mma::mmq_nt_staged_shared_words<kWide, kType>() * 4;
  }
}

template <int kWide, int kHalves, int... kTypes>
constexpr __host__ __device__ int codes_shared_bytes() {
  int most = 0;
  ((most = codes_type_shared_bytes<kTypes, kWide, kHalves>() > most ? codes_type_shared_bytes<kTypes, kWide, kHalves>()
                                                                    : most),
   ...);
  return most;
}

// The block's work for `expert`, looked up from tensor kIndex on, whose type is kType.
template <int kWide, int kHalves, int kCount, int kIndex, int kType, int... kRest>
static __device__ __forceinline__ void
codes_find(const CodesArgs<kCount>& p, const int expert, char* __restrict__ shared, const int col0, const int line) {
  if constexpr (sizeof...(kRest) > 0) {
    if (expert >= p.lo[kIndex + 1]) {
      codes_find<kWide, kHalves, kCount, kIndex + 1, kRest...>(p, expert, shared, col0, line);
      return;
    }
  }
  if (expert < p.lo[kIndex] || expert >= p.end[kIndex]) {
    return;
  }
  const int mine = expert - p.lo[kIndex];
  if constexpr (is_code(kType)) {
    if (kHalves * line * kRowBlock < p.matrices * p.n) {
      code_mmq_block<kType, kWide, kHalves>(p, p.x[kIndex], mine, shared, col0, line);
    }
  } else {
    const gguf_mma::MmqStagedFusedTensors<1> one = {{p.x[kIndex]}, {0}, p.end[kIndex] - p.lo[kIndex]};
    gguf_mma::mmq_nt_staged_cta<bf16_t, kWide, false, 1, 0, kType>(
        one,
        mine,
        p.others,
        p.sorted_ids,
        p.sorted_rows,
        (bf16_t*)p.out,
        (int*)shared,
        p.k,
        p.matrices * p.n,
        p.tokens,
        p.top_k,
        p.numel,
        col0,
        line);
  }
}

// grid (lines, blocks of routes), block (32, 8 * kHalves): the used blocks of routes start before the
// empty ones, which are most of a prompt's alignment (its capacity is counted for the worst case).
// A line is 128 * kHalves rows of a code's expert and 128 of a ggml type's: beside those, half of a
// code's lines are empty.
template <int kWide, int kHalves, int... kTypes>
__global__ void __launch_bounds__(kHalves* kMmqThreads, 3 - kHalves)
    fitq_codes_mmq_kernel(const CodesArgs<sizeof...(kTypes)> p) {
  static_assert(
      (is_code(kTypes) && ...) || (kHalves == 2 && kWide >= 32), "the ggml types' blocks: 16 warps, 32 routes");
  extern __shared__ __align__(16) char shared[];
  const int col0 = blockIdx.y * kWide;
  if (col0 < p.num_post_padded[0]) {
    codes_find<kWide, kHalves, sizeof...(kTypes), 0, kTypes...>(p, p.expert_ids[blockIdx.y], shared, col0, blockIdx.x);
  }
}

}  // namespace fitq
}  // namespace sglang
