// SPDX-License-Identifier: Apache-2.0
//
// Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq), Apache-2.0 /
// CC-BY-4.0, Copyright 2026 Morrowmake: the 2-bit code (its windows, multipliers and centre), the
// two-sided Hadamard rotation of a matrix and the integer product rule. The kernels are SGLang's.
//
// A cold expert's matrix in FITQ's 2-bit code, as model_loader/fitq.py writes it. The stored matrix
// is the ROTATED one:
//   stored = Hout . diag(out signs) . W . diag(in signs) . Hin
// with orthonormal Hadamard blocks of 128 rows and of rot_in columns (the largest power of two that
// divides the columns). It is cut into tiles of 16 x 16 values, a tile is one circular stream of 16
// words, and a stored value is (q - 126.35546875) * unit * row scale, q in 0 .. 255. Row i of a tile
// needs the words i and i - 1 (modulo 16) only, and one word gives the four steps of its row, a step
// being four neighbouring columns.
//
// The bytes of a matrix of n rows and k columns (n a multiple of 128, k of 256), n * (k / 4 + 8):
//   n * k / 4   the words, in the order the kernels read them: tile row, 256 columns, 4 groups of 4
//               words, the 16 tiles of these columns, 4 words
//   2 n         the row scales, half floats
//   4 n         the sum of the values q of every stored row, int32
//   n / 8       the out signs, a bit a row (1: negative)
//   16          the header: magic, unit (float), rot_in | 128 << 16, zero
//   k / 8       the in signs, a bit a column
//   the rest    zero
//
// The product of a route: a = its activations times the in signs, rotated, in 8 bits with one scale a
// vector; acc = sum a q in int32 over the whole row; the row = (acc - centre * sum a) * scales, still
// rotated; then 128 rows at a time are rotated back and take the out signs. Every kernel runs the
// Hadamard stages in the ascending order of the index bits, so that a row's bits do not depend on the
// kernel that made it.
#pragma once

#include <sgl_kernel/utils.cuh>

#include <cstdint>

namespace sglang {
namespace fitq {

constexpr int kRowBlock = 128;  // the rows of an output rotation block
constexpr int kStep = 256;      // the columns of 16 tiles, what a half warp takes at once
constexpr int kStepVecs = 64;   // 16-byte vectors of the words of a tile row and a step
constexpr uint32_t kMagic = 0x32515446u;
constexpr float kOutNorm = 0.08838834764831845f;  // 1 / sqrt(128)

// Where the parts of a matrix of n rows and k columns start (bytes).
struct Layout {
  int64_t scales, sums, out_signs, header, in_signs, bytes;
  __host__ __device__ __forceinline__ Layout(const int n, const int k) {
    scales = (int64_t)n * (k / 4);
    sums = scales + 2 * (int64_t)n;
    out_signs = sums + 4 * (int64_t)n;
    header = out_signs + n / 8;
    in_signs = header + 16;
    bytes = (int64_t)n * (k / 4 + 8);
  }
};

__host__ __device__ __forceinline__ int input_block(const int k) {
  return k & -k;
}

// Whether packed experts start where the kernels' 16-byte loads need them to (an expert, a matrix and
// each part of one are whole vectors; the last dimension of the tensor, k / 4 + 8 bytes, is not).
inline bool aligned(const void* weight) {
  return reinterpret_cast<std::uintptr_t>(weight) % 16 == 0;
}

// The words of step kS of a tile's row: cur holds its four steps, prev is the word before.
template <int kS>
static __device__ __forceinline__ uint32_t values(const uint32_t cur, const uint32_t prev) {
  constexpr uint32_t kMul = kS == 0 ? 0x229C08B7u : kS == 1 ? 0x1721C301u : kS == 2 ? 0x1CBE79B1u : 0xEF93FDEDu;
  const uint32_t r = __funnelshift_r(cur, prev, 24 - 8 * kS) * kMul;
  return (r & 0x87878787u) * 0x11u + r;
}

// The same with a step the compiler does not know: mul and shift of step_code(step).
struct StepCode {
  uint32_t mul;
  int shift;
};
static __device__ __forceinline__ StepCode step_code(const int step) {
  return {step == 0 ? 0x229C08B7u : step == 1 ? 0x1721C301u : step == 2 ? 0x1CBE79B1u : 0xEF93FDEDu, 24 - 8 * step};
}
static __device__ __forceinline__ uint32_t values(const StepCode c, const uint32_t cur, const uint32_t prev) {
  const uint32_t r = __funnelshift_r(cur, prev, c.shift) * c.mul;
  return (r & 0x87878787u) * 0x11u + r;
}

static __device__ __forceinline__ float flip_sign(const float v, const uint32_t word, const int bit) {
  return __uint_as_float(__float_as_uint(v) ^ ((word << (31 - bit)) & 0x80000000u));
}

static __device__ __forceinline__ float bf16_value(const uint32_t bits) {
  return __uint_as_float(bits << 16);
}

// Rounded to nearest even, in the low half.
static __device__ __forceinline__ uint32_t bf16_bits(const float v) {
  const uint32_t b = __float_as_uint(v);
  return (b + 0x7fffu + ((b >> 16) & 1u)) >> 16;
}

// A rotated output value from its integer sum: acc = sum a q, sum_a = sum a, row_scale = the row's
// scale times the unit.
static __device__ __forceinline__ float
finish_sum(const int acc, const int sum_a, const float act_scale, const float row_scale) {
  // the centre is 126 + 91 / 256
  const float v = __fmaf_rn(-0.35546875f, (float)sum_a, (float)(acc - 126 * sum_a));
  return __fmul_rn(__fmul_rn(v, act_scale), row_scale);
}

// Hadamard stages over the bits of the thread's place in its warp, for kValues values a thread.
template <int kValues>
static __device__ __forceinline__ void rotate_lanes(float* v, const int lane) {
#pragma unroll
  for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
    for (int i = 0; i < kValues; ++i) {
      const float o = __shfl_xor_sync(0xffffffffu, v[i], h);
      v[i] = (lane & h) ? o - v[i] : v[i] + o;
    }
  }
}

// Hadamard stages over the bits of the index of the thread's own kValues values.
template <int kValues>
static __device__ __forceinline__ void rotate_own(float* v) {
#pragma unroll
  for (int h = 1; h < kValues; h <<= 1) {
#pragma unroll
    for (int i = 0; i < kValues; ++i) {
      if ((i & h) == 0) {
        const float a = v[i];
        const float b = v[i + h];
        v[i] = a + b;
        v[i + h] = a - b;
      }
    }
  }
}

// 128 rotated rows back in the matrix's basis, before the norm and the signs: v[i] is value
// 32 * i + lane of the block.
static __device__ __forceinline__ void rotate_block128(float* v, const int lane) {
  rotate_lanes<4>(v, lane);
  rotate_own<4>(v);
}

// Value i of the block at `rotated` (128 floats) in the matrix's basis, as bf16 rounds it:
// v[i] = value 32 * i + lane. signs: the block's 128 out signs.
static __device__ __forceinline__ void
unrotate_block128(float* v, const float* __restrict__ rotated, const uint4 signs, const int lane) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = rotated[32 * i + lane];
  }
  rotate_block128(v, lane);
  const uint32_t word[4] = {signs.x, signs.y, signs.z, signs.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = bf16_value(bf16_bits(flip_sign(__fmul_rn(v[i], kOutNorm), word[i], lane)));
  }
}

}  // namespace fitq
}  // namespace sglang
