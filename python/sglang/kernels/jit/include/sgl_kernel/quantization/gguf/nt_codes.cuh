// SPDX-License-Identifier: MIT
//
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// ik_llama.cpp's nibble trellis types IQ4_NT (171) and IQ3_NT (172) for the matmul kernels: the
// layout of a row and the decode of its code words into the int8 values of the weights, after
// ik_llama.cpp 789e8921 ggml/src/ggml-cuda/nt4-common.cuh and nt3-common.cuh (nt4_labels8,
// nt3_lab8, nt3_labels_w). The dequantise kernel has the same decode value by value
// (dequant/nt.cuh, which describes the format); here a 32-bit word of codes is decoded at once.
//
// A row of K values, as the GGUF loader serves it: float d, one scale byte a block of 128 values,
// the two bytes of the stream's start state and the padding to 4 bytes (header_bytes), the codes
// (kCodeBytes a block: 64 for IQ4_NT, 48 for IQ3_NT), then the 16 bytes of the row's exact
// columns (four uint16 columns, four bf16 values; zeros: none). So a row is not a header and
// whole blocks: the scale of block b is byte 4 + b of the row and its codes start at
// header_bytes(K) + b * kCodeBytes. Rows start on 4 bytes and are whole 4-byte words.
//
// A value of a block is its int8 value (a sum of four table entries, at most 124 in size) times
// the block scale d * q255[scale byte]. The int8 value of a symbol depends on the three (IQ4_NT)
// or four (IQ3_NT) symbols before it in the row's stream, so a code word is decoded with the word
// before it. The word before a row's first one is the last word of the header: its bytes are the
// stream's start state, zeros for a row that starts the stream. A piece of a row cut at a block
// border (a split along K) is a row again when its header ends with the symbols before the cut.
//
// IQ4_NT: a code word is 8 symbols of 4 bits, stream positions 8 w .. 8 w + 7 for word w of a
// block: the even positions are columns 4 w .. 4 w + 3 of the block, the odd ones the columns 64
// further. IQ3_NT: a word of the low plane holds the two low bits of 16 symbols (8 even and 8 odd
// positions, columns 8 w .. 8 w + 7 and 64 further), a byte of the high plane their third bit (16
// bytes a block: 8 for the even positions, 8 for the odd ones, after the low planes of all the
// row's blocks).
#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace sglang {
namespace gguf {
namespace nt {

inline constexpr int kBlock = 128;       // values a block
inline constexpr int kExactBytes = 16;   // the exact columns the loader appends to a row
inline constexpr int kExactColumns = 4;  // their number

// Bytes before a row's codes.
__host__ __device__ constexpr int64_t header_bytes(const int64_t k) {
  return (4 + k / kBlock + 2 + 3) / 4 * 4;
}

// Bytes of a served row of k values.
template <int kCodeBytes>
__host__ __device__ constexpr int64_t row_bytes(const int64_t k) {
  return header_bytes(k) + k / kBlock * kCodeBytes + kExactBytes;
}

// The blocks of a served row of `bytes` bytes: the header is the blocks plus 6 to 9 bytes, so the
// division leaves nothing of it.
template <int kCodeBytes>
__host__ __device__ constexpr int blocks_of_row_bytes(const int bytes) {
  return (bytes - kExactBytes - 6) / (kCodeBytes + 1);
}

template <int kCodeBytes>
constexpr bool blocks_of_row_bytes_holds() {
  for (int blocks = 1; blocks <= 4096; ++blocks) {
    if (blocks_of_row_bytes<kCodeBytes>(static_cast<int>(row_bytes<kCodeBytes>(int64_t{kBlock} * blocks))) != blocks) {
      return false;
    }
  }
  return true;
}
static_assert(blocks_of_row_bytes_holds<64>() && blocks_of_row_bytes_holds<48>());

// (float)(q / 255.0) for a scale byte q (ik_llama.cpp's nt4_q255).
alignas(16) static const __device__ float q255[256] = {
    0.000000000e+00f, 3.921568859e-03f, 7.843137719e-03f, 1.176470611e-02f, 1.568627544e-02f, 1.960784383e-02f,
    2.352941222e-02f, 2.745098062e-02f, 3.137255087e-02f, 3.529411927e-02f, 3.921568766e-02f, 4.313725606e-02f,
    4.705882445e-02f, 5.098039284e-02f, 5.490196124e-02f, 5.882352963e-02f, 6.274510175e-02f, 6.666667014e-02f,
    7.058823854e-02f, 7.450980693e-02f, 7.843137532e-02f, 8.235294372e-02f, 8.627451211e-02f, 9.019608051e-02f,
    9.411764890e-02f, 9.803921729e-02f, 1.019607857e-01f, 1.058823541e-01f, 1.098039225e-01f, 1.137254909e-01f,
    1.176470593e-01f, 1.215686277e-01f, 1.254902035e-01f, 1.294117719e-01f, 1.333333403e-01f, 1.372549087e-01f,
    1.411764771e-01f, 1.450980455e-01f, 1.490196139e-01f, 1.529411823e-01f, 1.568627506e-01f, 1.607843190e-01f,
    1.647058874e-01f, 1.686274558e-01f, 1.725490242e-01f, 1.764705926e-01f, 1.803921610e-01f, 1.843137294e-01f,
    1.882352978e-01f, 1.921568662e-01f, 1.960784346e-01f, 2.000000030e-01f, 2.039215714e-01f, 2.078431398e-01f,
    2.117647082e-01f, 2.156862766e-01f, 2.196078449e-01f, 2.235294133e-01f, 2.274509817e-01f, 2.313725501e-01f,
    2.352941185e-01f, 2.392156869e-01f, 2.431372553e-01f, 2.470588237e-01f, 2.509804070e-01f, 2.549019754e-01f,
    2.588235438e-01f, 2.627451122e-01f, 2.666666806e-01f, 2.705882490e-01f, 2.745098174e-01f, 2.784313858e-01f,
    2.823529541e-01f, 2.862745225e-01f, 2.901960909e-01f, 2.941176593e-01f, 2.980392277e-01f, 3.019607961e-01f,
    3.058823645e-01f, 3.098039329e-01f, 3.137255013e-01f, 3.176470697e-01f, 3.215686381e-01f, 3.254902065e-01f,
    3.294117749e-01f, 3.333333433e-01f, 3.372549117e-01f, 3.411764801e-01f, 3.450980484e-01f, 3.490196168e-01f,
    3.529411852e-01f, 3.568627536e-01f, 3.607843220e-01f, 3.647058904e-01f, 3.686274588e-01f, 3.725490272e-01f,
    3.764705956e-01f, 3.803921640e-01f, 3.843137324e-01f, 3.882353008e-01f, 3.921568692e-01f, 3.960784376e-01f,
    4.000000060e-01f, 4.039215744e-01f, 4.078431427e-01f, 4.117647111e-01f, 4.156862795e-01f, 4.196078479e-01f,
    4.235294163e-01f, 4.274509847e-01f, 4.313725531e-01f, 4.352941215e-01f, 4.392156899e-01f, 4.431372583e-01f,
    4.470588267e-01f, 4.509803951e-01f, 4.549019635e-01f, 4.588235319e-01f, 4.627451003e-01f, 4.666666687e-01f,
    4.705882370e-01f, 4.745098054e-01f, 4.784313738e-01f, 4.823529422e-01f, 4.862745106e-01f, 4.901960790e-01f,
    4.941176474e-01f, 4.980392158e-01f, 5.019608140e-01f, 5.058823824e-01f, 5.098039508e-01f, 5.137255192e-01f,
    5.176470876e-01f, 5.215686560e-01f, 5.254902244e-01f, 5.294117928e-01f, 5.333333611e-01f, 5.372549295e-01f,
    5.411764979e-01f, 5.450980663e-01f, 5.490196347e-01f, 5.529412031e-01f, 5.568627715e-01f, 5.607843399e-01f,
    5.647059083e-01f, 5.686274767e-01f, 5.725490451e-01f, 5.764706135e-01f, 5.803921819e-01f, 5.843137503e-01f,
    5.882353187e-01f, 5.921568871e-01f, 5.960784554e-01f, 6.000000238e-01f, 6.039215922e-01f, 6.078431606e-01f,
    6.117647290e-01f, 6.156862974e-01f, 6.196078658e-01f, 6.235294342e-01f, 6.274510026e-01f, 6.313725710e-01f,
    6.352941394e-01f, 6.392157078e-01f, 6.431372762e-01f, 6.470588446e-01f, 6.509804130e-01f, 6.549019814e-01f,
    6.588235497e-01f, 6.627451181e-01f, 6.666666865e-01f, 6.705882549e-01f, 6.745098233e-01f, 6.784313917e-01f,
    6.823529601e-01f, 6.862745285e-01f, 6.901960969e-01f, 6.941176653e-01f, 6.980392337e-01f, 7.019608021e-01f,
    7.058823705e-01f, 7.098039389e-01f, 7.137255073e-01f, 7.176470757e-01f, 7.215686440e-01f, 7.254902124e-01f,
    7.294117808e-01f, 7.333333492e-01f, 7.372549176e-01f, 7.411764860e-01f, 7.450980544e-01f, 7.490196228e-01f,
    7.529411912e-01f, 7.568627596e-01f, 7.607843280e-01f, 7.647058964e-01f, 7.686274648e-01f, 7.725490332e-01f,
    7.764706016e-01f, 7.803921700e-01f, 7.843137383e-01f, 7.882353067e-01f, 7.921568751e-01f, 7.960784435e-01f,
    8.000000119e-01f, 8.039215803e-01f, 8.078431487e-01f, 8.117647171e-01f, 8.156862855e-01f, 8.196078539e-01f,
    8.235294223e-01f, 8.274509907e-01f, 8.313725591e-01f, 8.352941275e-01f, 8.392156959e-01f, 8.431372643e-01f,
    8.470588326e-01f, 8.509804010e-01f, 8.549019694e-01f, 8.588235378e-01f, 8.627451062e-01f, 8.666666746e-01f,
    8.705882430e-01f, 8.745098114e-01f, 8.784313798e-01f, 8.823529482e-01f, 8.862745166e-01f, 8.901960850e-01f,
    8.941176534e-01f, 8.980392218e-01f, 9.019607902e-01f, 9.058823586e-01f, 9.098039269e-01f, 9.137254953e-01f,
    9.176470637e-01f, 9.215686321e-01f, 9.254902005e-01f, 9.294117689e-01f, 9.333333373e-01f, 9.372549057e-01f,
    9.411764741e-01f, 9.450980425e-01f, 9.490196109e-01f, 9.529411793e-01f, 9.568627477e-01f, 9.607843161e-01f,
    9.647058845e-01f, 9.686274529e-01f, 9.725490212e-01f, 9.764705896e-01f, 9.803921580e-01f, 9.843137264e-01f,
    9.882352948e-01f, 9.921568632e-01f, 9.960784316e-01f, 1.000000000e+00f,
};

// The scale of block `block` of the row at `row`: one fp32 multiply, as the dequantiser's.
static __device__ __forceinline__ float block_scale(const char* __restrict__ row, const int block) {
  return __fmul_rn(*(const float*)row, q255[((const uint8_t*)row)[4 + block]]);
}

// The tables of a type as ik_llama.cpp packs them: the 8 entries of a table plus 32 each, one a
// byte of two words, so the sum of four entries is a value plus 128 in one byte. Written inside
// the functions that read them: constants of the device code.
#define SGLANG_NT4_TABLES               \
  constexpr uint32_t kTables4[4][2] = { \
      {0x131e2722u, 0x2d3f0119u},       \
      {0x1322193fu, 0x2d011e27u},       \
      {0x01131922u, 0x2d271e3fu},       \
      {0x3f22272du, 0x0113191eu},       \
  }
#define SGLANG_NT3_TABLES               \
  constexpr uint32_t kTables3[4][2] = { \
      {0x192e2712u, 0x1e013f22u},       \
      {0x1e012719u, 0x3f2e1222u},       \
      {0x1e272e22u, 0x3f191201u},       \
      {0x3f2e271eu, 0x12192201u},       \
  }

// x + y in every nibble, without the carries between nibbles.
static __device__ __forceinline__ uint32_t nibble_add(const uint32_t x, const uint32_t y) {
  return ((x & 0x77777777u) + (y & 0x77777777u)) ^ ((x ^ y) & 0x88888888u);
}

// IQ4_NT: the int8 values of the 8 symbols of the code word `cur`; `prev` is the word before it
// in the stream. even: the four of the even stream positions, a byte each in their order; odd:
// the four of the odd positions (nt4_labels8).
static __device__ __forceinline__ void labels4(const uint32_t prev, const uint32_t cur, uint32_t& even, uint32_t& odd) {
  SGLANG_NT4_TABLES;
  // nibble n of z1, z2, z3: the symbol 1, 2, 3 before symbol n
  const uint32_t z1 = __funnelshift_r(prev, cur, 28);
  const uint32_t z2 = __funnelshift_r(prev, cur, 24);
  const uint32_t z3 = __funnelshift_r(prev, cur, 20);
  const uint32_t s03 = nibble_add(cur, z3);
  // a table index is the low 3 bits of its nibble (__byte_perm reads no more)
  const uint32_t i0 = (cur & 0x77777777u) + (z2 & 0x77777777u);
  const uint32_t i1 = s03;
  const uint32_t i2 = nibble_add(s03, z1) >> 1;
  const uint32_t i3 = nibble_add(s03, z2) >> 1;
  const uint32_t lo = __byte_perm(kTables4[0][0], kTables4[0][1], i0) +
                      __byte_perm(kTables4[1][0], kTables4[1][1], i1) +
                      __byte_perm(kTables4[2][0], kTables4[2][1], i2) + __byte_perm(kTables4[3][0], kTables4[3][1], i3);
  const uint32_t hi =
      __byte_perm(kTables4[0][0], kTables4[0][1], i0 >> 16) + __byte_perm(kTables4[1][0], kTables4[1][1], i1 >> 16) +
      __byte_perm(kTables4[2][0], kTables4[2][1], i2 >> 16) + __byte_perm(kTables4[3][0], kTables4[3][1], i3 >> 16);
  even = __byte_perm(lo, hi, 0x6420) ^ 0x80808080u;
  odd = __byte_perm(lo, hi, 0x7531) ^ 0x80808080u;
}

// IQ4_NT: the 32 values a thread takes of block `block` of a row: its code words 4 * quarter ..
// 4 * quarter + 3. even[m]: columns 16 * quarter + 4 * m .. + 3 of the block, odd[m]: the
// columns 64 further. codes: the row's first code word.
static __device__ __forceinline__ void
labels4_quarter(const uint32_t* __restrict__ codes, const int block, const int quarter, uint32_t* even, uint32_t* odd) {
  const uint32_t* q32 = codes + 16 * block + 4 * quarter;
  uint32_t prev = q32[-1];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const uint32_t cur = q32[m];
    labels4(prev, cur, even[m], odd[m]);
    prev = cur;
  }
}

// IQ3_NT: bit p of a high-plane byte to bit 0 of nibble p.
static __device__ __forceinline__ uint32_t spread3(uint32_t h) {
  h = (h | (h << 12)) & 0x000F000Fu;
  h = (h | (h << 6)) & 0x03030303u;
  h = (h | (h << 3)) & 0x11111111u;
  return h;
}

// IQ3_NT: the 8 symbols of the even (symbols3_even) and of the odd stream positions of a word w
// of the low plane, a nibble each; h: their byte of the high plane.
static __device__ __forceinline__ uint32_t symbols3_even(const uint32_t w, const uint32_t h) {
  return (w & 0x33333333u) | (spread3(h & 0xffu) << 2);
}
static __device__ __forceinline__ uint32_t symbols3_odd(const uint32_t w, const uint32_t h) {
  return ((w >> 2) & 0x33333333u) | (spread3(h & 0xffu) << 2);
}

// IQ3_NT: x + y modulo 8 in every nibble.
static __device__ __forceinline__ uint32_t add3(const uint32_t x, const uint32_t y) {
  return (x + y) & 0x77777777u;
}

// IQ3_NT: the int8 values of 8 symbols s0 (a nibble each) whose four symbols before are the
// nibbles of s1 (the nearest) .. s4; lo: the first four, hi: the others (nt3_lab8).
static __device__ __forceinline__ void labels3(
    const uint32_t s0,
    const uint32_t s1,
    const uint32_t s2,
    const uint32_t s3,
    const uint32_t s4,
    uint32_t& lo,
    uint32_t& hi) {
  SGLANG_NT3_TABLES;
  const uint32_t a = add3(s0, s4);
  const uint32_t i1 = add3(a, s3);
  const uint32_t i2 = add3(i1, s1);
  const uint32_t i3 = add3(i2, s2);
  const uint32_t i0 = add3(add3(a, s1), s2);
  lo = (__byte_perm(kTables3[0][0], kTables3[0][1], i0) + __byte_perm(kTables3[1][0], kTables3[1][1], i1) +
        __byte_perm(kTables3[2][0], kTables3[2][1], i2) + __byte_perm(kTables3[3][0], kTables3[3][1], i3)) ^
       0x80808080u;
  hi = (__byte_perm(kTables3[0][0], kTables3[0][1], i0 >> 16) + __byte_perm(kTables3[1][0], kTables3[1][1], i1 >> 16) +
        __byte_perm(kTables3[2][0], kTables3[2][1], i2 >> 16) + __byte_perm(kTables3[3][0], kTables3[3][1], i3 >> 16)) ^
       0x80808080u;
}

// IQ3_NT: the 32 values a thread takes of block `block` of a row: the words 2 * quarter and
// 2 * quarter + 1 of its low plane. even[m]: columns 16 * quarter + 4 * m .. + 3 of the block,
// odd[m]: the columns 64 further. codes: the row's first code word; low_bytes: the bytes of the
// low planes of the row's blocks (32 a block), after which the high planes start
// (nt3_labels_w<2>).
static __device__ __forceinline__ void labels3_quarter(
    const uint32_t* __restrict__ codes,
    const int low_bytes,
    const int block,
    const int quarter,
    uint32_t* even,
    uint32_t* odd) {
  const int w0 = 2 * quarter;
  const uint32_t* lo32 = codes + 8 * block + w0;
  // the block's high plane: 8 bytes of the even positions, then 8 of the odd ones
  const uint8_t* m0 = (const uint8_t*)codes + low_bytes + 16 * block;
  // The bytes with the high bits of the 8 symbols before the thread's first ones, even and odd
  // positions: of the block's own high plane, of the block before, or for the row's first word
  // the stream's start state (the low nibble of the byte two before the codes). Chosen without a
  // branch: a kernel that takes several rows of activations a row of weights decodes once.
  const bool start = w0 == 0 && block == 0;
  const uint8_t* state = (const uint8_t*)codes - 2;
  const uint32_t b0 = *(start ? state : m0 + (w0 ? w0 - 1 : -9));
  const uint32_t b1 = *(start ? state : m0 + (w0 ? 8 + w0 - 1 : -1));
  const uint32_t hp0 = start ? (b0 & 3u) << 6 : b0;
  const uint32_t hp1 = start ? (b1 & 0xcu) << 4 : b1;
  const uint32_t wp = lo32[-1];
  uint32_t p0 = symbols3_even(wp, hp0);
  uint32_t p1 = symbols3_odd(wp, hp1);
  // the thread's two bytes of each half of the high plane (w0 is even: a 16-bit address)
  const uint32_t h0 = *(const uint16_t*)(m0 + w0);
  const uint32_t h1 = *(const uint16_t*)(m0 + 8 + w0);
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    const uint32_t w = lo32[m];
    const uint32_t s0 = symbols3_even(w, h0 >> (8 * m));
    const uint32_t s1 = symbols3_odd(w, h1 >> (8 * m));
    // nibble n of q, r: the symbol of the same parity 1, 2 pairs before symbol n
    const uint32_t q0 = __funnelshift_r(p0, s0, 28), r0 = __funnelshift_r(p0, s0, 24);
    const uint32_t q1 = __funnelshift_r(p1, s1, 28), r1 = __funnelshift_r(p1, s1, 24);
    labels3(s0, q1, q0, r1, r0, even[2 * m], even[2 * m + 1]);
    labels3(s1, s0, q1, q0, r1, odd[2 * m], odd[2 * m + 1]);
    p0 = s0;
    p1 = s1;
  }
}

// The 32 values of quarter `quarter` of block `block` for the type of kCodeBytes code bytes a
// block; blocks: the blocks of the row.
template <int kCodeBytes>
static __device__ __forceinline__ void labels_quarter(
    const uint32_t* __restrict__ codes,
    const int blocks,
    const int block,
    const int quarter,
    uint32_t* even,
    uint32_t* odd) {
  if constexpr (kCodeBytes == 64) {
    labels4_quarter(codes, block, quarter, even, odd);
  } else {
    static_assert(kCodeBytes == 48, "IQ4_NT has 64 code bytes a block, IQ3_NT 48");
    labels3_quarter(codes, 32 * blocks, block, quarter, even, odd);
  }
}

// The exact columns of a row: the 16 bytes after its codes as four words, the columns in the
// first two (16 bits each), their bf16 values in the others.
struct Exact {
  uint32_t w[4];

  __device__ __forceinline__ uint32_t column(const int j) const {
    return (w[j >> 1] >> (16 * (j & 1))) & 0xffffu;
  }
  // the value's bits; no exact column where they are zero but for the sign
  __device__ __forceinline__ uint32_t bits(const int j) const {
    return (w[2 + (j >> 1)] >> (16 * (j & 1))) & 0xffffu;
  }
  __device__ __forceinline__ bool has(const int j) const {
    return (bits(j) & 0x7fffu) != 0;
  }
  __device__ __forceinline__ float value(const int j) const {
    return __uint_as_float(bits(j) << 16);
  }
};

// The exact columns of the row of `bytes` bytes at `row`.
static __device__ __forceinline__ Exact load_exact(const char* __restrict__ row, const int64_t bytes) {
  const uint32_t* t = (const uint32_t*)(row + bytes - kExactBytes);
  Exact e;
  e.w[0] = t[0];
  e.w[1] = t[1];
  e.w[2] = t[2];
  e.w[3] = t[3];
  return e;
}

#undef SGLANG_NT4_TABLES
#undef SGLANG_NT3_TABLES

}  // namespace nt
}  // namespace gguf
}  // namespace sglang
