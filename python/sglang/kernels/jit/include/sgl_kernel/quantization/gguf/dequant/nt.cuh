// SPDX-License-Identifier: MIT
//
// Copyright (C) 2024-2025 Iwan Kawrakow (ikawrakow) and the ik_llama.cpp authors
//
// ik_llama.cpp's nibble trellis types, after dequantize_row_iq4_nt / dequantize_row_iq3_nt
// (iqk/iqk_nt4_codec.h and iqk/iqk_nt3_codec.h decode_row, ik_llama.cpp 789e8921):
//   IQ4_NT  171  a 4-bit symbol a value
//   IQ3_NT  172  a 3-bit symbol a value: a plane of 2-bit fields, then a plane of high bits
// A row of K values: float d, one scale byte q a block of 128 values, two bytes and the padding
// to 4 bytes (header_size = pad4(4 + K / 128 + 2)), then the symbols of the row as one stream.
// A value is the sum of four table entries indexed by its own symbol and the three (IQ4_NT) or
// four (IQ3_NT) symbols before it in the stream, the stream starting from zeros at the row's
// start and running on across blocks, times the block scale d * (float)(q / 255.0). Stream
// position t of block c is column 128 c + (t odd ? 64 : 0) + (t % 128) / 2.
//
// The GGUF loader appends 16 bytes to every row (gguf_ik/nt.py): four uint16 columns, then the
// four bf16 values llama-quantize keeps for them (the source weight minus the decoded one,
// ``.nt_cols`` / ``.nt_vals``). Each nonzero value is added to its column after the decode, as
// ik_llama.cpp adds it to the product (GGML_OP_ADD_EXACT_COLS): a weight of such a column is
// the fp32 sum of the two, every other weight is bit-identical to ik's CPU dequantiser. The loader
// also zeroes the header bytes between the block scales and the codes (ik's quantiser writes them
// as zeros); this decoder does not read them.
//
// These formats address a whole row (row_unit, row_bytes): a block's scale byte is in the header.
#pragma once

#include "common.cuh"

namespace sglang {
namespace gguf {
namespace dequant {

inline constexpr int kNtBlock = 128;
inline constexpr int kNtExactBytes = 16;
inline constexpr int kNtExactColumns = 4;

// The four tables of each type (iqk_nt4::kTables, iqk_nt3::kTables).
alignas(16) static const __device__ int8_t nt4_tables[4][8] = {
    {2, 7, -2, -13, -7, -31, 31, 13},
    {31, -7, 2, -13, 7, -2, -31, 13},
    {2, -7, -13, -31, 31, -2, 7, 13},
    {13, 7, 2, 31, -2, -7, -13, -31},
};
alignas(16) static const __device__ int8_t nt3_tables[4][8] = {
    {-14, 7, 14, -7, 2, 31, -31, -2},
    {-7, 7, -31, -2, 2, -14, 14, 31},
    {2, 14, 7, -2, -31, -14, -7, 31},
    {-2, 7, 14, 31, -31, 2, -7, -14},
};

__host__ __device__ __forceinline__ constexpr int64_t nt_header_bytes(int64_t k) {
  return (4 + k / kNtBlock + 2 + 3) / 4 * 4;
}

// The block scale of byte q: d * (float)((double)q / 255), the CPU's block_scale.
__device__ __forceinline__ float nt_block_scale(float d, uint32_t q) {
  return d * __double2float_rn(static_cast<double>(q) / 255.0);
}

// Adds the row's exact-column values to the unit of kUnit columns that starts at column c0.
__device__ __forceinline__ void nt_exact_columns(const uint8_t* trailer, int64_t c0, float* v) {
#pragma unroll
  for (int j = 0; j < kNtExactColumns; ++j) {
    const uint32_t bits = load_u16(trailer + 2 * kNtExactColumns + 2 * j);
    const int64_t c = static_cast<int64_t>(load_u16(trailer + 2 * j)) - c0;
    if ((bits & 0x7FFFu) != 0) {
#pragma unroll
      for (int i = 0; i < kUnit; ++i) {
        if (c == i) v[i] += __uint_as_float(bits << 16);
      }
    }
  }
}

template <>
struct Format<171> {
  static constexpr int kBlock = kNtBlock;
  static constexpr int kBlockBytes = 65;
  static constexpr int kRowMeta = 4;

  __host__ __device__ static constexpr int64_t row_bytes(int64_t k) {
    return nt_header_bytes(k) + k / 2 + kNtExactBytes;
  }

  __device__ static __forceinline__ int label(int n0, int n1, int n2, int n3) {
    return nt4_tables[0][(n0 + n2) & 7] + nt4_tables[1][(n0 + n3) & 7] + nt4_tables[2][((n0 + n1 + n3) & 15) >> 1] +
           nt4_tables[3][((n0 + n2 + n3) & 15) >> 1];
  }

  // The unit's values from the symbols n of stream positions 2 b - 4 .. 2 b + 15 (F: odd positions).
  template <int F>
  __device__ static __forceinline__ void decode(const int* n, float s, float* v) {
#pragma unroll
    for (int i = 0; i < kUnit; ++i) {
      const int m = 4 + 2 * i + F;
      v[i] = s * static_cast<float>(label(n[m], n[m - 1], n[m - 2], n[m - 3]));
    }
  }

  // Values [kUnit * u, kUnit * (u + 1)) of the row of k values at `row`.
  __device__ static __forceinline__ void row_unit(const uint8_t* row, int64_t k, int64_t u, float* v) {
    const int64_t c = u >> 4;  // block
    const int w = static_cast<int>(u & 15);
    const int f = w >> 3;                    // 0: the block's even stream positions (columns 0..63), 1: the odd ones
    const int64_t b = 64 * c + 8 * (w & 7);  // stream byte of the unit's first value (2 symbols a byte)
    const uint8_t* qs = row + nt_header_bytes(k);
    const float s = nt_block_scale(load_f32(row), row[4 + c]);
    // the 20 symbols of stream positions 2 b - 4 .. 2 b + 15 (zeros before the row's start)
    int n[20];
#pragma unroll
    for (int j = 0; j < 10; ++j) {
      const int64_t i = b - 2 + j;
      const int x = i >= 0 ? qs[i] : 0;
      n[2 * j] = x & 15;
      n[2 * j + 1] = x >> 4;
    }
    if (f) {
      decode<1>(n, s, v);
    } else {
      decode<0>(n, s, v);
    }
    nt_exact_columns(qs + k / 2, kUnit * u, v);
  }
};

template <>
struct Format<172> {
  static constexpr int kBlock = kNtBlock;
  static constexpr int kBlockBytes = 49;
  static constexpr int kRowMeta = 4;

  __host__ __device__ static constexpr int64_t row_bytes(int64_t k) {
    return nt_header_bytes(k) + 3 * k / 8 + kNtExactBytes;
  }

  __device__ static __forceinline__ int label(int s0, int s1, int s2, int s3, int s4) {
    return nt3_tables[0][(s0 + s1 + s2 + s4) & 7] + nt3_tables[1][(s0 + s3 + s4) & 7] +
           nt3_tables[2][(s0 + s1 + s3 + s4) & 7] + nt3_tables[3][(s0 + s1 + s2 + s3 + s4) & 7];
  }

  // The symbol at stream position t >= 0 (iqk_nt3::symbol): 2 bits from the low plane, 1 from the high.
  __device__ static __forceinline__ int symbol(const uint8_t* lo, const uint8_t* hi, int64_t t) {
    const int64_t c = t / kNtBlock;
    const int p = static_cast<int>(t % kNtBlock) / 2;
    const int f = static_cast<int>(t & 1);
    const int l = ((lo[32 * c + p / 2] >> (4 * (p & 1))) >> (2 * f)) & 3;
    const int h = (hi[16 * c + 8 * f + p / 8] >> (p % 8)) & 1;
    return l | (h << 2);
  }

  template <int F>
  __device__ static __forceinline__ void decode(const int* n, float s, float* v) {
#pragma unroll
    for (int i = 0; i < kUnit; ++i) {
      const int m = 4 + 2 * i + F;
      v[i] = s * static_cast<float>(label(n[m], n[m - 1], n[m - 2], n[m - 3], n[m - 4]));
    }
  }

  __device__ static __forceinline__ void row_unit(const uint8_t* row, int64_t k, int64_t u, float* v) {
    const int64_t c = u >> 4;
    const int w = static_cast<int>(u & 15);
    const int f = w >> 3;
    const int64_t t0 = kNtBlock * c + 16 * (w & 7);  // stream position of the unit's first even symbol
    const uint8_t* lo = row + nt_header_bytes(k);
    const uint8_t* hi = lo + k / 4;
    const float s = nt_block_scale(load_f32(row), row[4 + c]);
    // the 20 symbols of stream positions t0 - 4 .. t0 + 15 (zeros before the row's start)
    int n[20];
#pragma unroll
    for (int j = 0; j < 20; ++j) {
      const int64_t t = t0 - 4 + j;
      n[j] = t >= 0 ? symbol(lo, hi, t) : 0;
    }
    if (f) {
      decode<1>(n, s, v);
    } else {
      decode<0>(n, s, v);
    }
    nt_exact_columns(hi + k / 8, kUnit * u, v);
  }
};

}  // namespace dequant
}  // namespace gguf
}  // namespace sglang
