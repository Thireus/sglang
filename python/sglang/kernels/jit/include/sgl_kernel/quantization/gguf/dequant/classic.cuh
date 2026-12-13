// SPDX-License-Identifier: MIT
//
// Copyright (C) 2023-2024 The ggml authors
//
// ggml's classic types (Q4_0 to Q8_0, Q2_K to Q6_K and the i-quants) as formats of the
// dequantise kernel, so that a dense layer of such a type can dequantise its matrix into a
// buffer it already holds (the shared scratch of kernels/ops/quantization/gguf_dequantize.py).
//
// Each unit() is the arithmetic of the prebuilt dequantiser (sgl-kernel's
// csrc/quantization/gguf/dequantize.cuh, ggml_dequantize) for the same value, operation for
// operation: the standard and K types in half precision (__int2half_rn, __hmul, __hsub, __hadd
// and their half2 forms), the i-quants in fp32. The value is handed over as the fp32 of that half
// or that float, and the kernel rounds it to the output dtype once, as the prebuilt kernel's
// conversion does, so both give the same bits in fp32, fp16 and bf16.
#pragma once

#include "../iqk_types.cuh"
#include "common.cuh"

namespace sglang {
namespace gguf {
namespace dequant {

namespace classic {

// The prebuilt kernel's pair of values of a 32-value block: x = d * (q_x - offset), as half2.
__device__ __forceinline__ void sub_mul(half2& v, const half offset, const half d) {
  v = __hsub2(v, __halves2half2(offset, offset));
  v = __hmul2(v, {d, d});
}

// x = q_x * d + m, as half2.
__device__ __forceinline__ void mul_add(half2& v, const half d, const half m) {
  v = __hmul2(v, {d, d});
  v = __hadd2(v, {m, m});
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
  }
}

}  // namespace classic

// ------------------------------------------------------------------ blocks of 32 values
// Value p of a block: the low nibble of qs[p] for p < 16, the high nibble of qs[p - 16] above
// (Q8_0: qs[p]).

template <>
struct Format<2> {  // Q4_0
  static constexpr int kBlock = 32;
  static constexpr int kBlockBytes = sizeof(block_q4_0);
  static constexpr int kRowMeta = 0;

  __device__ static __forceinline__ void unit(const uint8_t*, const uint8_t* blk, int u, float* v) {
    const block_q4_0* x = reinterpret_cast<const block_q4_0*>(blk);
    const half d = x->d;
    const half eight = __float2half_rn(8.0f);
#pragma unroll
    for (int i = 0; i < kUnit; i += 2) {
      const int p = kUnit * u + i;
      const int j = p & 15;
      const int s = p < 16 ? 0 : 4;
      half2 h;
      h.x = __int2half_rn((x->qs[j] >> s) & 0xF);
      h.y = __int2half_rn((x->qs[j + 1] >> s) & 0xF);
      classic::sub_mul(h, eight, d);
      v[i] = __half2float(h.x);
      v[i + 1] = __half2float(h.y);
    }
  }
};

template <>
struct Format<3> {  // Q4_1
  static constexpr int kBlock = 32;
  static constexpr int kBlockBytes = sizeof(block_q4_1);
  static constexpr int kRowMeta = 0;

  __device__ static __forceinline__ void unit(const uint8_t*, const uint8_t* blk, int u, float* v) {
    const block_q4_1* x = reinterpret_cast<const block_q4_1*>(blk);
    const half d = __low2half(x->dm);
    const half m = __high2half(x->dm);
#pragma unroll
    for (int i = 0; i < kUnit; i += 2) {
      const int p = kUnit * u + i;
      const int j = p & 15;
      const int s = p < 16 ? 0 : 4;
      half2 h;
      h.x = __int2half_rn((x->qs[j] >> s) & 0xF);
      h.y = __int2half_rn((x->qs[j + 1] >> s) & 0xF);
      classic::mul_add(h, d, m);
      v[i] = __half2float(h.x);
      v[i + 1] = __half2float(h.y);
    }
  }
};

template <>
struct Format<6> {  // Q5_0
  static constexpr int kBlock = 32;
  static constexpr int kBlockBytes = sizeof(block_q5_0);
  static constexpr int kRowMeta = 0;

  __device__ static __forceinline__ void unit(const uint8_t*, const uint8_t* blk, int u, float* v) {
    const block_q5_0* x = reinterpret_cast<const block_q5_0*>(blk);
    const half d = x->d;
    const half sixteen = __float2half_rn(16.0f);
    uint32_t qh;
    memcpy(&qh, x->qh, sizeof(qh));
#pragma unroll
    for (int i = 0; i < kUnit; i += 2) {
      const int p = kUnit * u + i;
      half2 h;
      if (p < 16) {
        h.x = __int2half_rn((x->qs[p] & 0xf) | (((qh >> p) << 4) & 0x10));
        h.y = __int2half_rn((x->qs[p + 1] & 0xf) | (((qh >> (p + 1)) << 4) & 0x10));
      } else {
        const int j = p - 16;
        h.x = __int2half_rn((x->qs[j] >> 4) | ((qh >> (j + 12)) & 0x10));
        h.y = __int2half_rn((x->qs[j + 1] >> 4) | ((qh >> (j + 13)) & 0x10));
      }
      classic::sub_mul(h, sixteen, d);
      v[i] = __half2float(h.x);
      v[i + 1] = __half2float(h.y);
    }
  }
};

template <>
struct Format<7> {  // Q5_1
  static constexpr int kBlock = 32;
  static constexpr int kBlockBytes = sizeof(block_q5_1);
  static constexpr int kRowMeta = 0;

  __device__ static __forceinline__ void unit(const uint8_t*, const uint8_t* blk, int u, float* v) {
    const block_q5_1* x = reinterpret_cast<const block_q5_1*>(blk);
    const half d = __low2half(x->dm);
    const half m = __high2half(x->dm);
    uint32_t qh;
    memcpy(&qh, x->qh, sizeof(qh));
#pragma unroll
    for (int i = 0; i < kUnit; i += 2) {
      const int p = kUnit * u + i;
      half2 h;
      if (p < 16) {
        h.x = __int2half_rn((x->qs[p] & 0xf) | (((qh >> p) << 4) & 0x10));
        h.y = __int2half_rn((x->qs[p + 1] & 0xf) | (((qh >> (p + 1)) << 4) & 0x10));
      } else {
        const int j = p - 16;
        h.x = __int2half_rn((x->qs[j] >> 4) | ((qh >> (j + 12)) & 0x10));
        h.y = __int2half_rn((x->qs[j + 1] >> 4) | ((qh >> (j + 13)) & 0x10));
      }
      classic::mul_add(h, d, m);
      v[i] = __half2float(h.x);
      v[i + 1] = __half2float(h.y);
    }
  }
};

template <>
struct Format<8> {  // Q8_0
  static constexpr int kBlock = 32;
  static constexpr int kBlockBytes = sizeof(block_q8_0);
  static constexpr int kRowMeta = 0;

  __device__ static __forceinline__ void unit(const uint8_t*, const uint8_t* blk, int u, float* v) {
    const block_q8_0* x = reinterpret_cast<const block_q8_0*>(blk);
    const half d = x->d;
#pragma unroll
    for (int i = 0; i < kUnit; i += 2) {
      const int p = kUnit * u + i;
      half2 h;
      h.x = __int2half_rn(x->qs[p]);
      h.y = __int2half_rn(x->qs[p + 1]);
      h = __hmul2(h, {d, d});
      v[i] = __half2float(h.x);
      v[i + 1] = __half2float(h.y);
    }
  }
};

// ------------------------------------------------------------------ K types (256 values)

template <>
struct Format<10> {  // Q2_K: value p = 128 n + 32 k + l, its two bits at 2 k of qs[32 n + l]
  static constexpr int kBlock = 256;
  static constexpr int kBlockBytes = sizeof(block_q2_K);
  static constexpr int kRowMeta = 0;

  __device__ static __forceinline__ void unit(const uint8_t*, const uint8_t* blk, int u, float* v) {
    const block_q2_K* x = reinterpret_cast<const block_q2_K*>(blk);
    const int p0 = kUnit * u;
    const int n = p0 / 128;
    const int k = (p0 % 128) / 32;
    const int l0 = p0 % 32;
    const int is = 8 * n + l0 / 16 + 2 * k;
    const half dall = __low2half(x->dm);
    const half dmin = __high2half(x->dm);
#pragma unroll
    for (int i = 0; i < kUnit; ++i) {
      const uint8_t q = x->qs[32 * n + l0 + i];
      v[i] = __half2float(__hsub(
          __hmul(dall, __int2half_rn((x->scales[is] & 0xF) * ((q >> (2 * k)) & 3))),
          __hmul(dmin, __int2half_rn(x->scales[is] >> 4))));
    }
  }
};

template <>
struct Format<11> {  // Q3_K: value p = 128 n + 32 j + l
  static constexpr int kBlock = 256;
  static constexpr int kBlockBytes = sizeof(block_q3_K);
  static constexpr int kRowMeta = 0;

  __device__ static __forceinline__ void unit(const uint8_t*, const uint8_t* blk, int u, float* v) {
    const block_q3_K* x = reinterpret_cast<const block_q3_K*>(blk);
    const int p0 = kUnit * u;
    const int n = p0 / 128;
    const int j = (p0 % 128) / 32;
    const int l0 = p0 % 32;
    const uint8_t m = 1 << (4 * n + j);
    const int is = 8 * n + 2 * j + l0 / 16;
    const int shift = 2 * j;
    const int8_t us = is < 4    ? (x->scales[is - 0] & 0xF) | (((x->scales[is + 8] >> 0) & 3) << 4)
                      : is < 8  ? (x->scales[is - 0] & 0xF) | (((x->scales[is + 4] >> 2) & 3) << 4)
                      : is < 12 ? (x->scales[is - 8] >> 4) | (((x->scales[is + 0] >> 4) & 3) << 4)
                                : (x->scales[is - 8] >> 4) | (((x->scales[is - 4] >> 6) & 3) << 4);
    const half d_all = x->d;
    const half dl = __hmul(d_all, __int2half_rn(us - 32));
    const uint8_t* q = x->qs + 32 * n;
#pragma unroll
    for (int i = 0; i < kUnit; ++i) {
      const int l = l0 + i;
      v[i] = __half2float(__hmul(dl, __int2half_rn((int8_t)((q[l] >> shift) & 3) - ((x->hmask[l] & m) ? 0 : 4))));
    }
  }
};

template <>
struct Format<12> {  // Q4_K: value p = 64 il + 32 hi + l, a nibble of qs[32 il + l]
  static constexpr int kBlock = 256;
  static constexpr int kBlockBytes = sizeof(block_q4_K);
  static constexpr int kRowMeta = 0;

  __device__ static __forceinline__ void unit(const uint8_t*, const uint8_t* blk, int u, float* v) {
    const block_q4_K* x = reinterpret_cast<const block_q4_K*>(blk);
    const int p0 = kUnit * u;
    const int il = p0 / 64;
    const int hi = (p0 % 64) / 32;
    const int l0 = p0 % 32;
    const half dall = __low2half(x->dm);
    const half dmin = __high2half(x->dm);
    uint8_t sc, mn;
    classic::get_scale_min_k4(2 * il + hi, x->scales, sc, mn);
    const half d1 = __hmul(dall, __int2half_rn(sc));
    const half m1 = __hmul(dmin, __int2half_rn(mn));
    const uint8_t* q = x->qs + 32 * il + l0;
#pragma unroll
    for (int i = 0; i < kUnit; ++i) {
      v[i] = __half2float(__hsub(__hmul(d1, __int2half_rn(hi ? q[i] >> 4 : q[i] & 0xF)), m1));
    }
  }
};

template <>
struct Format<13> {  // Q5_K: Q4_K's layout and a fifth bit at 2 il + hi of qh[l]
  static constexpr int kBlock = 256;
  static constexpr int kBlockBytes = sizeof(block_q5_K);
  static constexpr int kRowMeta = 0;

  __device__ static __forceinline__ void unit(const uint8_t*, const uint8_t* blk, int u, float* v) {
    const block_q5_K* x = reinterpret_cast<const block_q5_K*>(blk);
    const int p0 = kUnit * u;
    const int il = p0 / 64;
    const int hi = (p0 % 64) / 32;
    const int l0 = p0 % 32;
    const half dall = __low2half(x->dm);
    const half dmin = __high2half(x->dm);
    uint8_t sc, mn;
    classic::get_scale_min_k4(2 * il + hi, x->scales, sc, mn);
    const half d1 = __hmul(dall, __int2half_rn(sc));
    const half m1 = __hmul(dmin, __int2half_rn(mn));
    const uint8_t hm = 1 << (2 * il + hi);
    const uint8_t* ql = x->qs + 32 * il + l0;
    const uint8_t* qh = x->qh + l0;
#pragma unroll
    for (int i = 0; i < kUnit; ++i) {
      const int nib = hi ? ql[i] >> 4 : ql[i] & 0xF;
      v[i] = __half2float(__hsub(__hmul(d1, __int2half_rn(nib + (qh[i] & hm ? 16 : 0))), m1));
    }
  }
};

template <>
struct Format<14> {  // Q6_K: value p = 128 ip + 32 k + l
  static constexpr int kBlock = 256;
  static constexpr int kBlockBytes = sizeof(block_q6_K);
  static constexpr int kRowMeta = 0;

  __device__ static __forceinline__ void unit(const uint8_t*, const uint8_t* blk, int u, float* v) {
    const block_q6_K* x = reinterpret_cast<const block_q6_K*>(blk);
    const int p0 = kUnit * u;
    const int ip = p0 / 128;
    const int k = (p0 % 128) / 32;
    const int l0 = p0 % 32;
    const int is = 8 * ip + l0 / 16 + 2 * k;
    const half d = x->d;
    const uint8_t* ql = x->ql + 64 * ip + 32 * (k & 1) + l0;
    const uint8_t* qh = x->qh + 32 * ip + l0;
    const int8_t sc = x->scales[is];
#pragma unroll
    for (int i = 0; i < kUnit; ++i) {
      const int nib = k < 2 ? ql[i] & 0xF : ql[i] >> 4;
      v[i] = __half2float(__hmul(d, __int2half_rn(sc * ((int8_t)(nib | (((qh[i] >> (2 * k)) & 3) << 4)) - 32))));
    }
  }
};

// ------------------------------------------------------------------ i-quants (fp32)
// Values 8 u to 8 u + 7 of a 256-value block are the run il = u % 4 of its 32-value group
// ib = u / 4 (IQ4_NL: a format of 32 values).

template <>
struct Format<16> {  // IQ2_XXS
  static constexpr int kBlock = 256;
  static constexpr int kBlockBytes = sizeof(block_iq2_xxs);
  static constexpr int kRowMeta = 0;

  __device__ static __forceinline__ void unit(const uint8_t*, const uint8_t* blk, int u, float* v) {
    const block_iq2_xxs* x = reinterpret_cast<const block_iq2_xxs*>(blk);
    const int ib = u / 4;
    const int il = u % 4;
    const uint16_t* q2 = x->qs + 4 * ib;
    const uint8_t* aux8 = (const uint8_t*)q2;
    const uint8_t* grid = (const uint8_t*)(iq2xxs_grid + aux8[il]);
    const uint32_t aux32 = q2[2] | (q2[3] << 16);
    const float d = __half2float(x->d) * (0.5f + (aux32 >> 28)) * 0.25f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
#pragma unroll
    for (int j = 0; j < 8; ++j)
      v[j] = d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
  }
};

template <>
struct Format<17> {  // IQ2_XS
  static constexpr int kBlock = 256;
  static constexpr int kBlockBytes = sizeof(block_iq2_xs);
  static constexpr int kRowMeta = 0;

  __device__ static __forceinline__ void unit(const uint8_t*, const uint8_t* blk, int u, float* v) {
    const block_iq2_xs* x = reinterpret_cast<const block_iq2_xs*>(blk);
    const int ib = u / 4;
    const int il = u % 4;
    const uint16_t* q2 = x->qs + 4 * ib;
    const uint8_t* grid = (const uint8_t*)(iq2xs_grid + (q2[il] & 511));
    const float d = __half2float(x->d) * (0.5f + ((x->scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = ksigns_iq2xs[q2[il] >> 9];
#pragma unroll
    for (int j = 0; j < 8; ++j)
      v[j] = d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
  }
};

template <>
struct Format<22> {  // IQ2_S
  static constexpr int kBlock = 256;
  static constexpr int kBlockBytes = sizeof(block_iq2_s);
  static constexpr int kRowMeta = 0;

  __device__ static __forceinline__ void unit(const uint8_t*, const uint8_t* blk, int u, float* v) {
    const block_iq2_s* x = reinterpret_cast<const block_iq2_s*>(blk);
    const int ib = u / 4;
    const int il = u % 4;
    const uint8_t* grid = (const uint8_t*)(iq2s_grid + (x->qs[4 * ib + il] | ((x->qh[ib] << (8 - 2 * il)) & 0x300)));
    const float d = __half2float(x->d) * (0.5f + ((x->scales[ib] >> 4 * (il / 2)) & 0xf)) * 0.25f;
    const uint8_t signs = x->qs[QK_K / 8 + 4 * ib + il];
#pragma unroll
    for (int j = 0; j < 8; ++j)
      v[j] = d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
  }
};

template <>
struct Format<18> {  // IQ3_XXS
  static constexpr int kBlock = 256;
  static constexpr int kBlockBytes = sizeof(block_iq3_xxs);
  static constexpr int kRowMeta = 0;

  __device__ static __forceinline__ void unit(const uint8_t*, const uint8_t* blk, int u, float* v) {
    const block_iq3_xxs* x = reinterpret_cast<const block_iq3_xxs*>(blk);
    const int ib = u / 4;
    const int il = u % 4;
    const uint8_t* q3 = x->qs + 8 * ib;
    const uint16_t* gas = (const uint16_t*)(x->qs + QK_K / 4) + 2 * ib;
    const uint8_t* grid1 = (const uint8_t*)(iq3xxs_grid + q3[2 * il + 0]);
    const uint8_t* grid2 = (const uint8_t*)(iq3xxs_grid + q3[2 * il + 1]);
    const uint32_t aux32 = gas[0] | (gas[1] << 16);
    const float d = __half2float(x->d) * (0.5f + (aux32 >> 28)) * 0.5f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * il) & 127];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j + 0] = d * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
      v[j + 4] = d * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
    }
  }
};

template <>
struct Format<21> {  // IQ3_S
  static constexpr int kBlock = 256;
  static constexpr int kBlockBytes = sizeof(block_iq3_s);
  static constexpr int kRowMeta = 0;

  __device__ static __forceinline__ void unit(const uint8_t*, const uint8_t* blk, int u, float* v) {
    const block_iq3_s* x = reinterpret_cast<const block_iq3_s*>(blk);
    const int ib = u / 4;
    const int il = u % 4;
    const uint8_t* qs = x->qs + 8 * ib;
    const uint8_t* grid1 = (const uint8_t*)(iq3xs_grid + (qs[2 * il + 0] | ((x->qh[ib] << (8 - 2 * il)) & 256)));
    const uint8_t* grid2 = (const uint8_t*)(iq3xs_grid + (qs[2 * il + 1] | ((x->qh[ib] << (7 - 2 * il)) & 256)));
    const float d = __half2float(x->d) * (0.5f + ((x->scales[ib / 2] >> 4 * (ib % 2)) & 0xf)) * 0.5f;
    const uint8_t signs = x->signs[4 * ib + il];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j + 0] = d * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
      v[j + 4] = d * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
    }
  }
};

template <>
struct Format<19> {  // IQ1_S
  static constexpr int kBlock = 256;
  static constexpr int kBlockBytes = sizeof(block_iq1_s);
  static constexpr int kRowMeta = 0;

  __device__ static __forceinline__ void unit(const uint8_t*, const uint8_t* blk, int u, float* v) {
    const block_iq1_s* x = reinterpret_cast<const block_iq1_s*>(blk);
    const int ib = u / 4;
    const int il = u % 4;
    const float delta = x->qh[ib] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA;
    const float d = __half2float(x->d) * (2 * ((x->qh[ib] >> 12) & 7) + 1);
    uint32_t grid32[2];
    const int8_t* q = (const int8_t*)grid32;
    grid32[0] = iq1s_grid_gpu[x->qs[4 * ib + il] | (((x->qh[ib] >> 3 * il) & 7) << 8)];
    grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
    grid32[0] &= 0x0f0f0f0f;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      v[j] = d * (q[j] + delta);
  }
};

template <>
struct Format<29> {  // IQ1_M
  static constexpr int kBlock = 256;
  static constexpr int kBlockBytes = sizeof(block_iq1_m);
  static constexpr int kRowMeta = 0;

  __device__ static __forceinline__ void unit(const uint8_t*, const uint8_t* blk, int u, float* v) {
    const block_iq1_m* x = reinterpret_cast<const block_iq1_m*>(blk);
    const int ib = u / 4;
    const int il = u % 4;
    const uint16_t* sc = (const uint16_t*)x->scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const int ib16 = 2 * ib + il / 2;
    const float d = __half2float(scale.f16) * (2 * ((sc[ib16 / 4] >> 3 * (ib16 % 4)) & 0x7) + 1);
    const float delta = x->qh[2 * ib + il / 2] & (0x08 << 4 * (il % 2)) ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA;
    uint32_t grid32[2];
    const int8_t* q = (const int8_t*)grid32;
    grid32[0] = iq1s_grid_gpu[x->qs[4 * ib + il] | (((x->qh[2 * ib + il / 2] >> 4 * (il % 2)) & 7) << 8)];
    grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
    grid32[0] &= 0x0f0f0f0f;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      v[j] = d * (q[j] + delta);
  }
};

template <>
struct Format<20> {  // IQ4_NL: value p < 16 the low nibble of qs[p], else the high one of qs[p - 16]
  static constexpr int kBlock = 32;
  static constexpr int kBlockBytes = sizeof(block_iq4_nl);
  static constexpr int kRowMeta = 0;

  __device__ static __forceinline__ void unit(const uint8_t*, const uint8_t* blk, int u, float* v) {
    const block_iq4_nl* x = reinterpret_cast<const block_iq4_nl*>(blk);
    const float d = __half2float(x->d);
    const int p0 = kUnit * u;
    const int s = p0 < 16 ? 0 : 4;
    const uint8_t* q4 = x->qs + (p0 & 15);
#pragma unroll
    for (int j = 0; j < kUnit; ++j)
      v[j] = d * kvalues_iq4nl[(q4[j] >> s) & 0xf];
  }
};

template <>
struct Format<23> {  // IQ4_XS: IQ4_NL's layout in each 32-value group, a 6-bit scale a group
  static constexpr int kBlock = 256;
  static constexpr int kBlockBytes = sizeof(block_iq4_xs);
  static constexpr int kRowMeta = 0;

  __device__ static __forceinline__ void unit(const uint8_t*, const uint8_t* blk, int u, float* v) {
    const block_iq4_xs* x = reinterpret_cast<const block_iq4_xs*>(blk);
    const int ib = u / 4;
    const int p0 = kUnit * (u % 4);
    const int s = p0 < 16 ? 0 : 4;
    const uint8_t* q4 = x->qs + 16 * ib + (p0 & 15);
    const float d = __half2float(x->d) *
                    ((((x->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((x->scales_h >> 2 * ib) & 3) << 4)) - 32);
#pragma unroll
    for (int j = 0; j < kUnit; ++j)
      v[j] = d * kvalues_iq4nl[(q4[j] >> s) & 0xf];
  }
};

}  // namespace dequant
}  // namespace gguf
}  // namespace sglang
