// SPDX-License-Identifier: MIT
//
// A dense packed GGUF matrix times a few rows of Q8_1 activations in one pass over the weights.
// The dot products are the ones of the MoE vector kernels: ggml's (vecdotq.cuh, through
// moe_vec.cuh) and ik_llama.cpp's (moe_vec_iqk.cuh). For every block the dot product is
// evaluated once per input row. The calls are inlined into one loop body with no store between
// them, so the weight words of a block are loaded and unpacked once for all the rows, and each
// row's sum is the float expression moe_vec_q / moe_vec_iqk evaluate for it.
//
// A CTA is blockDim.z weight rows of blockDim.y warps each (blockDim.x is the warp). The kernels
// are built in two forms. With one warp a row (kOneWarp) a thread takes the blocks moe_vec_q /
// moe_vec_iqk give it, in the same order, and the warp's sum is theirs: a row's result does not
// depend on how many rows share the pass and equals what the one-row kernels write. With several
// warps a row the blocks of a row are dealt to its warps in turn (ik_llama.cpp's mul_mat_vec_q
// shape: fewer steps a thread, which is what a small matrix needs), each warp sums its own share
// and the row's warps are added in order: the same products, summed in another order.
#pragma once

#include "moe_vec_iqk.cuh"
#include <cstdint>

namespace sglang {
namespace gguf {

// Warps of a CTA at most: 256 threads launch whatever registers an instance of the kernel takes
// (255 a thread at most), so no launch bound is put on the kernels (one costs the trellis types
// 5 % at one row of input).
inline constexpr int kVecRowsMaxWarps = 8;
// Rows of input a pass of the several-warp form takes at most (it serves one row of input and
// small matrices: fewer instances to build).
inline constexpr int kVecRowsMaxWarpedRows = 8;

// Warp sums of the kN input rows, then (several warps a row) the sum over the row's warps
// through the CTA's scratch, one slot a warp and input row; dst is [input rows, weight rows].
// A weight row past the matrix (the last CTA of a several-row form) is not live: its warps
// still reach the barrier of the several-warp form and write nothing.
template <typename scalar_t, int kN, bool kOneWarp>
static __device__ __forceinline__ void
vec_rows_store(float* tmp, scalar_t* __restrict__ dst, int nrows, int row, bool live) {
#pragma unroll
  for (int r = 0; r < kN; ++r) {
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
      tmp[r] += SGLANG_SHFL_XOR_SYNC(uint32_t(-1), tmp[r], mask);
    }
  }
  if constexpr (kOneWarp) {
    if (live && threadIdx.x == 0) {
#pragma unroll
      for (int r = 0; r < kN; ++r) {
        dst[(int64_t)r * nrows + row] = tmp[r];
      }
    }
  } else {
    __shared__ float part[kVecRowsMaxWarps][kN];
    const int warp0 = threadIdx.z * blockDim.y;
    if (threadIdx.x == 0) {
#pragma unroll
      for (int r = 0; r < kN; ++r) {
        part[warp0 + threadIdx.y][r] = tmp[r];
      }
    }
    __syncthreads();
    if (live && threadIdx.x == 0 && threadIdx.y == 0) {
#pragma unroll
      for (int r = 0; r < kN; ++r) {
        float sum = part[warp0][r];
        for (int w = 1; w < blockDim.y; ++w) {
          sum += part[warp0 + w][r];
        }
        dst[(int64_t)r * nrows + row] = sum;
      }
    }
  }
}

// ggml's types: whole blocks of qk values, no row header (moe_vec_q's addressing).
template <
    typename scalar_t,
    int qk,
    int qi,
    typename block_q_t,
    int vdr,
    vec_dot_q_cuda_t vec_dot,
    int kN,
    bool kOneWarp>
static __global__ void vec_rows_q(
    const void* __restrict__ vx,
    const void* __restrict__ vy,
    scalar_t* __restrict__ dst,
    const int ncols,
    const int nrows,
    const int token_stride) {
  const int row = blockIdx.x * blockDim.z + threadIdx.z;
  const bool live = row < nrows;
  if (kOneWarp && !live) {
    return;
  }
  const int warps = kOneWarp ? 1 : blockDim.y;
  const int tid = kOneWarp ? threadIdx.x : threadIdx.y * WARP_SIZE + threadIdx.x;
  const int blocks_per_row = live ? ncols / qk : 0;
  const int blocks_per_iter = vdr * warps * WARP_SIZE / qi;
  const block_q_t* x = (const block_q_t*)vx + (int64_t)row * blocks_per_row;
  const int iqs = vdr * (tid % (qi / vdr));  // x block quant index when casting the quants to int

  float tmp[kN];
#pragma unroll
  for (int r = 0; r < kN; ++r) {
    tmp[r] = 0.0f;
  }
  for (int i = tid / (qi / vdr); i < blocks_per_row; i += blocks_per_iter) {
    const int iby = i * (qk / QK8_1);  // y block index that aligns with x block i
#pragma unroll
    for (int r = 0; r < kN; ++r) {
      const block_q8_1* y = (const block_q8_1*)(((const int*)vy) + (int64_t)r * token_stride);
      tmp[r] += vec_dot(&x[i], &y[iby], iqs);
    }
  }
  vec_rows_store<scalar_t, kN, kOneWarp>(tmp, dst, nrows, row, live);
}

// ik_llama.cpp's types: a row is row_meta bytes of header and whole blocks of 256 values
// (moe_vec_iqk's addressing).
template <
    typename scalar_t,
    typename block_q_t,
    int row_meta,
    int vdr,
    vec_dot_iqk_cuda_t vec_dot,
    int kN,
    bool kOneWarp>
static __global__ void vec_rows_iqk(
    const void* __restrict__ vx,
    const void* __restrict__ vy,
    scalar_t* __restrict__ dst,
    const int ncols,
    const int nrows,
    const int token_stride) {
  constexpr int qi = QK_K / 8;  // QI4_XS: 32 four-value words per block
  const int row = blockIdx.x * blockDim.z + threadIdx.z;
  const bool live = row < nrows;
  if (kOneWarp && !live) {
    return;
  }
  const int warps = kOneWarp ? 1 : blockDim.y;
  const int tid = kOneWarp ? threadIdx.x : threadIdx.y * WARP_SIZE + threadIdx.x;
  const int blocks_per_row = live ? ncols / QK_K : 0;
  const int blocks_per_iter = vdr * warps * WARP_SIZE / qi;
  const int64_t row_size = row_meta + (int64_t)blocks_per_row * sizeof(block_q_t);
  const void* x = (const char*)vx + (int64_t)row * row_size;
  const int iqs = vdr * (tid % (qi / vdr));

  float tmp[kN];
#pragma unroll
  for (int r = 0; r < kN; ++r) {
    tmp[r] = 0.0f;
  }
  for (int i = tid / (qi / vdr); i < blocks_per_row; i += blocks_per_iter) {
#pragma unroll
    for (int r = 0; r < kN; ++r) {
      const block_q8_1* y = (const block_q8_1*)(((const int*)vy) + (int64_t)r * token_stride);
      vec_dot(x, &y[i * (QK_K / QK8_1)], i, iqs, &tmp[r]);
    }
  }
  vec_rows_store<scalar_t, kN, kOneWarp>(tmp, dst, nrows, row, live);
}

}  // namespace gguf
}  // namespace sglang

// ik_llama.cpp's nibble trellis types: their kernel (it ends with vec_rows_store too).
#include "vec_rows_nt.cuh"

namespace sglang {
namespace gguf {

// The layout of a type's packed rows and its kernel: row bytes = kRowMeta + K / kBlockSize *
// kBlockBytes, a row starting on kAlignment (see gguf_moe_vec.cuh). kThreadsPerBlock threads
// share a block, each taking one run of its values a step.
template <int kQuantType>
struct VecRowsFormat;

#define GGUF_VEC_ROWS_Q(type, qk, qi, block, vdr, dot)                                                                 \
  template <>                                                                                                          \
  struct VecRowsFormat<type> {                                                                                         \
    static constexpr int kBlockSize = qk;                                                                              \
    static constexpr int kRowMeta = 0;                                                                                 \
    static constexpr int kBlockBytes = sizeof(block);                                                                  \
    static constexpr int kAlignment = alignof(block);                                                                  \
    static constexpr int kThreadsPerBlock = (qi) / (vdr);                                                              \
    template <typename scalar_t, int kN>                                                                               \
    static void launch(                                                                                                \
        dim3 grid,                                                                                                     \
        dim3 threads,                                                                                                  \
        cudaStream_t stream,                                                                                           \
        const void* w,                                                                                                 \
        const void* q,                                                                                                 \
        scalar_t* y,                                                                                                   \
        int k,                                                                                                         \
        int n,                                                                                                         \
        int stride) {                                                                                                  \
      if (threads.y == 1) {                                                                                            \
        vec_rows_q<scalar_t, qk, qi, block, vdr, dot, kN, true><<<grid, threads, 0, stream>>>(w, q, y, k, n, stride);  \
      } else if constexpr (kN <= kVecRowsMaxWarpedRows) {                                                              \
        vec_rows_q<scalar_t, qk, qi, block, vdr, dot, kN, false><<<grid, threads, 0, stream>>>(w, q, y, k, n, stride); \
      }                                                                                                                \
    }                                                                                                                  \
  }

#define GGUF_VEC_ROWS_IQK(type, block, meta, alignment, dot)                                                         \
  template <>                                                                                                        \
  struct VecRowsFormat<type> {                                                                                       \
    static constexpr int kBlockSize = QK_K;                                                                          \
    static constexpr int kRowMeta = meta;                                                                            \
    static constexpr int kBlockBytes = sizeof(block);                                                                \
    static constexpr int kAlignment = alignment;                                                                     \
    static constexpr int kThreadsPerBlock = QK_K / 8 / 4;                                                            \
    template <typename scalar_t, int kN>                                                                             \
    static void launch(                                                                                              \
        dim3 grid,                                                                                                   \
        dim3 threads,                                                                                                \
        cudaStream_t stream,                                                                                         \
        const void* w,                                                                                               \
        const void* q,                                                                                               \
        scalar_t* y,                                                                                                 \
        int k,                                                                                                       \
        int n,                                                                                                       \
        int stride) {                                                                                                \
      if (threads.y == 1) {                                                                                          \
        vec_rows_iqk<scalar_t, block, meta, 4, dot, kN, true><<<grid, threads, 0, stream>>>(w, q, y, k, n, stride);  \
      } else if constexpr (kN <= kVecRowsMaxWarpedRows) {                                                            \
        vec_rows_iqk<scalar_t, block, meta, 4, dot, kN, false><<<grid, threads, 0, stream>>>(w, q, y, k, n, stride); \
      }                                                                                                              \
    }                                                                                                                \
  }

GGUF_VEC_ROWS_Q(2, QK4_0, QI4_0, block_q4_0, VDR_Q4_0_Q8_1_MMVQ, vec_dot_q4_0_q8_1);
GGUF_VEC_ROWS_Q(3, QK4_0, QI4_1, block_q4_1, VDR_Q4_1_Q8_1_MMVQ, vec_dot_q4_1_q8_1);
GGUF_VEC_ROWS_Q(6, QK5_0, QI5_0, block_q5_0, VDR_Q5_0_Q8_1_MMVQ, vec_dot_q5_0_q8_1);
GGUF_VEC_ROWS_Q(7, QK5_1, QI5_1, block_q5_1, VDR_Q5_1_Q8_1_MMVQ, vec_dot_q5_1_q8_1);
GGUF_VEC_ROWS_Q(8, QK8_0, QI8_0, block_q8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1);
GGUF_VEC_ROWS_Q(10, QK_K, QI2_K, block_q2_K, VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1);
GGUF_VEC_ROWS_Q(11, QK_K, QI3_K, block_q3_K, VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1);
GGUF_VEC_ROWS_Q(12, QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1);
GGUF_VEC_ROWS_Q(13, QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1);
GGUF_VEC_ROWS_Q(14, QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1);
GGUF_VEC_ROWS_Q(16, QK_K, QI2_XXS, block_iq2_xxs, 1, vec_dot_iq2_xxs_q8_1);
GGUF_VEC_ROWS_Q(17, QK_K, QI2_XS, block_iq2_xs, 1, vec_dot_iq2_xs_q8_1);
GGUF_VEC_ROWS_Q(18, QK_K, QI3_XXS, block_iq3_xxs, 1, vec_dot_iq3_xxs_q8_1);
GGUF_VEC_ROWS_Q(19, QK_K, QI1_S, block_iq1_s, 1, vec_dot_iq1_s_q8_1);
GGUF_VEC_ROWS_Q(20, QK4_NL, QI4_NL, block_iq4_nl, VDR_Q4_0_Q8_1_MMVQ, vec_dot_iq4_nl_q8_1);
GGUF_VEC_ROWS_Q(21, QK_K, QI3_XS, block_iq3_s, 1, vec_dot_iq3_s_q8_1);
GGUF_VEC_ROWS_Q(22, QK_K, QI2_S, block_iq2_s, 1, vec_dot_iq2_s_q8_1);
GGUF_VEC_ROWS_Q(23, QK_K, QI4_XS, block_iq4_xs, 1, vec_dot_iq4_xs_q8_1);
GGUF_VEC_ROWS_Q(29, QK_K, QI1_M, block_iq1_m, 1, vec_dot_iq1_m_q8_1);

GGUF_VEC_ROWS_IQK(144, block_iq4_ks, IQ4_KS_ROW_META, alignof(block_iq4_ks), vec_dot_iq4_ks_q8_1);
GGUF_VEC_ROWS_IQK(145, block_iq2_ks, IQ2_KS_ROW_META, alignof(block_iq2_ks), vec_dot_iq2_ks_q8_1);
GGUF_VEC_ROWS_IQK(146, block_iq4_kss, IQ4_KSS_ROW_META, alignof(block_iq4_kss), vec_dot_iq4_kss_q8_1);
GGUF_VEC_ROWS_IQK(152, block_iq5_ks, IQ5_KS_ROW_META, alignof(block_iq5_ks), vec_dot_iq5_ks_q8_1);
GGUF_VEC_ROWS_IQK(153, block_iq2_kt, IQK_KT_ROW_META, alignof(block_iq2_kt), vec_dot_iq2_kt_q8_1);
GGUF_VEC_ROWS_IQK(154, block_iq3_kt, IQK_KT_ROW_META, alignof(block_iq3_kt), vec_dot_iq3_kt_q8_1);
GGUF_VEC_ROWS_IQK(155, block_iq4_kt, IQK_KT_ROW_META, alignof(block_iq4_kt), vec_dot_iq4_kt_q8_1);
GGUF_VEC_ROWS_IQK(156, block_iq3_ks, IQ3_KS_ROW_META, alignof(block_iq3_ks), vec_dot_iq3_ks_q8_1);
GGUF_VEC_ROWS_IQK(157, block_iq2_kl, IQ2_KL_ROW_META, alignof(block_iq2_kl), vec_dot_iq2_kl_q8_1);
GGUF_VEC_ROWS_IQK(158, block_iq1_kt, IQK_KT_ROW_META, alignof(block_iq1_kt), vec_dot_iq1_kt_q8_1);
GGUF_VEC_ROWS_IQK(137, block_iq2_k, IQ2_K_ROW_META, IQ2_K_ALIGNMENT, vec_dot_iq2_k_q8_1);
GGUF_VEC_ROWS_IQK(138, block_iq3_k, IQ3_K_ROW_META, IQ3_K_ALIGNMENT, vec_dot_iq3_k_q8_1);
GGUF_VEC_ROWS_IQK(139, block_iq4_k, IQ4_K_ROW_META, IQ4_K_ALIGNMENT, vec_dot_iq4_k_q8_1);
GGUF_VEC_ROWS_IQK(140, block_iq5_k, IQ5_K_ROW_META, IQ5_K_ALIGNMENT, vec_dot_iq5_k_q8_1);
GGUF_VEC_ROWS_IQK(141, block_iq6_k, IQ6_K_ROW_META, IQ6_K_ALIGNMENT, vec_dot_iq6_k_q8_1);
GGUF_VEC_ROWS_IQK(133, block_q6_0_x8, Q6_0_ROW_META, Q6_0_ALIGNMENT, vec_dot_q6_0_q8_1);
GGUF_VEC_ROWS_IQK(151, block_q8_kv, Q8_KV_ROW_META, Q8_KV_ALIGNMENT, vec_dot_q8_kv_q8_1);
GGUF_VEC_ROWS_IQK(219, block_iq1_s_r4_x8, IQ1_S_R4_ROW_META, IQ1_S_R4_ALIGNMENT, vec_dot_iq1_s_r4_q8_1);
GGUF_VEC_ROWS_IQK(229, block_iq1_m_r4_x8, IQ1_M_R4_ROW_META, IQ1_M_R4_ALIGNMENT, vec_dot_iq1_m_r4_q8_1);
GGUF_VEC_ROWS_IQK(399, block_q8_k_r8_row, Q8_K_R8_ROW_META, Q8_K_R8_ALIGNMENT, vec_dot_q8_k_r8_q8_1);
GGUF_VEC_ROWS_IQK(135, block_iq2_bn_x4, IQ2_BN_ROW_META, IQ2_BN_ALIGNMENT, vec_dot_iq2_bn_q8_1);
GGUF_VEC_ROWS_IQK(134, block_iq1_bn_x4, IQ1_BN_ROW_META, IQ1_BN_ALIGNMENT, vec_dot_iq1_bn_q8_1);

// IQ4_NT and IQ3_NT: rows of another layout (vec_row_layout.cuh), the kernel of vec_rows_nt.cuh.
template <>
struct VecRowsFormat<171> : VecRowsNtFormat<64> {};
template <>
struct VecRowsFormat<172> : VecRowsNtFormat<48> {};

#undef GGUF_VEC_ROWS_Q
#undef GGUF_VEC_ROWS_IQK

}  // namespace gguf
}  // namespace sglang
