#pragma once

#include <sgl_kernel/quantization/gguf/ggml-common.h>
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/quantization/gguf/moe_vec.cuh>
#include <sgl_kernel/quantization/gguf/moe_vec_iqk.cuh>
#include <sgl_kernel/quantization/gguf/moe_vec_nt.cuh>
#include <sgl_kernel/quantization/gguf/quantize_q8_1.cuh>
#include <sgl_kernel/quantization/gguf/vec_row_layout.cuh>
#include <sgl_kernel/quantization/gguf/vecdotq.cuh>

#include <cstdint>
#include <limits>

namespace sglang {
namespace gguf {

template <int kQuantType>
struct MoeVecFormat;

#define GGUF_MOE_VEC_FORMAT_ALIGNED(type, qk, block, meta, alignment, launcher)              \
  template <>                                                                                \
  struct MoeVecFormat<type> {                                                                \
    static constexpr int kBlockSize = qk;                                                    \
    static constexpr int kRowMeta = meta;                                                    \
    static constexpr int kBlockBytes = sizeof(block);                                        \
    static constexpr int kAlignment = alignment;                                             \
    template <typename scalar_t>                                                             \
    static void                                                                              \
    run(const void* w,                                                                       \
        const void* q,                                                                       \
        scalar_t* y,                                                                         \
        const int* ids,                                                                      \
        int topk,                                                                            \
        int m,                                                                               \
        int k,                                                                               \
        int n,                                                                               \
        int stride,                                                                          \
        int expert_lo,                                                                       \
        int expert_hi,                                                                       \
        cudaStream_t stream) {                                                               \
      launcher<scalar_t>(w, q, y, ids, topk, m, k, n, stride, stream, expert_lo, expert_hi); \
    }                                                                                        \
  }

// Row bytes = kRowMeta + K / kBlockSize * kBlockBytes (ggml_row_size): ik's IQ4_KS and trellis
// (KT) rows start with a 4-byte scale, its IQ2_KS / IQ3_KS / IQ2_KL rows with a 2-byte one.
// kAlignment is the
// address a row must start on: the block's own, or more when the dot product loads wider words
// than the block's fields (IQ2_K reads its scales and codes as 32-bit words).
#define GGUF_MOE_VEC_FORMAT_META(type, qk, block, meta, launcher) \
  GGUF_MOE_VEC_FORMAT_ALIGNED(type, qk, block, meta, alignof(block), launcher)
#define GGUF_MOE_VEC_FORMAT(type, qk, block, launcher) GGUF_MOE_VEC_FORMAT_META(type, qk, block, 0, launcher)

GGUF_MOE_VEC_FORMAT(2, QK4_0, block_q4_0, moe_vec_q4_0_q8_1_cuda);
GGUF_MOE_VEC_FORMAT(3, QK4_0, block_q4_1, moe_vec_q4_1_q8_1_cuda);
GGUF_MOE_VEC_FORMAT(6, QK5_0, block_q5_0, moe_vec_q5_0_q8_1_cuda);
GGUF_MOE_VEC_FORMAT(7, QK5_1, block_q5_1, moe_vec_q5_1_q8_1_cuda);
GGUF_MOE_VEC_FORMAT(8, QK8_0, block_q8_0, moe_vec_q8_0_q8_1_cuda);
GGUF_MOE_VEC_FORMAT(10, QK_K, block_q2_K, moe_vec_q2_K_q8_1_cuda);
GGUF_MOE_VEC_FORMAT(11, QK_K, block_q3_K, moe_vec_q3_K_q8_1_cuda);
GGUF_MOE_VEC_FORMAT(12, QK_K, block_q4_K, moe_vec_q4_K_q8_1_cuda);
GGUF_MOE_VEC_FORMAT(13, QK_K, block_q5_K, moe_vec_q5_K_q8_1_cuda);
GGUF_MOE_VEC_FORMAT(14, QK_K, block_q6_K, moe_vec_q6_K_q8_1_cuda);
GGUF_MOE_VEC_FORMAT(16, QK_K, block_iq2_xxs, moe_vec_iq2_xxs_q8_1_cuda);
GGUF_MOE_VEC_FORMAT(17, QK_K, block_iq2_xs, moe_vec_iq2_xs_q8_1_cuda);
GGUF_MOE_VEC_FORMAT(18, QK_K, block_iq3_xxs, moe_vec_iq3_xxs_q8_1_cuda);
GGUF_MOE_VEC_FORMAT(19, QK_K, block_iq1_s, moe_vec_iq1_s_q8_1_cuda);
GGUF_MOE_VEC_FORMAT(20, QK4_NL, block_iq4_nl, moe_vec_iq4_nl_q8_1_cuda);
GGUF_MOE_VEC_FORMAT(21, QK_K, block_iq3_s, moe_vec_iq3_s_q8_1_cuda);
GGUF_MOE_VEC_FORMAT(22, QK_K, block_iq2_s, moe_vec_iq2_s_q8_1_cuda);
GGUF_MOE_VEC_FORMAT(23, QK_K, block_iq4_xs, moe_vec_iq4_xs_q8_1_cuda);
GGUF_MOE_VEC_FORMAT(29, QK_K, block_iq1_m, moe_vec_iq1_m_q8_1_cuda);
GGUF_MOE_VEC_FORMAT_META(144, QK_K, block_iq4_ks, IQ4_KS_ROW_META, moe_vec_iq4_ks_q8_1_cuda);
GGUF_MOE_VEC_FORMAT_META(145, QK_K, block_iq2_ks, IQ2_KS_ROW_META, moe_vec_iq2_ks_q8_1_cuda);
GGUF_MOE_VEC_FORMAT_META(146, QK_K, block_iq4_kss, IQ4_KSS_ROW_META, moe_vec_iq4_kss_q8_1_cuda);
GGUF_MOE_VEC_FORMAT_META(152, QK_K, block_iq5_ks, IQ5_KS_ROW_META, moe_vec_iq5_ks_q8_1_cuda);
GGUF_MOE_VEC_FORMAT_META(153, QK_K, block_iq2_kt, IQK_KT_ROW_META, moe_vec_iq2_kt_q8_1_cuda);
GGUF_MOE_VEC_FORMAT_META(154, QK_K, block_iq3_kt, IQK_KT_ROW_META, moe_vec_iq3_kt_q8_1_cuda);
GGUF_MOE_VEC_FORMAT_META(155, QK_K, block_iq4_kt, IQK_KT_ROW_META, moe_vec_iq4_kt_q8_1_cuda);
GGUF_MOE_VEC_FORMAT_META(156, QK_K, block_iq3_ks, IQ3_KS_ROW_META, moe_vec_iq3_ks_q8_1_cuda);
GGUF_MOE_VEC_FORMAT_META(157, QK_K, block_iq2_kl, IQ2_KL_ROW_META, moe_vec_iq2_kl_q8_1_cuda);
GGUF_MOE_VEC_FORMAT_META(158, QK_K, block_iq1_kt, IQK_KT_ROW_META, moe_vec_iq1_kt_q8_1_cuda);
GGUF_MOE_VEC_FORMAT_ALIGNED(137, QK_K, block_iq2_k, IQ2_K_ROW_META, IQ2_K_ALIGNMENT, moe_vec_iq2_k_q8_1_cuda);
GGUF_MOE_VEC_FORMAT_ALIGNED(138, QK_K, block_iq3_k, IQ3_K_ROW_META, IQ3_K_ALIGNMENT, moe_vec_iq3_k_q8_1_cuda);
GGUF_MOE_VEC_FORMAT_ALIGNED(139, QK_K, block_iq4_k, IQ4_K_ROW_META, IQ4_K_ALIGNMENT, moe_vec_iq4_k_q8_1_cuda);
GGUF_MOE_VEC_FORMAT_ALIGNED(140, QK_K, block_iq5_k, IQ5_K_ROW_META, IQ5_K_ALIGNMENT, moe_vec_iq5_k_q8_1_cuda);
GGUF_MOE_VEC_FORMAT_ALIGNED(141, QK_K, block_iq6_k, IQ6_K_ROW_META, IQ6_K_ALIGNMENT, moe_vec_iq6_k_q8_1_cuda);
GGUF_MOE_VEC_FORMAT_ALIGNED(133, QK_K, block_q6_0_x8, Q6_0_ROW_META, Q6_0_ALIGNMENT, moe_vec_q6_0_q8_1_cuda);
GGUF_MOE_VEC_FORMAT_ALIGNED(151, QK_K, block_q8_kv, Q8_KV_ROW_META, Q8_KV_ALIGNMENT, moe_vec_q8_kv_q8_1_cuda);
GGUF_MOE_VEC_FORMAT_ALIGNED(
    219, QK_K, block_iq1_s_r4_x8, IQ1_S_R4_ROW_META, IQ1_S_R4_ALIGNMENT, moe_vec_iq1_s_r4_q8_1_cuda);
GGUF_MOE_VEC_FORMAT_ALIGNED(
    229, QK_K, block_iq1_m_r4_x8, IQ1_M_R4_ROW_META, IQ1_M_R4_ALIGNMENT, moe_vec_iq1_m_r4_q8_1_cuda);
GGUF_MOE_VEC_FORMAT_ALIGNED(
    399, QK_K, block_q8_k_r8_row, Q8_K_R8_ROW_META, Q8_K_R8_ALIGNMENT, moe_vec_q8_k_r8_q8_1_cuda);
GGUF_MOE_VEC_FORMAT_ALIGNED(135, QK_K, block_iq2_bn_x4, IQ2_BN_ROW_META, IQ2_BN_ALIGNMENT, moe_vec_iq2_bn_q8_1_cuda);
GGUF_MOE_VEC_FORMAT_ALIGNED(134, QK_K, block_iq1_bn_x4, IQ1_BN_ROW_META, IQ1_BN_ALIGNMENT, moe_vec_iq1_bn_q8_1_cuda);

// IQ4_NT and IQ3_NT: rows of another layout (vec_row_layout.cuh), the kernel of moe_vec_nt.cuh.
template <>
struct MoeVecFormat<171> : MoeVecNtFormat<64> {};
template <>
struct MoeVecFormat<172> : MoeVecNtFormat<48> {};

#undef GGUF_MOE_VEC_FORMAT
#undef GGUF_MOE_VEC_FORMAT_META
#undef GGUF_MOE_VEC_FORMAT_ALIGNED

}  // namespace gguf

/// \brief Quantize input rows to Q8_1 and project compact GGUF expert routes.
/// \param expert_ids Contiguous int32 routes; negative IDs write zero without reading operands.
/// \param output Zero-initialized private output, matching the AOT vector projection lifetime.
/// \param quantized_input Private Q8_1 scratch, with the same padded-row format as the AOT ABI.
/// \param prequantized Nonzero: quantized_input already holds the Q8_1 rows of input (no quantize launch).
/// \param expert_lo, expert_hi The experts of weight are routes [expert_lo, expert_hi) (one cold group of a
/// layer): a route of another expert >= 0 is not written; weight holds expert_hi - expert_lo experts.
template <typename scalar_t, int kQuantType>
void gguf_moe_a8_vec(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView expert_ids,
    tvm::ffi::TensorView output,
    tvm::ffi::TensorView quantized_input,
    int64_t top_k,
    int64_t row,
    int64_t tokens,
    int64_t prequantized,
    int64_t expert_lo,
    int64_t expert_hi) {
  using namespace host;
  using Format = gguf::MoeVecFormat<kQuantType>;
  constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();
  CHECK_HOST(tokens >= 0 && tokens <= kMaxIndex && top_k > 0 && top_k <= kMaxIndex);
  CHECK_HOST(tokens <= 65535 / top_k) << "GGUF vector routes exceed the CUDA z-grid limit";
  CHECK_HOST(row > 0 && row <= kMaxIndex);

  auto device = SymbolicDevice{};
  auto columns = SymbolicSize{"columns"};
  auto experts = SymbolicSize{"experts"};
  TensorMatcher({tokens, columns}).with_dtype<scalar_t>().template with_device<kDLGPU>(device).verify(input);
  const int64_t k = columns.unwrap();
  CHECK_HOST(k > 0 && k <= kMaxIndex - 511 && k % Format::kBlockSize == 0);
  const int64_t packed_columns = gguf::vec_row_bytes<Format>(k);
  constexpr int kWeightAlignment = std::max({2, Format::kAlignment, Format::kRowMeta});
  TensorMatcher({experts, row, packed_columns})
      .with_dtype<uint8_t>()
      .with_device(device)
      .ensure_alignment(kWeightAlignment)
      .verify(weight);
  CHECK_HOST(packed_columns % kWeightAlignment == 0);
  CHECK_HOST(experts.unwrap() > 0 && experts.unwrap() <= kMaxIndex / row / (k / Format::kBlockSize));
  CHECK_HOST(expert_lo >= 0 && expert_lo < expert_hi && expert_hi <= kMaxIndex);
  CHECK_HOST(expert_hi - expert_lo == experts.unwrap()) << "the expert range must span the weight's experts";
  TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
  CHECK_HOST(expert_ids.numel() == tokens * top_k);
  TensorMatcher({tokens * top_k, row}).with_dtype<scalar_t>().with_device(device).verify(output);
  const int64_t padded = (k + 511) / 512 * 512;
  TensorMatcher({tokens, padded / 32 * 9}).with_dtype<int32_t>().with_device(device).verify(quantized_input);
  CHECK_HOST(tokens <= kMaxIndex / padded && tokens * top_k <= kMaxIndex / row);
  if (tokens == 0) return;

  const auto stream = LaunchKernel::resolve_device(device.unwrap());
  if (!prequantized) {
    quantize_row_q8_1_cuda<scalar_t>(
        static_cast<const scalar_t*>(input.data_ptr()),
        quantized_input.data_ptr(),
        static_cast<int>(k),
        static_cast<int>(tokens),
        stream);
  }
  Format::template run<scalar_t>(
      weight.data_ptr(),
      quantized_input.data_ptr(),
      static_cast<scalar_t*>(output.data_ptr()),
      static_cast<const int32_t*>(expert_ids.data_ptr()),
      static_cast<int>(top_k),
      static_cast<int>(tokens),
      static_cast<int>(k),
      static_cast<int>(row),
      static_cast<int>(padded / 32 * 9),
      static_cast<int>(expert_lo),
      static_cast<int>(expert_hi),
      stream);
  CHECK_CUDA(cudaGetLastError());
}

/// \brief The Q8_1 rows of input in the vector kernels' layout ([tokens, padded K / 32 * 9] int32), one
/// launch: what gguf_moe_a8_vec makes before its projection, for several projections of the same input.
template <typename scalar_t, int kQuantType>
void gguf_moe_a8_vec_quantize(tvm::ffi::TensorView input, tvm::ffi::TensorView quantized_input) {
  using namespace host;
  constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();
  auto device = SymbolicDevice{};
  auto tokens = SymbolicSize{"tokens"};
  auto columns = SymbolicSize{"columns"};
  TensorMatcher({tokens, columns}).with_dtype<scalar_t>().template with_device<kDLGPU>(device).verify(input);
  const int64_t k = columns.unwrap();
  CHECK_HOST(k > 0 && k <= kMaxIndex - 511 && k % 32 == 0);
  const int64_t padded = (k + 511) / 512 * 512;
  TensorMatcher({tokens, padded / 32 * 9}).with_dtype<int32_t>().with_device(device).verify(quantized_input);
  CHECK_HOST(tokens.unwrap() <= kMaxIndex / padded);
  if (tokens.unwrap() == 0) return;
  const auto stream = LaunchKernel::resolve_device(device.unwrap());
  quantize_row_q8_1_cuda<scalar_t>(
      static_cast<const scalar_t*>(input.data_ptr()),
      quantized_input.data_ptr(),
      static_cast<int>(k),
      static_cast<int>(tokens.unwrap()),
      stream);
  CHECK_CUDA(cudaGetLastError());
}

}  // namespace sglang
