// SPDX-License-Identifier: MIT
//
// The rows of the dense vector kernel's type table (vec_rows.cuh) for ik_llama.cpp's two 16-row
// types. Compiled behind the kernel's source (kernels/ops/moe/gguf_type_headers.py).
#pragma once

#include "vec_dot_r16.cuh"
#include "vec_rows_format.cuh"

namespace sglang {
namespace gguf {

template <>
struct VecRowsFormat<GGML_TYPE_Q8_K_R16_ID>
    : VecRowsFormatIqk<block_q8_k_r16_row, Q8_K_R16_ROW_META, Q8_K_R16_ALIGNMENT, vec_dot_q8_k_r16_q8_1> {};

template <>
struct VecRowsFormat<GGML_TYPE_IQ3_KS_R16_ID>
    : VecRowsFormatIqk<block_iq3_ks, IQ3_KS_R16_ROW_META, IQ3_KS_R16_ALIGNMENT, vec_dot_iq3_ks_r16_q8_1> {};

}  // namespace gguf
}  // namespace sglang
