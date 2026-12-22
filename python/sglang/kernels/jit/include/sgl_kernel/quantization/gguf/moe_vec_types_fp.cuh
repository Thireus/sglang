// SPDX-License-Identifier: MIT
//
// The rows of the float types in the type table of the GGUF MoE vector kernels
// (moe_vec_types.cuh), for the modules of these types.
#pragma once

#include "moe_vec_format.cuh"
#include "vec_dot_fp4.cuh"

namespace sglang {
namespace gguf {

template <>
struct MoeVecFormat<GGML_TYPE_MXFP4_ID>
    : MoeVecFormatIqk<block_mxfp4_x8, MXFP4_ROW_META, MXFP4_ALIGNMENT, vec_dot_mxfp4_q8_1> {};
template <>
struct MoeVecFormat<GGML_TYPE_NVFP4_KS_ID>
    : MoeVecFormatIqk<block_nvfp4_x4, NVFP4_KS_ROW_META, NVFP4_KS_ALIGNMENT, vec_dot_nvfp4_ks_q8_1> {};

}  // namespace gguf
}  // namespace sglang
