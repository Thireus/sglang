// SPDX-License-Identifier: MIT
//
// The rows of the float types in the type table of the dense GGUF vector kernel (vec_rows.cuh),
// for the modules of these types.
#pragma once

#include "vec_dot_fp4.cuh"
#include "vec_rows_format.cuh"

namespace sglang {
namespace gguf {

template <>
struct VecRowsFormat<GGML_TYPE_MXFP4_ID>
    : VecRowsFormatIqk<block_mxfp4_x8, MXFP4_ROW_META, MXFP4_ALIGNMENT, vec_dot_mxfp4_q8_1> {};
template <>
struct VecRowsFormat<GGML_TYPE_NVFP4_KS_ID>
    : VecRowsFormatIqk<block_nvfp4_x4, NVFP4_KS_ROW_META, NVFP4_KS_ALIGNMENT, vec_dot_nvfp4_ks_q8_1> {};

}  // namespace gguf
}  // namespace sglang
