// SPDX-License-Identifier: MIT
//
// gguf_vec_rows.cuh for a type whose row header is wider than the address its rows start on:
// rows on the type's kAlignment, as moe/gguf_moe_vec_even.cuh.
#pragma once

#include <sgl_kernel/quantization/gguf/ggml-common.h>
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/quantization/gguf/quantize_q8_1.cuh>
#include <sgl_kernel/quantization/gguf/vec_row_layout.cuh>
#include <sgl_kernel/quantization/gguf/vec_rows.cuh>

#include <algorithm>
#include <cstdint>
#include <limits>

// max() without an argument (std::numeric_limits) and max<type>(...) stay themselves
#define max(...) max(__VA_OPT__({2, Format::kAlignment}))
#include "gguf_vec_rows.cuh"
#undef max
