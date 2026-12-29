// SPDX-License-Identifier: MIT
//
// gguf_moe_vec_multi_gen.cuh for a type whose row header is wider than the address its rows
// start on: rows on the type's kAlignment, as gguf_moe_vec_even.cuh.
#pragma once

#include <sgl_kernel/quantization/gguf/moe_vec_multi_gen.cuh>
#include <sgl_kernel/quantization/gguf/moe_vec_multi_kt.cuh>

#include "gguf_moe_vec_even.cuh"

// max() without an argument (std::numeric_limits) stays itself
#define max(...) max(__VA_OPT__({2, Format::kAlignment}))
#include "gguf_moe_vec_multi_gen.cuh"
#undef max
