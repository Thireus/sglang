// SPDX-License-Identifier: MIT
//
// gguf_moe_vec.cuh for a type whose row header is wider than the address its rows start on: a
// float in front of blocks of 2 mod 4 bytes (IQ3_KS_R16), so that the rows of an odd number of
// blocks start on even addresses only and the dot product reads the float as two 16-bit words.
// The host entry of that file wants rows on max(kAlignment, kRowMeta) bytes. Here they are on
// kAlignment, which is the address the type's dot product reads from; nothing else differs.
// (The expression is replaced here, not there: every type's module includes that file.)
#pragma once

#include <sgl_kernel/quantization/gguf/ggml-common.h>
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/quantization/gguf/moe_vec_types.cuh>
#include <sgl_kernel/quantization/gguf/quantize_q8_1.cuh>
#include <sgl_kernel/quantization/gguf/vec_row_layout.cuh>
#include <sgl_kernel/quantization/gguf/vecdotq.cuh>

#include <algorithm>
#include <cstdint>
#include <limits>

// max() without an argument (std::numeric_limits) stays itself
#define max(...) max(__VA_OPT__({2, Format::kAlignment}))
#include "gguf_moe_vec.cuh"
#undef max
