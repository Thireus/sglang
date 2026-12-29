// SPDX-License-Identifier: MIT
//
// gguf_moe_vec_multi_gen.cuh for ik_llama.cpp's Gyro trellis types: the same host entry, launching
// the family's kernel (moe_vec_multi_tq, gguf/moe_vec_tq.cuh) in place of moe_vec_multi_gen. The two
// take the same arguments and give the same bits.
#pragma once

#include <sgl_kernel/quantization/gguf/moe_vec_multi_gen.cuh>
#include <sgl_kernel/quantization/gguf/moe_vec_tq.cuh>

#define moe_vec_multi_gen moe_vec_multi_tq
#include "gguf_moe_vec_multi_gen.cuh"
#undef moe_vec_multi_gen
