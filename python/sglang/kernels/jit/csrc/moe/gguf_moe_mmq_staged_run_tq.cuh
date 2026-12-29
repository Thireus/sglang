// SPDX-License-Identifier: MIT
//
// gguf_moe_mmq_staged_run.cuh for ik_llama.cpp's Gyro trellis types: the same host entry, launching
// the family's kernel (gguf_mma/mmq_staged_run_tq.cuh) in place of gguf_moe_mmq_staged_run_kernel.
// The two take the same arguments and give the same bits.
#pragma once

#include <sgl_kernel/quantization/gguf_mma/mmq_staged_run_tq.cuh>

#define gguf_moe_mmq_staged_run_kernel gguf_moe_mmq_staged_run_tq_kernel
#include "gguf_moe_mmq_staged_run.cuh"
#undef gguf_moe_mmq_staged_run_kernel
