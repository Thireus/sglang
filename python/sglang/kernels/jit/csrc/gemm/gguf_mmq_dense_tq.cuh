// SPDX-License-Identifier: MIT
//
// gguf_mmq_dense.cuh for ik_llama.cpp's Gyro trellis types: the same host entry, launching the
// family's kernels (gguf_mma/mmq_dense_tq.cuh) in place of gguf_mmq_dense_kernel and
// gguf_mmq_dense_stream_k_kernel. They take the same arguments and give the same bits.
#pragma once

#include <sgl_kernel/quantization/gguf_mma/mmq_dense_tq.cuh>

#define gguf_mmq_dense_kernel gguf_mmq_dense_tq_kernel
#define gguf_mmq_dense_stream_k_kernel gguf_mmq_dense_stream_k_tq_kernel
#include "gguf_mmq_dense.cuh"
#undef gguf_mmq_dense_stream_k_kernel
#undef gguf_mmq_dense_kernel
