"""The fp32 scale a row of GGUF weights, applied to the output of a GEMM that ran without it.

NVFP4_KS and F8_E4M3_KS rows carry a float scale each. SGLang's Marlin kernels know one
scale a matrix or an expert, so they multiply the rows without theirs, and the scale of
weight row n multiplies output column n here:

* ``gguf_row_scale``: a dense layer's output, one launch;
* ``gguf_moe_swiglu_row_scale``: in the SwiGLU between the two projections of an MoE
  layer, with the scales of the gate and up rows of each route's expert;
* ``gguf_moe_sum_row_scale``: in the route-weighted sum over top-k, with the scales of the
  down rows of each route's expert, rounded once.

The two MoE forms take the place of the launches a layer without row scales makes there,
and add no rounding.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from tvm_ffi.module import Module

GGUF_ROW_SCALE_MAX_TOPK = 32


@cache_once
def _jit_gguf_row_scale_module(dtype: torch.dtype) -> Module:
    args = make_cpp_args(dtype)
    return load_jit(
        "gguf_row_scale",
        *args,
        cuda_files=["moe/gguf_row_scale.cuh"],
        cuda_wrappers=[
            ("dense", f"gguf_row_scale<{args}>"),
            ("swiglu", f"gguf_moe_swiglu_row_scale<{args}>"),
        ],
    )


@cache_once
def _jit_gguf_moe_sum_row_scale_module(dtype: torch.dtype, top_k: int) -> Module:
    if not 1 <= top_k <= GGUF_ROW_SCALE_MAX_TOPK:
        raise ValueError(
            f"gguf_moe_sum_row_scale: top-k {top_k} is not in 1..{GGUF_ROW_SCALE_MAX_TOPK}"
        )
    args = make_cpp_args(dtype, int(top_k))
    return load_jit(
        "gguf_moe_sum_row_scale",
        *args,
        cuda_files=["moe/gguf_row_scale.cuh"],
        cuda_wrappers=[("run", f"gguf_moe_sum_row_scale<{args}>")],
    )


@debug_kernel_api
def gguf_row_scale(y: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """[rows, n]: ``y[:, :n] * scale`` for a contiguous bf16 / fp16 ``y`` [rows, >= n] and
    fp32 ``scale`` [n], rounded once to ``y``'s dtype. In place where ``y`` has n columns."""
    n = scale.shape[0]
    out = y if y.shape[1] == n else y.new_empty((y.shape[0], n))
    _jit_gguf_row_scale_module(y.dtype).dense(y, scale, out)
    return out


@debug_kernel_api
def gguf_moe_swiglu_row_scale(
    y: torch.Tensor,
    ids: torch.Tensor,
    scale: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """[routes, n]: ``silu(gate * s_gate) * (up * s_up)`` of ``y`` [routes, 2 n] (gate || up)
    with ``scale`` fp32 [experts, 2 n] at each route's expert ([1, 2 n]: the same for
    every expert), ``ids`` int32 [tokens, top_k]. A route with a negative id gets zeros."""
    if out is None:
        out = y.new_empty((y.shape[0], y.shape[1] // 2))
    _jit_gguf_row_scale_module(y.dtype).swiglu(y, ids, scale, out)
    return out


@debug_kernel_api
def gguf_moe_sum_row_scale(
    y: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    scale: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """[tokens, n]: the sum over a token's routes of ``weight * scale[expert] * y[route]``
    for ``y`` [tokens * top_k, n], ``ids`` int32 and ``weights`` fp32 [tokens, top_k] and
    ``scale`` fp32 [experts, n] ([1, n]: the same for every expert). The row of a route
    with a negative id is not read."""
    if out is None:
        out = y.new_empty((ids.shape[0], y.shape[1]))
    _jit_gguf_moe_sum_row_scale_module(y.dtype, ids.shape[1]).run(
        y, ids, weights, scale, out
    )
    return out
