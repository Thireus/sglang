"""The launches between and behind a GGUF MoE layer's vector projections, folded.

A decode batch of an all-GGUF MoE layer made eight launches: a zero fill and a Q8_1
quantisation in front of each projection, the two projections, SiLU-and-multiply, the
route weights and the sum over top-k. With these two ops it makes four, with the same
output bits:

* ``gguf_moe_swiglu_q8``: SiLU-and-multiply of the gate/up output, written as the Q8_1
  rows the down projection reads (``silu_and_mul`` and the quantisation of
  ``gguf_moe_a8_vec`` in one launch);
* ``gguf_moe_vec_down_sum``: the down projection with the route weights and the sum over
  top-k (``gguf_moe_a8_vec`` and ``gguf_moe_cold_sum``): a warp a route of the token, no
  [routes, hidden] output in between.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.kernels.ops.moe.gguf_moe_cold_sum import gguf_moe_cold_sum_serves
from sglang.kernels.ops.moe.gguf_moe_vec import (
    GGUF_MOE_VEC_IK_TYPES,
    GGUF_VEC_GGML_TYPES,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

GGUF_MOE_VEC_DOWN_SUM_TYPES = frozenset({*GGUF_VEC_GGML_TYPES, *GGUF_MOE_VEC_IK_TYPES})
GGUF_MOE_VEC_DOWN_SUM_ROWS = (1, 2, 4, 8)
# Rows of an expert a warp takes: more for the IQ1 types, which are bound by their
# unpacking and read the activations of a block once for the rows (moe_vec_iq1.cuh).
GGUF_MOE_VEC_DOWN_SUM_DEFAULT_ROWS = 2
_DOWN_SUM_ROWS_BY_TYPE = {19: 4, 29: 4, 219: 4, 229: 8}


def _vector_flags() -> list:
    """The flags of the vector kernels' builds (gguf_moe_vec.py), whose quantisation and
    dot products these launches repeat."""
    return ["--use_fast_math"] if current_arch().is_sm(9, 0) else []


def _q8_1_words(columns: int) -> int:
    """int32 words of a row of ``columns`` values in the vector kernels' Q8_1 layout."""
    return (columns + 511) // 512 * 512 // 32 * 9


@cache_once
def _jit_gguf_moe_swiglu_q8_module(dtype: torch.dtype) -> Module:
    if dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"gguf_moe_swiglu_q8 does not serve dtype {dtype}")
    args = make_cpp_args(dtype, is_arch_support_pdl())
    return load_jit(
        "gguf_moe_swiglu_q8",
        *args,
        cuda_files=["moe/gguf_moe_swiglu_q8.cuh"],
        cuda_wrappers=[("run", f"gguf_moe_swiglu_q8<{args}>")],
        extra_cuda_cflags=_vector_flags(),
    )


@cache_once
def _load_gguf_moe_vec_down_sum_module(
    dtype: torch.dtype, quant_type: int, rows: int, top_k: int
) -> Module:
    if quant_type not in GGUF_MOE_VEC_DOWN_SUM_TYPES:
        raise ValueError(f"Unsupported GGUF vector quantization type: {quant_type}")
    if not gguf_moe_cold_sum_serves(dtype, top_k):
        raise ValueError(
            f"gguf_moe_vec_down_sum does not serve dtype {dtype} with top-k {top_k}"
        )
    if rows not in GGUF_MOE_VEC_DOWN_SUM_ROWS:
        raise ValueError(f"{GGUF_MOE_VEC_DOWN_SUM_ROWS} rows a warp, got {rows}")
    args = make_cpp_args(dtype, quant_type, rows, top_k)
    return load_jit(
        "gguf_moe_vec_down_sum",
        *args,
        cuda_files=["moe/gguf_moe_vec_down_sum.cuh"],
        cuda_wrappers=[("run", f"gguf_moe_vec_down_sum<{args}>")],
        extra_cuda_cflags=_vector_flags(),
    )


def _down_sum_rows(quant_type: int) -> int:
    return _DOWN_SUM_ROWS_BY_TYPE.get(
        int(quant_type), GGUF_MOE_VEC_DOWN_SUM_DEFAULT_ROWS
    )


def _jit_gguf_moe_vec_down_sum_module(
    dtype: torch.dtype, quant_type: int, top_k: int, rows: int | None = None
) -> Module:
    if rows is None:
        rows = _down_sum_rows(quant_type)
    # one cached module whatever the spelling of the default
    return _load_gguf_moe_vec_down_sum_module(
        dtype, int(quant_type), int(rows), int(top_k)
    )


def gguf_moe_decode_serves(
    dtype: torch.dtype, w2_type: int, top_k: int, gate_up: int, hidden: int
) -> bool:
    """Whether the two ops take a layer's vector path: bf16 or fp16, a top-k of the
    one-launch sum (whose value they keep), a down type of the vector kernel, ``gate_up``
    rows of w13 in whole Q8_1 blocks and ``hidden`` in whole groups of rows."""
    return (
        gguf_moe_cold_sum_serves(dtype, top_k)
        and int(w2_type) in GGUF_MOE_VEC_DOWN_SUM_TYPES
        and gate_up % 64 == 0
        and hidden % _down_sum_rows(w2_type) == 0
    )


def gguf_moe_decode_prepare(dtype: torch.dtype, w2_type: int, top_k: int) -> None:
    """Build (or load from the JIT cache) the two ops' modules of a layer."""
    _jit_gguf_moe_swiglu_q8_module(dtype)
    _jit_gguf_moe_vec_down_sum_module(dtype, w2_type, top_k)


@debug_kernel_api
def gguf_moe_swiglu_q8(input: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """int32 [rows, padded M / 32 * 9]: the Q8_1 rows the GGUF vector kernels make of
    ``silu_and_mul(input)`` for ``input`` [rows, 2 * M] (gate then up). ``ids`` int32,
    contiguous, one per row (the expert ids [tokens, top_k]); the row of a negative id is
    undefined."""
    rows, columns = input.shape[0], input.shape[1] // 2
    if ids.dtype != torch.int32 or not ids.is_contiguous() or ids.numel() != rows:
        raise ValueError("gguf_moe_swiglu_q8 needs one contiguous int32 id per row")
    quantized = torch.empty(
        (rows, _q8_1_words(columns)), dtype=torch.int32, device=input.device
    )
    _jit_gguf_moe_swiglu_q8_module(input.dtype).run(input, quantized, ids.view(-1))
    return quantized


@debug_kernel_api
def gguf_moe_vec_down_sum(
    quantized: torch.Tensor,
    weight: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    type: int,
    columns: int,
    dtype: torch.dtype,
    *,
    rows: int | None = None,
    ctas: int = 0,
) -> torch.Tensor:
    """[tokens, hidden] in ``dtype``: per token the sum over its active routes of the
    route's weight times the down projection of the route's row.

    ``quantized`` int32 [tokens * top_k, padded columns / 32 * 9]: the Q8_1 rows of the
    routes' activations of ``columns`` values. ``weight`` uint8 [E, hidden, row bytes],
    packed rows of ``type`` as ``gguf_moe_a8_vec`` takes them. ``topk_ids`` int32
    [tokens, top_k], contiguous, negative = inactive; ``topk_weights`` [tokens, top_k]
    (taken as fp32). ``rows`` rows of an expert a warp (``hidden`` is a multiple of it;
    None: the type's) and ``ctas``, a bound of the grid (0: by the GPU,
    moe_vec_grid.cuh), shape the launch; the output does not depend on them."""
    if topk_weights.dtype != torch.float32 or not topk_weights.is_contiguous():
        topk_weights = topk_weights.float().contiguous()
    tokens, top_k = topk_ids.shape
    out = torch.empty((tokens, weight.shape[1]), dtype=dtype, device=weight.device)
    _jit_gguf_moe_vec_down_sum_module(dtype, type, top_k, rows).run(
        quantized, weight, topk_ids, topk_weights, out, int(columns), int(ctas)
    )
    return out
