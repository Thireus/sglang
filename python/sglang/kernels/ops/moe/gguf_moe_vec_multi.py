"""GGUF MoE vector projection that serves several routes of one expert per CTA.

Same result as ``gguf_moe_a8_vec`` (the same Q8_1 activations, integer sums and float
expression per row), but the routes come grouped per expert from
``moe_align_block_size(ids, routes, E, pad_expert_ids=True)`` and a CTA reads its
weight rows once for all of its routes: the weights of an expert are read once per
block of ``routes`` routes instead of once per route.

IQ2_S has a kernel of its own (the weight block is unpacked once, then multiplied
with each route's activations), and so have ik_llama.cpp's trellis types (IQ1_KT to
IQ4_KT, one kernel for the four, up to 4 routes a block). Every other type of the
vector kernel runs one kernel template that calls the dot product of the type's
single-route kernel once per route; the template and the single-route kernel of a type
are built from one row of one table (sgl_kernel/quantization/gguf/moe_vec_types.cuh).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.kernels.ops.moe.gguf_moe_vec import (
    GGUF_MOE_VEC_IK_TYPES,
    GGUF_VEC_GGML_TYPES,
)
from sglang.kernels.ops.moe.gguf_type_headers import gguf_kernel_sources

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_IQ2_S = 22
# The types the op builds: every type of the vector kernel (gguf_moe_vec.py), ggml's
# and ik_llama.cpp's. The rows of each are compared bit for bit with
# ``gguf_moe_a8_vec``'s in test_gguf_moe_vec_multi_types.py.
GGUF_MOE_VEC_MULTI_TYPES = (*GGUF_VEC_GGML_TYPES, *GGUF_MOE_VEC_IK_TYPES)
# ik_llama.cpp's nibble trellis types IQ4_NT and IQ3_NT, compared the same way in a
# test of their own (test_gguf_nt_kernels.py): their packed rows are not a header and
# whole blocks (gguf_moe_vec.py GGUF_MOE_VEC_NT_TYPES).
GGUF_MOE_VEC_MULTI_NT_TYPES = (171, 172)
GGUF_MOE_VEC_MULTI_ROUTES = (2, 4, 8)
GGUF_MOE_VEC_MULTI_DEFAULT_ROUTES = 4
GGUF_MOE_VEC_MULTI_DEFAULT_ROWS = 8
# CTAs per group of rows; a CTA walks every lanes-th block of routes
# (SGLANG_HOTCOLD_VECM_LANES in the hot/cold layer; 8, 16 and 32 measure within 2 %).
GGUF_MOE_VEC_MULTI_DEFAULT_LANES = 16
# The types with a kernel of their own, which the op takes in place of the template:
# IQ2_S, and ik_llama.cpp's trellis types IQ2_KT (153), IQ3_KT (154), IQ4_KT (155)
# and IQ1_KT (158), which share one: the weight sub-block is unpacked once for the
# routes of a block (sgl_kernel/quantization/gguf/moe_vec_multi_kt.cuh). Their rows
# are compared bit for bit with ``gguf_moe_a8_vec``'s and the template's in
# test_gguf_moe_vec_multi_kt.py.
GGUF_MOE_VEC_MULTI_OWN_TYPES = (_IQ2_S, 153, 154, 155, 158)
# The trellis types' kernel is the default up to this block size (the header's
# kMoeVecMultiKtMaxBlock, where the measurement is: the template is the faster one for
# full blocks of 8 routes); ``generic=False`` builds it at any block size.
GGUF_MOE_VEC_MULTI_KT_MAX_ROUTES = 4


@cache_once
def _load_gguf_moe_vec_multi_module(
    dtype: torch.dtype,
    quant_type: int,
    routes: int,
    rows_per_block: int,
    prefix: bool,
    generic: bool,
) -> Module:
    args = make_cpp_args(dtype, quant_type, routes, rows_per_block, prefix)
    if not generic and quant_type == _IQ2_S:
        return load_jit(
            "gguf_moe_vec_multi",
            *args,
            cuda_files=["moe/gguf_moe_vec_multi.cuh"],
            cuda_wrappers=[("project", f"gguf_moe_vec_multi<{args}>")],
        )
    # The flags of the single-route kernel's build (gguf_moe_vec.py), whose
    # activation quantisation and dot products this module repeats.
    flags = ["--use_fast_math"] if current_arch().is_sm(9, 0) else []
    if not generic:
        # a trellis type: its kernel behind the template's host entry
        return load_jit(
            "gguf_moe_vec_multi_kt",
            *args,
            cuda_files=["moe/gguf_moe_vec_multi_gen.cuh"],
            cuda_wrappers=[("project", f"gguf_moe_vec_multi_gen<{args}, true>")],
            extra_cuda_cflags=flags,
        )
    return load_jit(
        "gguf_moe_vec_multi_gen",
        *args,
        cuda_files=gguf_kernel_sources(
            "vec", quant_type, "moe/gguf_moe_vec_multi_gen.cuh"
        ),
        cuda_wrappers=[("project", f"gguf_moe_vec_multi_gen<{args}>")],
        extra_cuda_cflags=flags,
    )


def _jit_gguf_moe_vec_multi_module(
    dtype: torch.dtype,
    quant_type: int,
    routes: int,
    rows_per_block: int,
    prefix: bool = True,
    generic: Optional[bool] = None,
) -> Module:
    """``generic``: the kernel template of every type in place of the type's own
    kernel (None: the own kernel where there is one, the types of
    GGUF_MOE_VEC_MULTI_OWN_TYPES, a trellis type's up to
    GGUF_MOE_VEC_MULTI_KT_MAX_ROUTES routes a block)."""
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Unsupported GGUF input dtype: {dtype}")
    if (
        quant_type not in GGUF_MOE_VEC_MULTI_TYPES
        and quant_type not in GGUF_MOE_VEC_MULTI_OWN_TYPES
        and quant_type not in GGUF_MOE_VEC_MULTI_NT_TYPES
    ):
        raise ValueError(
            f"Unsupported GGUF multi-route vector quantization type: {quant_type}"
        )
    if routes not in GGUF_MOE_VEC_MULTI_ROUTES:
        raise ValueError(f"Unsupported GGUF multi-route block size: {routes}")
    if not 1 <= rows_per_block <= 32:
        raise ValueError(f"rows per CTA must be 1..32, got {rows_per_block}")
    if generic is None:
        generic = quant_type not in GGUF_MOE_VEC_MULTI_OWN_TYPES or (
            quant_type != _IQ2_S and routes > GGUF_MOE_VEC_MULTI_KT_MAX_ROUTES
        )
    elif not generic and quant_type not in GGUF_MOE_VEC_MULTI_OWN_TYPES:
        raise ValueError(f"GGUF type {quant_type} has no multi-route kernel of its own")
    # one cached module whatever the spelling of the defaults
    return _load_gguf_moe_vec_multi_module(
        dtype,
        int(quant_type),
        int(routes),
        int(rows_per_block),
        bool(prefix),
        bool(generic),
    )


@debug_kernel_api
def gguf_moe_vec_multi(
    input: torch.Tensor,
    weight: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    type: int,
    row: int,
    top_k: int,
    tokens: int,
    routes: int = GGUF_MOE_VEC_MULTI_DEFAULT_ROUTES,
    rows_per_block: int = GGUF_MOE_VEC_MULTI_DEFAULT_ROWS,
    lanes: int = GGUF_MOE_VEC_MULTI_DEFAULT_LANES,
    zero_init: bool = True,
    prefix: bool = True,
    quantized_input: Optional[torch.Tensor] = None,
    *,
    expert_range: Optional[Tuple[int, int]] = None,
    out: Optional[torch.Tensor] = None,
    generic: Optional[bool] = None,
) -> torch.Tensor:
    """Project aligned routes through packed experts; inactive routes stay zero.

    ``input`` is [tokens, K] (gate/up) or [tokens * top_k, K] with top_k=1 (down);
    ``weight`` uint8 [E, row, row_bytes], row_bytes being ggml_row_size (a row
    header and whole blocks, as ``gguf_moe_a8_vec`` takes them). The routing tensors
    come from
    ``moe_align_block_size(ids, routes, E, pad_expert_ids=True)``; negative ids, padding
    and blocks past ``num_tokens_post_padded`` are skipped on the device, so the call is
    CUDA-graph safe. The grid is (row / rows_per_block, lanes) whatever the batch: a CTA
    walks every ``lanes``-th block. ``prefix=False`` tests every route inside the loops
    instead of running the code built for the block's route count (for measurements).
    Returns [tokens * top_k, row] in the input dtype. The
    kernel writes the rows of the active routes only: ``zero_init=False`` skips the zero
    fill for a caller that never reads another row (those rows are then undefined).
    ``quantized_input`` int32 [tokens, padded K / 32 * 9]: the Q8_1 blocks of ``input``
    when the caller already has them for every row a route reads
    (``gguf_moe_cold_swiglu_q8``); the op then makes one launch instead of two and
    takes only the shape and dtype of ``input``.

    ``expert_range`` (lo, hi): ``weight`` holds the experts lo to hi - 1 of the
    routing, [hi - lo, row, row_bytes]; a block of another expert is skipped and its
    routes' rows are not written (a layer whose experts sit in several weight tensors
    makes one call per tensor on the same routing). None: (0, E).
    ``out`` [tokens * top_k, row]: the rows are written into it and it is returned;
    it is neither allocated nor zero-filled here. ``generic``: see the module builder.
    """
    if out is None:
        alloc = torch.zeros if zero_init else torch.empty
        out = alloc((tokens * top_k, row), dtype=input.dtype, device=input.device)
    padded = (input.shape[1] + 511) // 512 * 512
    prequantized = quantized_input is not None
    if not prequantized:
        quantized_input = torch.empty(
            (tokens, padded // 32 * 9), dtype=torch.int32, device=input.device
        )
    lo, hi = (0, weight.shape[0]) if expert_range is None else expert_range
    _jit_gguf_moe_vec_multi_module(
        input.dtype, int(type), int(routes), int(rows_per_block), bool(prefix), generic
    ).project(
        input,
        weight,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        out,
        quantized_input,
        top_k,
        row,
        tokens,
        int(lanes),
        int(prequantized),
        int(lo),
        int(hi),
    )
    return out
