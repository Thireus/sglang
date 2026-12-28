# SPDX-License-Identifier: Apache-2.0
#
# Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq),
# Apache-2.0 / CC-BY-4.0, Copyright 2026 Morrowmake.
"""Launches for a MoE layer's experts in FITQ's 2-bit code (model_loader/fitq.py).

A projection is: the activations with the matrix's in signs, rotated, in 8 bits with one
scale a vector (``RotatedRows``); exact integer sums; the rows centred, scaled and rotated
back. ``weight`` is uint8 [experts, matrices * N, K / 4 + 8], ``matrices`` = 2 for the
gate/up tensor (every one of its matrices has the same in signs) and 1 for the down
tensor; ``lo`` is the expert (the cold slot) its first one stands for, and the routes of
the experts outside [lo, lo + experts) are left alone.

* ``fitq_moe_input_rows``, ``fitq_moe_swiglu_routes``, ``fitq_moe_swiglu_rows``: the
  activations of the gate/up and of the down projection.
* ``fitq_moe_vec``, ``fitq_moe_vec_multi``: the vector projections, one route or several a
  block of threads. Their rows stay rotated, in fp32: the next launch rotates them back.
* ``fitq_moe_mmq``: the tensor-core projection, 16, 32 or 64 routes a block; bf16 rows.
  ``fitq_moe_staged``: the same with the layer's experts of ggml types in the launch.
* ``fitq_moe_fold``, ``fitq_moe_rows``: the weighted sum over top-k and the plain rows from
  the vector projections' rows.

The vector launches take the layer's experts of ggml types with them (``others``: the
types of gguf_moe_vec_fused.py, one tensor a type), and the activation and sum launches
do those experts' part too: a layer of several types makes one launch a step. The rows of
a route are bit for bit the same on every path: the 2-bit code's whichever launch makes
them, the other types' those of gguf_moe_vec_fused.py.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple, Optional, Sequence, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.kernels.ops.moe.gguf_moe_mmq_staged import (
    GGUF_MOE_MMQ_STAGED_BLOCKS,
    GGUF_MOE_MMQ_STAGED_FUSED_TYPES,
    GGUF_MOE_MMQ_STAGED_NT_TYPES,
)
from sglang.kernels.ops.moe.gguf_moe_vec_fused import (
    GGUF_MOE_VEC_FUSED_NT_TYPES,
    GGUF_MOE_VEC_FUSED_TYPES,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

FITQ_MOE_MMQ_BLOCKS = (16, 32, 64)
FITQ_MOE_VEC_ROUTES = (2, 4, 8)
FITQ_MOE_MAX_OTHERS = 3


class RotatedRows(NamedTuple):
    """Rotated 8-bit activations: ``values`` uint8 [rows, K] (+ 128), ``scale`` fp32
    [rows], ``sum`` int32 [rows] (of the signed values)."""

    values: torch.Tensor
    scale: torch.Tensor
    sum: torch.Tensor


class OtherExperts(NamedTuple):
    """The experts of ggml types in a launch: ``weights`` one packed tensor a type of
    ``types``, ``first`` the slot of each tensor's first expert (ascending; between two
    tensors only the 2-bit code's experts), ``rows`` their input: its Q8_1 rows in a
    vector launch, the bf16 rows themselves in the staged one."""

    weights: Sequence[torch.Tensor]
    types: Tuple[int, ...]
    first: Sequence[int]
    rows: torch.Tensor


def fitq_moe_serves_others(types: Sequence[int]) -> bool:
    """Whether the vector launches take experts of these ggml types with them."""
    return (
        len(types) <= FITQ_MOE_MAX_OTHERS
        and set(types) <= GGUF_MOE_VEC_FUSED_TYPES | GGUF_MOE_VEC_FUSED_NT_TYPES
    )


def fitq_moe_staged_serves_others(types: Sequence[int], wide: int, rows: int) -> bool:
    """The same for the staged tensor-core launch, at ``wide`` routes a block and
    ``rows`` output rows an expert."""
    return (
        1 <= len(types) <= FITQ_MOE_MAX_OTHERS
        and wide in GGUF_MOE_MMQ_STAGED_BLOCKS
        and rows % 256 == 0
        and set(types)
        <= GGUF_MOE_MMQ_STAGED_FUSED_TYPES | set(GGUF_MOE_MMQ_STAGED_NT_TYPES)
    )


@cache_once
def _jit_fitq_moe_act_module() -> Module:
    return load_jit(
        "fitq_moe_act",
        cuda_files=["moe/fitq_moe_act.cuh"],
        cuda_wrappers=[
            ("input_rows", "FitqMoeAct::input_rows"),
            ("swiglu_routes", "FitqMoeAct::swiglu_routes"),
            ("swiglu_rows", "FitqMoeAct::swiglu_rows"),
        ],
        # silu_and_mul_clamp's flags: the SwiGLU must round alike
        extra_cuda_cflags=["-use_fast_math"],
    )


@cache_once
def _load_fitq_moe_vec_module(routes: int, types: Tuple[int, ...]) -> Module:
    args = make_cpp_args(*([routes] if routes else []), *types)
    entry = "FitqMoeVecMulti" if routes else "FitqMoeVec"
    return load_jit(
        "fitq_moe_vec_multi" if routes else "fitq_moe_vec",
        *args,
        cuda_files=["moe/fitq_moe_vec.cuh"],
        cuda_wrappers=[("project", f"{entry}<{args}>::run")],
    )


def _jit_fitq_moe_vec_module(routes: int = 0, types: Sequence[int] = ()) -> Module:
    """The vector module beside tensors of ``types``; ``routes``: 2, 4 or 8 a block, or 0,
    one route a block."""
    types = tuple(int(t) for t in types)
    if routes not in (0,) + FITQ_MOE_VEC_ROUTES:
        raise ValueError(f"unsupported FITQ multi-route block size: {routes}")
    if not fitq_moe_serves_others(types):
        raise ValueError(
            f"a FITQ vector launch takes up to {FITQ_MOE_MAX_OTHERS} tensors of the "
            f"types {sorted(GGUF_MOE_VEC_FUSED_TYPES | GGUF_MOE_VEC_FUSED_NT_TYPES)} "
            f"with it, got {types}"
        )
    return _load_fitq_moe_vec_module(int(routes), types)


@cache_once
def _jit_fitq_moe_mmq_module(wide: int) -> Module:
    if wide not in FITQ_MOE_MMQ_BLOCKS:
        raise ValueError(f"unsupported FITQ tensor-core block size: {wide}")
    args = make_cpp_args(wide)
    return load_jit(
        "fitq_moe_mmq",
        *args,
        cuda_files=["moe/fitq_moe_mmq.cuh"],
        cuda_wrappers=[("project", f"fitq_moe_mmq<{args}>")],
    )


@cache_once
def _load_fitq_moe_staged_module(wide: int, types: Tuple[int, ...]) -> Module:
    args = make_cpp_args(wide, *types)
    return load_jit(
        "fitq_moe_staged",
        *args,
        cuda_files=["moe/fitq_moe_staged.cuh"],
        cuda_wrappers=[("project", f"FitqMoeStaged<{args}>::run")],
    )


def _jit_fitq_moe_staged_module(wide: int, types: Sequence[int]) -> Module:
    """The staged module beside tensors of ``types``, in the tensors' order."""
    types = tuple(int(t) for t in types)
    if not fitq_moe_staged_serves_others(types, int(wide), 256):
        raise ValueError(
            f"a FITQ staged launch takes 1 to {FITQ_MOE_MAX_OTHERS} tensors of the types "
            f"{sorted(GGUF_MOE_MMQ_STAGED_FUSED_TYPES | set(GGUF_MOE_MMQ_STAGED_NT_TYPES))} "
            f"with it at {GGUF_MOE_MMQ_STAGED_BLOCKS} routes a block, got {types} at {wide}"
        )
    return _load_fitq_moe_staged_module(int(wide), types)


@cache_once
def _jit_fitq_moe_sum_module(top_k: int) -> Module:
    args = make_cpp_args(top_k)
    return load_jit(
        "fitq_moe_sum",
        *args,
        cuda_files=["moe/fitq_moe_sum.cuh"],
        cuda_wrappers=[
            ("fold", f"FitqMoeSum<{args}>::fold"),
            ("rows", f"FitqMoeSum<{args}>::rows"),
        ],
    )


def _rows(rows: int, k: int, device) -> RotatedRows:
    return RotatedRows(
        torch.empty((rows, k), dtype=torch.uint8, device=device),
        torch.empty((rows,), dtype=torch.float32, device=device),
        torch.empty((rows,), dtype=torch.int32, device=device),
    )


def _q8_rows(rows: int, k: int, device) -> torch.Tensor:
    return torch.empty(
        (rows, (k + 511) // 512 * 512 // 32 * 9), dtype=torch.int32, device=device
    )


def _limit(swiglu_limit: Optional[float]) -> float:
    return math.inf if swiglu_limit is None else float(swiglu_limit)


@debug_kernel_api
def fitq_moe_input_rows(
    input: torch.Tensor,
    weight: torch.Tensor,
    matrices: int = 2,
    with_q8: bool = False,
    *,
    ids: Optional[torch.Tensor] = None,
    lo: int = 0,
) -> Tuple[RotatedRows, Optional[torch.Tensor]]:
    """(rotated rows, Q8_1 rows or None) of ``input`` bf16 [tokens, K], one launch. The in
    signs are those of the first matrix of ``weight``; the Q8_1 rows (``with_q8``) are
    ``gguf_moe_a8_vec_quantize``'s. ``ids`` int32 [tokens, top_k], the cold routes: only
    the rows a route of these experts (from ``lo`` on) reads are rotated, only those
    another cold route reads are quantised; the others are undefined."""
    tokens, k = input.shape
    out = _rows(tokens, k, input.device)
    quantized = _q8_rows(tokens, k, input.device) if with_q8 else None
    _jit_fitq_moe_act_module().input_rows(
        input,
        weight,
        *out,
        quantized if with_q8 else out.sum,
        out.sum if ids is None else ids,
        int(matrices),
        int(lo),
        int(ids is not None),
        int(with_q8),
    )
    return out, quantized


@debug_kernel_api
def fitq_moe_swiglu_routes(
    rotated: torch.Tensor,
    ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    lo: int,
    swiglu_limit: Optional[float],
    others: Optional[torch.Tensor] = None,
) -> Tuple[RotatedRows, Optional[torch.Tensor]]:
    """The down projection's input after a vector gate/up launch, one row a cold route of
    ``ids`` int32 [routes]: from ``rotated`` fp32 [routes, 2 * dim] for the routes of the
    2-bit code's experts; and, with ``others`` (bf16 [routes, 2 * dim], the other cold
    routes' rows), the Q8_1 rows ``gguf_moe_cold_swiglu_q8`` makes of them."""
    routes, dim = rotated.shape[0], rotated.shape[1] // 2
    out = _rows(routes, dim, rotated.device)
    with_q8 = others is not None
    quantized = _q8_rows(routes, dim, rotated.device) if with_q8 else None
    _jit_fitq_moe_act_module().swiglu_routes(
        rotated,
        others if with_q8 else rotated,
        ids,
        w13,
        w2,
        *out,
        quantized if with_q8 else out.sum,
        int(lo),
        _limit(swiglu_limit),
        int(with_q8),
    )
    return out, quantized


@debug_kernel_api
def fitq_moe_swiglu_rows(
    h: torch.Tensor,
    ids: torch.Tensor,
    w2: torch.Tensor,
    lo: int,
    swiglu_limit: Optional[float],
    rows: Optional[torch.Tensor] = None,
) -> RotatedRows:
    """The down projection's input after a tensor-core gate/up launch: route r's row is row
    ``rows[r]`` of ``h`` bf16 [bound, 2 * dim] and of the result (``rows`` None: row r)."""
    out = _rows(h.shape[0], h.shape[1] // 2, h.device)
    _jit_fitq_moe_act_module().swiglu_rows(
        h,
        ids,
        ids if rows is None else rows,
        w2,
        *out,
        int(lo),
        _limit(swiglu_limit),
        int(rows is None),
    )
    return out


def _vec_shape(k: int) -> Tuple[int, int]:
    """(warps a pair of tile rows, warps a block) of the vector launches for ``k``
    columns: K / 256 steps shared by the warps of a pair. The pairs of a block divide the
    four pairs of a row block, so a block of one warp a pair has four warps."""
    steps = k // 256
    if steps % 3 == 0:
        return 3, 6
    split = 4 if steps % 4 == 0 else 2 if steps % 2 == 0 else 1
    return split, 8 if split > 1 else 4


def _other_args(others: Optional[OtherExperts], rows, routes, device, out):
    if others is None or not others.types:
        return (), (), None, None
    if out is None:
        out = torch.empty((routes, rows), dtype=torch.bfloat16, device=device)
    return tuple(others.weights), tuple(int(v) for v in others.first), out, others


@debug_kernel_api
def fitq_moe_vec(
    act: RotatedRows,
    weight: torch.Tensor,
    ids: torch.Tensor,
    top_k: int,
    matrices: int,
    lo: int = 0,
    others: Optional[OtherExperts] = None,
    *,
    shape: Optional[Tuple[int, int]] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """(rotated fp32 [routes, rows], bf16 [routes, rows] of ``others`` or None): the
    vector projection, one route a block of threads. ``ids`` int32 [tokens * top_k];
    route s reads activation row s / top_k. The rows of the other routes are undefined."""
    tokens, k = act.values.shape
    routes, rows = tokens * top_k, weight.shape[1]
    rotated = torch.empty((routes, rows), dtype=torch.float32, device=weight.device)
    weights, first, out, live = _other_args(others, rows, routes, weight.device, None)
    split, warps = shape or _vec_shape(k)
    _jit_fitq_moe_vec_module(0, others.types if live else ()).project(
        weight,
        *act,
        rotated,
        *weights,
        *first,
        others.rows if live else ids,
        out if live else rotated,
        ids,
        int(matrices),
        int(lo),
        tokens,
        int(top_k),
        int(split),
        int(warps),
    )
    return rotated, out


@debug_kernel_api
def fitq_moe_vec_multi(
    act: RotatedRows,
    weight: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_post_padded: torch.Tensor,
    top_k: int,
    matrices: int,
    lo: int = 0,
    others: Optional[OtherExperts] = None,
    *,
    routes_a_block: int = 4,
    lanes: int = 16,
    shape: Optional[Tuple[int, int]] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """``fitq_moe_vec`` with the routes of an expert grouped in blocks
    (``moe_align_block_size(ids, routes_a_block, experts, pad_expert_ids=True)``)."""
    tokens, k = act.values.shape
    routes, rows = tokens * top_k, weight.shape[1]
    rotated = torch.empty((routes, rows), dtype=torch.float32, device=weight.device)
    weights, first, out, live = _other_args(others, rows, routes, weight.device, None)
    split, warps = shape or _vec_shape(k)
    _jit_fitq_moe_vec_module(routes_a_block, others.types if live else ()).project(
        weight,
        *act,
        rotated,
        *weights,
        *first,
        others.rows if live else sorted_ids,
        out if live else rotated,
        sorted_ids,
        expert_ids,
        num_post_padded,
        int(matrices),
        int(lo),
        tokens,
        int(top_k),
        int(lanes),
        int(split),
        int(warps),
    )
    return rotated, out


@debug_kernel_api
def fitq_moe_mmq(
    act: RotatedRows,
    weight: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_post_padded: torch.Tensor,
    top_k: int,
    matrices: int,
    wide: int,
    lo: int = 0,
    sorted_rows: Optional[torch.Tensor] = None,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """bf16 [rows out, rows]: the tensor-core projection with ``wide`` routes of an expert
    a block. A sorted column's row goes to row ``sorted_rows[c]`` of the output, or to its
    route's row without it; ``out``: the caller's buffer (else a new one of a row a route,
    not filled). Only the rows of these experts' routes are written."""
    if out is None:
        routes = act.values.shape[0] * top_k
        out = torch.empty(
            (routes, weight.shape[1]), dtype=torch.bfloat16, device=weight.device
        )
    _jit_fitq_moe_mmq_module(int(wide)).project(
        weight,
        *act,
        sorted_ids,
        sorted_ids if sorted_rows is None else sorted_rows,
        expert_ids,
        num_post_padded,
        out,
        int(matrices),
        int(lo),
        int(top_k),
        int(sorted_rows is not None),
    )
    return out


@debug_kernel_api
def fitq_moe_staged(
    act: RotatedRows,
    weight: torch.Tensor,
    others: OtherExperts,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_post_padded: torch.Tensor,
    top_k: int,
    matrices: int,
    wide: int,
    lo: int = 0,
    sorted_rows: Optional[torch.Tensor] = None,
    row_count: Optional[torch.Tensor] = None,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``fitq_moe_mmq`` with the experts of ``others`` in the same launch: their routes'
    rows are ``gguf_moe_mmq_staged_fused``'s, in the same output. ``row_count`` int32 [1]:
    only the first ``row_count[0]`` rows of ``others.rows`` hold activations."""
    tokens, k = act.values.shape
    if out is None:
        out = torch.empty(
            (tokens * top_k, weight.shape[1]),
            dtype=torch.bfloat16,
            device=weight.device,
        )
    quantized = torch.empty(
        (k // 128, tokens, 36), dtype=torch.int32, device=weight.device
    )
    _jit_fitq_moe_staged_module(int(wide), others.types).project(
        weight,
        *act,
        *others.weights,
        *[int(v) for v in others.first],
        others.rows,
        quantized,
        num_post_padded if row_count is None else row_count,
        sorted_ids,
        sorted_ids if sorted_rows is None else sorted_rows,
        expert_ids,
        num_post_padded,
        out,
        int(matrices),
        int(lo),
        int(top_k),
        int(sorted_rows is not None),
        int(row_count is not None),
    )
    return out


@debug_kernel_api
def fitq_moe_fold(
    rotated: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    w2: torch.Tensor,
    lo: int,
    out: torch.Tensor,
    others: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``out`` [tokens, hidden] += the sum over top-k of ``weights`` [tokens, top_k] (bf16,
    or taken as fp32) times the rows of the cold routes of ``ids`` int32 [tokens, top_k]: ``rotated`` for the
    2-bit code's experts, ``others`` (bf16 [routes, hidden]) for the rest. The rounding and
    the order of ``gguf_moe_cold_sum`` (dense, folded into ``out``)."""
    if weights.dtype != torch.bfloat16:
        weights = weights.float()
    weights = weights.contiguous()
    _jit_fitq_moe_sum_module(int(ids.shape[1])).fold(
        rotated,
        out if others is None else others,
        weights,
        ids,
        w2,
        out,
        int(lo),
        int(others is not None),
        int(weights.dtype == torch.float32),
    )
    return out


@debug_kernel_api
def fitq_moe_rows(
    rotated: torch.Tensor,
    ids: torch.Tensor,
    weight: torch.Tensor,
    matrices: int,
    lo: int = 0,
    top_k: int = 6,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """bf16 rows from a vector projection's ``rotated`` rows (``ids`` int32 [routes]);
    ``out``: a buffer of its shape whose other rows are kept. ``top_k`` only names the
    module (the one ``fitq_moe_fold`` uses)."""
    if out is None:
        out = torch.empty(rotated.shape, dtype=torch.bfloat16, device=rotated.device)
    _jit_fitq_moe_sum_module(int(top_k)).rows(
        rotated, ids, weight, out, int(matrices), int(lo)
    )
    return out
