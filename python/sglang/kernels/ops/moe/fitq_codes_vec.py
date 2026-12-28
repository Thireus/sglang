# SPDX-License-Identifier: Apache-2.0
#
# Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq),
# Apache-2.0 / CC-BY-4.0, Copyright 2026 Morrowmake.
"""The vector projections (decode batches) of a MoE layer's experts in FITQ's codes.

``fitq_moe.py``'s ``fitq_moe_vec`` and ``fitq_moe_vec_multi`` for the fifteen codes of
``model_loader/fitq_codes.py``, 0.5 to 6 bits a value, and FITQ 1.0's 2-bit code (1020,
``fitq_moe_vec``'s bits): any list of codes, one weight tensor a code, and beside them the layer's experts of ggml types, in one launch. Every code reads
the same rotated activations (``RotatedRows``: the matrices of all of them have the same in
signs and input block), and a route's row does not depend on what else the launch serves.
The rows leave rotated, in fp32, as ``fitq_moe_vec``'s do.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional, Sequence, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.kernels.ops.moe.fitq_moe import (
    FITQ_MOE_VEC_ROUTES,
    OtherExperts,
    RotatedRows,
    _other_args,
    _vec_shape,
)
from sglang.kernels.ops.moe.gguf_moe_vec_fused import (
    GGUF_MOE_VEC_FUSED_NT_TYPES,
    GGUF_MOE_VEC_FUSED_TYPES,
)
from sglang.srt.model_loader.fitq import FITQ_2BIT
from sglang.srt.model_loader.fitq_codes import FITQ_CODES

if TYPE_CHECKING:
    from tvm_ffi.module import Module

FITQ_CODES_VEC_TYPES = frozenset(FITQ_CODES) | {FITQ_2BIT}
# Every ggml type a launch can hold beside the codes, at once.
FITQ_CODES_VEC_OTHER_TYPES = GGUF_MOE_VEC_FUSED_TYPES | GGUF_MOE_VEC_FUSED_NT_TYPES


class CodeExperts(NamedTuple):
    """The experts in FITQ's codes in a launch: ``weights`` one tensor uint8 [experts,
    matrices * N, row bytes] a code of ``types`` (``FITQ_CODES_VEC_TYPES``), ``first`` the
    slot of each tensor's first expert (ascending)."""

    weights: Sequence[torch.Tensor]
    types: Tuple[int, ...]
    first: Sequence[int]


def fitq_codes_vec_serves(types: Sequence[int], others: Sequence[int] = ()) -> bool:
    """Whether one vector launch takes experts of these codes and these ggml types. A code
    or type may come more than once: a tensor each."""
    return (
        len(types) > 0
        and set(types) <= FITQ_CODES_VEC_TYPES
        and set(others) <= FITQ_CODES_VEC_OTHER_TYPES
    )


@cache_once
def _load_fitq_codes_vec_module(
    routes: int, types: Tuple[int, ...], others: Tuple[int, ...]
) -> Module:
    lists = [f"fitq::TypeList<{', '.join(map(str, t))}>" for t in (types, others)]
    return load_jit(
        "fitq_codes_vec",
        routes,
        *types,
        *others,
        cuda_files=["moe/fitq_codes_vec.cuh"],
        cuda_wrappers=[
            ("project", f"FitqCodesVec<{routes}, {lists[0]}, {lists[1]}>::run")
        ],
    )


def _jit_fitq_codes_vec_module(
    routes: int, types: Sequence[int], others: Sequence[int] = ()
) -> Module:
    """The module of a list of codes beside a list of ggml types; ``routes``: 2, 4 or 8 a
    block, or 0, one route a block."""
    types, others = tuple(map(int, types)), tuple(map(int, others))
    if routes not in (0,) + FITQ_MOE_VEC_ROUTES:
        raise ValueError(f"unsupported FITQ multi-route block size: {routes}")
    if not fitq_codes_vec_serves(types, others):
        raise ValueError(
            f"a FITQ vector launch takes one or more codes of {sorted(FITQ_CODES_VEC_TYPES)} and "
            f"ggml types of {sorted(FITQ_CODES_VEC_OTHER_TYPES)}, got {types} and {others}"
        )
    return _load_fitq_codes_vec_module(int(routes) or 1, types, others)


def _project(act, experts, ids, blocks, top_k, matrices, others, routes, lanes, shape):
    tokens, k = act.values.shape
    count, rows = tokens * top_k, experts.weights[0].shape[1]
    device = ids.device
    rotated = torch.empty((count, rows), dtype=torch.float32, device=device)
    weights, first, out, live = _other_args(others, rows, count, device, None)
    split, warps = shape or _vec_shape(k)
    if shape is None and not routes and not live:
        # few blocks of threads, none of ggml types: of one pair of tile rows each
        warps = split
    _jit_fitq_codes_vec_module(
        routes, experts.types, others.types if live else ()
    ).project(
        *experts.weights,
        *[int(v) for v in experts.first],
        *act,
        rotated,
        *weights,
        *first,
        others.rows if live else ids,
        out if live else rotated,
        ids,
        *blocks,
        int(matrices),
        tokens,
        int(top_k),
        int(lanes),
        int(split),
        int(warps),
    )
    return rotated, out


@debug_kernel_api
def fitq_codes_vec(
    act: RotatedRows,
    experts: CodeExperts,
    ids: torch.Tensor,
    top_k: int,
    matrices: int,
    others: Optional[OtherExperts] = None,
    *,
    shape: Optional[Tuple[int, int]] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """(rotated fp32 [routes, rows], bf16 [routes, rows] of ``others`` or None), one route a
    block of threads. ``ids`` int32 [tokens * top_k]; route s reads activation row
    s / top_k. The rows of a route in neither are undefined."""
    return _project(act, experts, ids, (ids, ids), top_k, matrices, others, 0, 1, shape)


@debug_kernel_api
def fitq_codes_vec_multi(
    act: RotatedRows,
    experts: CodeExperts,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_post_padded: torch.Tensor,
    top_k: int,
    matrices: int,
    others: Optional[OtherExperts] = None,
    *,
    routes_a_block: int = 4,
    lanes: int = 16,
    shape: Optional[Tuple[int, int]] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """``fitq_codes_vec`` with the routes of an expert grouped in blocks
    (``moe_align_block_size(ids, routes_a_block, experts, pad_expert_ids=True)``)."""
    if routes_a_block not in FITQ_MOE_VEC_ROUTES:
        raise ValueError(f"unsupported FITQ multi-route block size: {routes_a_block}")
    return _project(
        act,
        experts,
        sorted_ids,
        (expert_ids, num_post_padded),
        top_k,
        matrices,
        others,
        routes_a_block,
        lanes,
        shape,
    )
