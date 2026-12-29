# SPDX-License-Identifier: Apache-2.0
#
# Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq),
# Apache-2.0 / CC-BY-4.0, Copyright 2026 Morrowmake.
"""The tensor-core projection of a MoE layer's experts in FITQ 2.0's codes, 0.5 to 6 bits
a value (model_loader/fitq_codes.py), for prompts.

ONE launch serves a layer whose experts are in any number of these codes and of ggml
types: ``ExpertTensors`` lists its packed tensors, each of one type, in the order of
their slots. A code's experts multiply the rotated 8-bit activations of
kernels/ops/moe/fitq_moe.py (``RotatedRows``), which every code of a projection shares;
the ggml types' experts multiply the plain rows, quantised here, and their rows are bit
for bit those of ``gguf_moe_mmq_staged``. A code's rows do not depend on the block size
nor on what else is in the launch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional, Sequence, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.kernels.ops.moe.fitq_moe import RotatedRows
from sglang.kernels.ops.moe.gguf_moe_mmq_staged import (
    GGUF_MOE_MMQ_STAGED_BLOCKS,
    GGUF_MOE_MMQ_STAGED_FUSED_TYPES,
    GGUF_MOE_MMQ_STAGED_NT_TYPES,
)
from sglang.srt.model_loader.fitq_codes import FITQ_CODES

if TYPE_CHECKING:
    from tvm_ffi.module import Module

FITQ_CODES_MMQ_BLOCKS = (16, 32, 64)
FITQ_CODES_MMQ_OTHERS = GGUF_MOE_MMQ_STAGED_FUSED_TYPES | frozenset(
    GGUF_MOE_MMQ_STAGED_NT_TYPES
)


class ExpertTensors(NamedTuple):
    """The packed experts of a launch: ``weights`` uint8 [experts, matrices * N, row
    bytes], a tensor a type of ``types``; ``first``: the slot of each tensor's first
    expert, ascending. The routes of a slot in no tensor are left alone."""

    weights: Sequence[torch.Tensor]
    types: Tuple[int, ...]
    first: Sequence[int]


def fitq_codes_mmq_serves(types: Sequence[int], wide: int, rows: int) -> bool:
    """Whether one launch takes tensors of ``types`` at ``wide`` routes a block and
    ``rows`` output rows an expert: one of FITQ 2.0's codes at least."""
    others = set(types) - set(FITQ_CODES)
    return (
        len(others) < len(set(types))
        and wide in (GGUF_MOE_MMQ_STAGED_BLOCKS if others else FITQ_CODES_MMQ_BLOCKS)
        and rows % (256 if others else 128) == 0
        and others <= FITQ_CODES_MMQ_OTHERS
    )


@cache_once
def _load_fitq_codes_mmq_module(
    wide: int, halves: int, types: Tuple[int, ...]
) -> Module:
    args = make_cpp_args(wide, halves, *types)
    return load_jit(
        "fitq_codes_mmq",
        *args,
        cuda_files=["moe/fitq_codes_mmq.cuh"],
        cuda_wrappers=[("project", f"FitqCodesMmq<{args}>::run")],
    )


def _jit_fitq_codes_mmq_module(
    wide: int, types: Sequence[int], rows: int = 256
) -> Module:
    """The module of a list of ``types``, in the tensors' order; ``rows``: the output
    rows of an expert (a block takes 256 of them, or 128 where they are no multiple)."""
    types = tuple(int(t) for t in types)
    if not fitq_codes_mmq_serves(types, int(wide), int(rows)):
        raise ValueError(
            f"a FITQ tensor-core launch takes tensors of the codes {sorted(FITQ_CODES)}, "
            f"at least one, at {FITQ_CODES_MMQ_BLOCKS} routes a block, and beside them "
            f"of the types {sorted(FITQ_CODES_MMQ_OTHERS)} at "
            f"{GGUF_MOE_MMQ_STAGED_BLOCKS}; got {types} at {wide} for {rows} rows"
        )
    return _load_fitq_codes_mmq_module(int(wide), 2 if rows % 256 == 0 else 1, types)


@debug_kernel_api
def fitq_codes_mmq(
    act: RotatedRows,
    experts: ExpertTensors,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_post_padded: torch.Tensor,
    top_k: int,
    matrices: int,
    wide: int = 64,
    sorted_rows: Optional[torch.Tensor] = None,
    *,
    others: Optional[torch.Tensor] = None,
    row_count: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """bf16 [rows out, rows]: the projection with ``wide`` routes of an expert a block
    (``moe_align_block_size(ids, wide, experts, pad_expert_ids=True)``). ``others`` bf16
    [tokens, K]: the ggml types' activations; ``row_count`` int32 [1]: only its first
    ``row_count[0]`` rows hold any. A sorted column's row goes to row ``sorted_rows[c]`` of
    the output, or to its route's row without it; ``out``: the caller's buffer (else a new
    one of a row a route, not filled). Only the rows of these experts' routes are
    written."""
    weights, types, first = experts
    if not len(weights) == len(types) == len(first):
        raise ValueError(f"{len(weights)} tensors, {len(types)} types, {len(first)}")
    tokens, k = act.values.shape
    rows = weights[0].shape[1]
    with_others = not set(types) <= set(FITQ_CODES)
    if with_others and others is None:
        raise ValueError(f"the tensors of types {tuple(types)} need plain activations")
    if out is None:
        out = torch.empty(
            (tokens * top_k, rows), dtype=torch.bfloat16, device=weights[0].device
        )
    quantized = act.sum
    if with_others:
        quantized = torch.empty(
            (k // 128, tokens, 36), dtype=torch.int32, device=out.device
        )
    _jit_fitq_codes_mmq_module(int(wide), types, rows).project(
        *weights,
        *[int(v) for v in first],
        *act,
        others if with_others else act.sum,
        quantized,
        num_post_padded if row_count is None else row_count,
        sorted_ids,
        sorted_ids if sorted_rows is None else sorted_rows,
        expert_ids,
        num_post_padded,
        out,
        int(matrices),
        int(top_k),
        int(sorted_rows is not None),
        int(row_count is not None),
    )
    return out
