# SPDX-License-Identifier: Apache-2.0
#
# Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq),
# Apache-2.0 / CC-BY-4.0, Copyright 2026 Morrowmake.
"""The launches around the projections of a MoE layer whose cold experts are in any number of
FITQ's codes (``model_loader/fitq_matrix.py``), a group a code.

``fitq_moe.py``'s activation and sum launches for a list of groups: ``CodeGroups`` has the
layer's packed matrices, and every launch here takes it whole. They read a matrix's signs
only, so a module serves any codes and depends on the NUMBER of groups alone. The rotated
rows, the Q8_1 rows of the other experts and the sums are bit for bit those of
``fitq_moe.py`` where that serves the layer. The projections: ``fitq_codes_vec.py``,
``fitq_codes_mmq.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional, Sequence, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.kernels.ops.moe.fitq_moe import RotatedRows, _limit, _q8_rows, _rows

if TYPE_CHECKING:
    from tvm_ffi.module import Module


class CodeGroups(NamedTuple):
    """The cold experts of a layer in FITQ's codes: a gate/up tensor uint8 [experts, 2 *
    dim, row bytes] and a down tensor [experts, hidden, row bytes] a code of ``types``,
    ``first`` the slot of each group's first expert (ascending), ``block13`` the columns the
    input rotation of every gate and up matrix ties together, ``blocks2`` those of each
    group's down matrices."""

    w13: Sequence[torch.Tensor]
    w2: Sequence[torch.Tensor]
    types: Tuple[int, ...]
    first: Tuple[int, ...]
    block13: int
    blocks2: Tuple[int, ...]

    @property
    def dim(self) -> int:
        return self.w13[0].shape[1] // 2

    @property
    def hidden(self) -> int:
        return self.w2[0].shape[1]

    def args(self) -> tuple:
        return (*self.w13, *self.w2, *self.types, *self.first, *self.blocks2)


@cache_once
def _jit_fitq_codes_act_module(groups: int) -> Module:
    args = make_cpp_args(*range(groups))
    return load_jit(
        "fitq_codes_act",
        groups,
        cuda_files=["moe/fitq_codes_act.cuh"],
        cuda_wrappers=[
            (name, f"FitqCodesAct<{args}>::{name}")
            for name in ("input_rows", "swiglu_routes", "swiglu_rows")
        ],
        # silu_and_mul_clamp's flags: the SwiGLU must round alike
        extra_cuda_cflags=["-use_fast_math"],
    )


@cache_once
def _jit_fitq_codes_sum_module(top_k: int, groups: int) -> Module:
    args = make_cpp_args(top_k, *range(groups))
    return load_jit(
        "fitq_codes_sum",
        top_k,
        groups,
        cuda_files=["moe/fitq_codes_sum.cuh"],
        cuda_wrappers=[
            (name, f"FitqCodesSum<{args}>::{name}") for name in ("fold", "rows")
        ],
    )


@debug_kernel_api
def fitq_codes_input_rows(
    input: torch.Tensor,
    groups: CodeGroups,
    with_q8: bool = False,
    *,
    ids: Optional[torch.Tensor] = None,
) -> Tuple[RotatedRows, Optional[torch.Tensor]]:
    """``fitq_moe_input_rows``: (rotated rows, Q8_1 rows or None) of ``input`` bf16 [tokens,
    hidden], which every code's gate/up projection shares."""
    tokens, k = input.shape
    out = _rows(tokens, k, input.device)
    quantized = _q8_rows(tokens, k, input.device) if with_q8 else None
    _jit_fitq_codes_act_module(len(groups.types)).input_rows(
        *groups.args(),
        input,
        *out,
        quantized if with_q8 else out.sum,
        out.sum if ids is None else ids,
        int(groups.dim),
        int(groups.block13),
        int(ids is not None),
        int(with_q8),
    )
    return out, quantized


@debug_kernel_api
def fitq_codes_swiglu_routes(
    rotated: torch.Tensor,
    ids: torch.Tensor,
    groups: CodeGroups,
    swiglu_limit: Optional[float],
    others: Optional[torch.Tensor] = None,
) -> Tuple[RotatedRows, Optional[torch.Tensor]]:
    """``fitq_moe_swiglu_routes``: the down projection's input after a vector launch."""
    routes, dim = rotated.shape[0], rotated.shape[1] // 2
    out = _rows(routes, dim, rotated.device)
    with_q8 = others is not None
    quantized = _q8_rows(routes, dim, rotated.device) if with_q8 else None
    _jit_fitq_codes_act_module(len(groups.types)).swiglu_routes(
        *groups.args(),
        rotated,
        # any bf16 tensor where there are no other rows
        others if with_q8 else rotated.new_empty((1,), dtype=torch.bfloat16),
        ids,
        *out,
        quantized if with_q8 else out.sum,
        int(groups.hidden),
        _limit(swiglu_limit),
        int(with_q8),
    )
    return out, quantized


@debug_kernel_api
def fitq_codes_swiglu_rows(
    h: torch.Tensor,
    ids: torch.Tensor,
    groups: CodeGroups,
    swiglu_limit: Optional[float],
    rows: Optional[torch.Tensor] = None,
) -> RotatedRows:
    """``fitq_moe_swiglu_rows``: the down projection's input after a tensor-core launch."""
    out = _rows(h.shape[0], h.shape[1] // 2, h.device)
    _jit_fitq_codes_act_module(len(groups.types)).swiglu_rows(
        *groups.args(),
        h,
        ids,
        ids if rows is None else rows,
        *out,
        int(groups.hidden),
        _limit(swiglu_limit),
        int(rows is None),
    )
    return out


@debug_kernel_api
def fitq_codes_fold(
    rotated: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    groups: CodeGroups,
    out: torch.Tensor,
    others: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``fitq_moe_fold``: ``out`` [tokens, hidden] += the weighted sum over top-k."""
    if weights.dtype != torch.bfloat16:
        weights = weights.float()
    weights = weights.contiguous()
    _jit_fitq_codes_sum_module(int(ids.shape[1]), len(groups.types)).fold(
        *groups.args(),
        rotated,
        out if others is None else others,
        weights,
        ids,
        out,
        int(groups.dim),
        int(others is not None),
        int(weights.dtype == torch.float32),
    )
    return out


@debug_kernel_api
def fitq_codes_rows(
    rotated: torch.Tensor,
    ids: torch.Tensor,
    groups: CodeGroups,
    matrices: int,
    top_k: int = 6,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``fitq_moe_rows``: bf16 rows from the gate/up (``matrices`` 2) or the down (1)
    projection's rotated rows; ``out``: a buffer of its shape whose other rows are kept.
    ``top_k`` only names the module."""
    if out is None:
        out = torch.empty(rotated.shape, dtype=torch.bfloat16, device=rotated.device)
    _jit_fitq_codes_sum_module(int(top_k), len(groups.types)).rows(
        *groups.args(),
        rotated,
        ids,
        out,
        int(matrices),
        int(groups.hidden),
        int(groups.dim),
    )
    return out
