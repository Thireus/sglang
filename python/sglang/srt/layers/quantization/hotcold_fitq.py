# SPDX-License-Identifier: Apache-2.0
"""The cold call of a hot/cold layer that has experts in FITQ's 2-bit code.

``fitq_cold_moe`` is ``cold_moe`` / ``cold_moe_groups`` (quantization/hotcold.py) for a
layer whose one cold group, or one of whose cold groups, is of the type
``model_loader/fitq.py`` packs; the other groups keep their ggml types and their rows,
bit for bit. What differs is the data a step reads: the 2-bit code multiplies ROTATED
activations with one scale a vector, so it cannot take the Q8_1 rows the other types
share, and its rows have to be rotated back.

A decode batch makes the launches of a layer without it, one a step for all groups
(kernels/ops/moe/fitq_moe.py): the activations (rotated rows and Q8_1 rows), the gate/up
projection, the SwiGLU, the down projection, the weighted sum folded into the hot tier's
output. A type its launches do not take (GGUF_MOE_VEC_FUSED_TYPES and the nibble trellis
types are taken) runs on its own kernels beside them.

A prompt batch keeps the compact rows of cold_moe and makes one staged launch a
projection for all groups too; where that launch is not built for the other groups'
types, the 2-bit code runs in a launch of its own beside theirs.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Sequence, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.quantization import hotcold as hc
from sglang.srt.model_loader.fitq import FITQ_2BIT, FITQ_TYPES
from sglang.srt.model_loader.fitq_codes import FITQ_CODES

logger = logging.getLogger(__name__)

_KERNELS_LOGGED: set = set()


def is_fitq(group) -> bool:
    return group.w13_type in FITQ_TYPES


def _fused_decode(plan, rest_plans, types13, types2, collector) -> bool:
    """Whether the vector launches take the other groups with them: every group on the
    same path and block, of types the launches are built for. One answer per (plans,
    types), so a captured graph and its replay agree."""
    from sglang.kernels.ops.moe.fitq_moe import fitq_moe_serves_others

    return (
        bool(rest_plans)
        and collector is None
        and envs.SGLANG_HOTCOLD_GROUP_FUSED.get()
        and all(p == plan for p in rest_plans)
        and fitq_moe_serves_others(types13)
        and fitq_moe_serves_others(types2)
    )


def _fused_prompt(plan, rest_plans, types13, types2, width13, hidden) -> bool:
    """The same for the staged tensor-core launch."""
    from sglang.kernels.ops.moe.fitq_moe import fitq_moe_staged_serves_others

    path, block = plan
    return (
        path == "staged"
        and bool(rest_plans)
        and envs.SGLANG_HOTCOLD_GROUP_FUSED.get()
        and all(p == plan for p in rest_plans)
        and fitq_moe_staged_serves_others(types13, block, width13)
        and fitq_moe_staged_serves_others(types2, block, hidden)
    )


def _runs(groups: Sequence) -> List[List[int]]:
    """The groups' indices in runs of consecutive slots."""
    runs: List[List[int]] = []
    for i, g in enumerate(groups):
        if runs and groups[runs[-1][-1]].hi == g.lo:
            runs[-1].append(i)
        else:
            runs.append([i])
    return runs


class _Call:
    """One cold call: the 2-bit group, the other groups and what both read."""

    def __init__(self, x, groups, weights, ids, plans, swiglu_limit, aligned):
        at = next(i for i, g in enumerate(groups) if is_fitq(g))
        self.x, self.ids, self.limit = x, ids, swiglu_limit
        self.collector, self.layer_id = None, -1
        self.tokens, self.top_k = ids.shape
        self.routes = self.tokens * self.top_k
        self.flat = ids.view(-1)
        self.lo = groups[at].lo
        self.w13, self.w2 = weights[at]
        self.path, self.block = plans[at]
        self.rest = [g for i, g in enumerate(groups) if i != at]
        self.rest13 = [w for i, (w, _) in enumerate(weights) if i != at]
        self.rest2 = [w for i, (_, w) in enumerate(weights) if i != at]
        self.plans = tuple(p for i, p in enumerate(plans) if i != at)
        self.types13 = tuple(g.w13_type for g in self.rest)
        self.types2 = tuple(g.w2_type for g in self.rest)
        self.width13, self.hidden = self.w13.shape[1], self.w2.shape[1]
        num_cold = max(g.hi for g in groups)
        self.aligns = {}
        for _, block in plans:
            if block and block not in self.aligns:
                if aligned is not None and aligned[0] == block:
                    self.aligns[block] = tuple(aligned[1:])
                else:
                    self.aligns[block] = hc._mmq_align(ids, block, num_cold)
        self.lanes = hc.select_vecm_lanes(self.tokens)

    def rest_rows(self, inp, weights, types, rows, top_k, tokens):
        """The other groups' rows on their own kernels, in a buffer of a row a route."""
        if not self.rest:
            return self.x.new_empty((self.routes, rows))
        lanes = (
            None if self.lanes == envs.SGLANG_HOTCOLD_VECM_LANES.get() else self.lanes
        )
        return hc._project_groups(
            inp,
            self.rest,
            weights,
            types,
            self.plans,
            self.ids,
            self.aligns,
            rows,
            top_k,
            tokens,
            lanes,
        )

    def vec(self, act, weight, top_k, matrices, others):
        from sglang.kernels.ops.moe.fitq_moe import fitq_moe_vec, fitq_moe_vec_multi

        if self.path == "vec":
            return fitq_moe_vec(
                act, weight, self.flat, top_k, matrices, self.lo, others
            )
        return fitq_moe_vec_multi(
            act,
            weight,
            *self.aligns[self.block],
            top_k,
            matrices,
            self.lo,
            others,
            routes_a_block=self.block,
            lanes=self.lanes,
        )

    def decode(self, topk_weights, fold_into, rows_only):
        from sglang.kernels.ops.moe import fitq_moe as op

        fused = _fused_decode(
            (self.path, self.block),
            self.plans,
            self.types13,
            self.types2,
            self.collector,
        )
        first = [g.lo for g in self.rest]
        act, quantized = op.fitq_moe_input_rows(
            self.x, self.w13, with_q8=fused, ids=self.ids, lo=self.lo
        )
        others = (
            op.OtherExperts(self.rest13, self.types13, first, quantized)
            if fused
            else None
        )
        rotated, h = self.vec(act, self.w13, self.top_k, 2, others)
        if self.rest and not fused:
            h = self.rest_rows(
                self.x, self.rest13, self.types13, self.width13, self.top_k, self.tokens
            )
        if self.collector is not None:
            every = op.fitq_moe_rows(
                rotated, self.flat, self.w13, 2, self.lo, self.top_k, out=h
            )
            a = hc._clamped_swiglu(every, self.limit)
            self.collector.accumulate(self.layer_id, self.x, a, self.ids)
        act, quantized = op.fitq_moe_swiglu_routes(
            rotated,
            self.flat,
            self.w13,
            self.w2,
            self.lo,
            self.limit,
            others=h if fused else None,
        )
        if fused:
            others = op.OtherExperts(self.rest2, self.types2, first, quantized)
        rotated, y = self.vec(act, self.w2, 1, 1, others)
        if self.rest and not fused:
            y = self.rest_rows(
                hc._clamped_swiglu(h, self.limit),
                self.rest2,
                self.types2,
                self.hidden,
                1,
                self.routes,
            )
        out = fold_into
        if out is None:
            out = self.x.new_zeros((self.tokens, self.hidden))
        if (
            rows_only
            or not envs.SGLANG_HOTCOLD_DECODE_SUM_FOLD.get()
            or not hc._compact_sum_serves(self.x.dtype, self.top_k)
            or out.dtype != self.x.dtype
            or not out.is_contiguous()
        ):
            y = op.fitq_moe_rows(
                rotated, self.flat, self.w2, 1, self.lo, self.top_k, out=y
            )
            if rows_only:
                return y
            y = hc._weight_and_sum(y, topk_weights, self.ids, self.tokens, self.top_k)
            return y if fold_into is None else fold_into.add_(y)
        return op.fitq_moe_fold(
            rotated,
            topk_weights,
            self.ids,
            self.w2,
            self.lo,
            out,
            others=y if self.rest else None,
        )

    def staged_rest(self, inp, weights, types, rows, top_k, tokens, routing, out, **kw):
        """The other groups on the staged kernel, one launch a run of consecutive slots
        (``kw``: the compact rows' arguments of gguf_moe_mmq_staged)."""
        from sglang.kernels.ops.moe.gguf_moe_mmq_staged import gguf_moe_mmq_staged

        for run in _runs(self.rest):
            groups = [self.rest[i] for i in run]
            run_types = tuple(types[i] for i in run)
            plans = tuple(self.plans[i] for i in run)
            if hc.select_group_fused(plans, run_types) is not None:
                hc._mmq_staged_fused_project(
                    inp,
                    [weights[i] for i in run],
                    run_types,
                    groups[0].lo,
                    *routing,
                    rows,
                    top_k,
                    tokens,
                    self.block,
                    out=out,
                    **kw,
                )
                continue
            for i, g, t in zip(run, groups, run_types):
                gguf_moe_mmq_staged(
                    inp,
                    weights[i],
                    *routing,
                    t,
                    rows,
                    top_k,
                    tokens,
                    self.block,
                    zero_init=False,
                    expert_range=(g.lo, g.hi),
                    out=out,
                    **kw,
                )

    def prompt(self, topk_weights, fold_into, rows_only):
        from sglang.kernels.ops.moe import fitq_moe as op

        act, _ = op.fitq_moe_input_rows(self.x, self.w13, ids=self.ids, lo=self.lo)
        routing = self.aligns[self.block]
        sorted_ids, expert_ids, post_padded = routing
        compact = (
            self.path == "staged"
            and not rows_only
            and all(p == (self.path, self.block) for p in self.plans)
            and hc.select_prefill_compact(
                self.x, self.top_k, self.collector, self.limit
            )
        )
        if compact:
            # one row a cold route, the number of cold routes left on the device (cold_moe)
            rows, sorted_rows, count = hc._compact_row_map(
                self.ids, sorted_ids, post_padded
            )
            h = self.x.new_empty((self.routes, self.width13))
            y = self.x.new_empty((self.routes, self.hidden))
            down = (sorted_rows, expert_ids, post_padded)
            plan = (self.path, self.block)
            if _fused_prompt(
                plan, self.plans, self.types13, self.types2, self.width13, self.hidden
            ):
                first = [g.lo for g in self.rest]
                others = op.OtherExperts(self.rest13, self.types13, first, self.x)
                shape = (self.top_k, 2, self.block, self.lo)
                op.fitq_moe_staged(
                    act, self.w13, others, *routing, *shape, sorted_rows, out=h
                )
                act = op.fitq_moe_swiglu_rows(
                    h, self.flat, self.w2, self.lo, self.limit, rows.view(-1)
                )
                a = hc._counted_swiglu(h, count, self.limit)
                others = op.OtherExperts(self.rest2, self.types2, first, a)
                shape = (1, 1, self.block, self.lo)
                op.fitq_moe_staged(
                    act, self.w2, others, *down, *shape, row_count=count, out=y
                )
                out = hc._compact_weight_and_sum(y, topk_weights, rows)
                return out if fold_into is None else fold_into.add_(out)
            self.staged_rest(
                self.x,
                self.rest13,
                self.types13,
                self.width13,
                self.top_k,
                self.tokens,
                routing,
                h,
                sorted_rows=sorted_rows,
                out_rows=self.routes,
            )
            op.fitq_moe_mmq(
                act,
                self.w13,
                *routing,
                self.top_k,
                2,
                self.block,
                self.lo,
                sorted_rows,
                out=h,
            )
            act = op.fitq_moe_swiglu_rows(
                h, self.flat, self.w2, self.lo, self.limit, rows.view(-1)
            )
            if self.rest:
                self.staged_rest(
                    hc._counted_swiglu(h, count, self.limit),
                    self.rest2,
                    self.types2,
                    self.hidden,
                    1,
                    self.routes,
                    down,
                    y,
                    row_count=count,
                )
            op.fitq_moe_mmq(act, self.w2, *down, 1, 1, self.block, self.lo, out=y)
            out = hc._compact_weight_and_sum(y, topk_weights, rows)
            return out if fold_into is None else fold_into.add_(out)
        h = self.rest_rows(
            self.x, self.rest13, self.types13, self.width13, self.top_k, self.tokens
        )
        op.fitq_moe_mmq(
            act, self.w13, *routing, self.top_k, 2, self.block, self.lo, out=h
        )
        act = op.fitq_moe_swiglu_rows(h, self.flat, self.w2, self.lo, self.limit)
        a = None
        if self.rest or self.collector is not None:
            a = hc._clamped_swiglu(h, self.limit)
        if self.collector is not None:
            self.collector.accumulate(self.layer_id, self.x, a, self.ids)
        y = self.rest_rows(a, self.rest2, self.types2, self.hidden, 1, self.routes)
        op.fitq_moe_mmq(act, self.w2, *routing, 1, 1, self.block, self.lo, out=y)
        if rows_only:
            return y
        out = hc._weight_and_sum(y, topk_weights, self.ids, self.tokens, self.top_k)
        return out if fold_into is None else fold_into.add_(out)


def _plan(tokens: int, top_k: int, kernel: Optional[str]) -> Tuple[str, int]:
    """(path, block) of a FITQ group, the same for every code, alone in its layer or in a
    loop over groups."""
    path, block = hc._group_path(tokens, FITQ_2BIT, FITQ_2BIT, kernel)
    if path == "vec" and tokens * top_k > hc.VEC_MAX_ROWS:
        # past the one-route kernel's grid: the same rows from the multi-route one
        return "vecm", envs.SGLANG_HOTCOLD_VECM_ROUTES.get()
    return path, block


def fitq_cold_moe(
    x: torch.Tensor,
    groups: Sequence,
    weights: Sequence,
    topk_weights: torch.Tensor,
    cold_ids: torch.Tensor,
    swiglu_limit: Optional[float],
    *,
    plans: Optional[tuple] = None,
    layer_id: int = -1,
    collector=None,
    kernel: Optional[str] = None,
    fold_into: Optional[torch.Tensor] = None,
    aligned: Optional[tuple] = None,
    rows_only: bool = False,
) -> torch.Tensor:
    """``cold_moe`` (one group) or ``cold_moe_groups``' one call (``plans``:
    select_cold_group_paths) for a layer with a group of the 2-bit code, or with groups in
    codes of FITQ 2.0 (hotcold_fitq_codes.py makes that call); the arguments are theirs.
    Nothing is read on the host unless the imatrix collector asks for it, so the call can
    be captured in a CUDA graph."""
    call_of = _Call
    if any(g.w13_type in FITQ_CODES for g in groups):
        from sglang.srt.layers.quantization.hotcold_fitq_codes import CodesCall

        call_of = CodesCall
    if x.dtype != torch.bfloat16:
        raise ValueError(f"FITQ cold experts take bf16 activations, got {x.dtype}")
    tokens, top_k = cold_ids.shape
    if tokens == 0:
        if fold_into is not None and not rows_only:
            return fold_into
        return x.new_zeros((0, weights[0][1].shape[1]))
    ids = cold_ids
    if ids.dtype != torch.int32:
        ids = ids.clamp_min(-1).to(torch.int32)
    ids = ids.contiguous()
    if plans is None:
        plans = (_plan(tokens, top_k, kernel),)
    call = call_of(x.contiguous(), groups, weights, ids, plans, swiglu_limit, aligned)
    call.collector, call.layer_id = collector, layer_id
    run = call.decode if call.path in ("vec", "vecm") else call.prompt
    return run(topk_weights, fold_into, rows_only)


def build_kernels(
    groups: Sequence,
    shapes: Tuple[int, int],
    swiglu_limit: Optional[float],
    weights: Sequence = (),
) -> None:
    """At load: every module the 2-bit group's part of a call runs, and the launches it
    shares with the other groups, at every token count that changes the answer.
    ``shapes``: the output rows of an expert's gate/up and down projections; ``weights``:
    each group's (w13, w2), which a layer with a code of FITQ 2.0 has to give."""
    if any(g.w13_type in FITQ_CODES for g in groups):
        from sglang.srt.layers.quantization import hotcold_fitq_codes

        hotcold_fitq_codes.build_kernels(groups, shapes, swiglu_limit, weights)
        return
    from sglang.kernels.ops.moe import fitq_moe as op
    from sglang.kernels.ops.moe.gguf_moe_mmq_staged import (
        _jit_gguf_moe_mmq_staged_fused_module,
    )

    at = next(i for i, g in enumerate(groups) if is_fitq(g))
    rest = [g for i, g in enumerate(groups) if i != at]
    types13 = tuple(g.w13_type for g in rest)
    types2 = tuple(g.w2_type for g in rest)
    counts = {
        1,
        envs.SGLANG_HOTCOLD_VEC_MULTI_MIN_TOKENS.get(),
        envs.SGLANG_HOTCOLD_MMQ_MIN_TOKENS.get(),
        envs.SGLANG_HOTCOLD_MMQ_MIN_TOKENS.get() + 1,
        envs.SGLANG_HOTCOLD_MMQ_WIDE_MIN_TOKENS.get(),
    }
    op._jit_fitq_moe_act_module()
    # built for DeepSeek-V4's top-k of six, as the other tiers' sums
    op._jit_fitq_moe_sum_module(6)
    paths = {}
    for tokens in sorted(t for t in counts if t > 0):
        plans = hc.select_cold_group_paths(tokens, tuple(groups))
        path, block = _plan(tokens, 1, None) if plans is None else plans[at]
        paths[tokens] = f"{path}{f'/{block}' if block else ''}"
        if path in ("vec", "vecm"):
            alone = plans is None or not rest
            others = () if alone else tuple(p for i, p in enumerate(plans) if i != at)
            fused = _fused_decode((path, block), others, types13, types2, None)
            for types in (types13, types2) if fused else ((),):
                op._jit_fitq_moe_vec_module(block, types)
            if fused:
                paths[tokens] += " with the other groups"
            continue
        op._jit_fitq_moe_mmq_module(block)
        width13, hidden = shapes
        others = (
            () if plans is None else tuple(p for i, p in enumerate(plans) if i != at)
        )
        if _fused_prompt((path, block), others, types13, types2, width13, hidden):
            for types in (types13, types2):
                op._jit_fitq_moe_staged_module(block, types)
            paths[tokens] += " with the other groups"
        if path == "staged" and plans is not None:
            for run in _runs(rest):
                run_plans = tuple(
                    [p for i, p in enumerate(plans) if i != at][i] for i in run
                )
                for types in (types13, types2):
                    run_types = tuple(types[i] for i in run)
                    if hc.select_group_fused(run_plans, run_types) is not None:
                        _jit_gguf_moe_mmq_staged_fused_module(
                            torch.bfloat16, run_types, block
                        )
            if envs.SGLANG_HOTCOLD_PREFILL_COMPACT.get() and swiglu_limit is not None:
                from sglang.kernels.ops.moe.gguf_moe_cold_rows import (
                    _jit_gguf_moe_cold_rows_module,
                )
                from sglang.kernels.ops.moe.gguf_moe_cold_sum import (
                    _jit_gguf_moe_cold_sum_module,
                )

                _jit_gguf_moe_cold_rows_module()
                _jit_gguf_moe_cold_sum_module(torch.bfloat16, 6, False, False)
    if envs.SGLANG_HOTCOLD_SPLIT_KERNEL.get():
        from sglang.kernels.ops.moe.gguf_moe_split import _jit_gguf_moe_split_module

        _jit_gguf_moe_split_module()
    key = (types13, types2)
    if key not in _KERNELS_LOGGED:
        _KERNELS_LOGGED.add(key)
        logger.info(
            "hot/cold cold experts in FITQ's 2-bit code%s: %s",
            f" beside ggml types {'+'.join(map(str, types13))}" if rest else "",
            "; ".join(f"{t} tokens {p}" for t, p in paths.items()),
        )
