# SPDX-License-Identifier: Apache-2.0
"""The cold call of a hot/cold layer that has experts in FITQ 2.0's codes, 0.5 to 6 bits.

``hotcold_fitq.py`` hands a layer over when one of its groups is in a code of FITQ 2.0
(``model_loader/fitq_codes.py``). The layer may hold any number of those groups, one a code,
one in FITQ 1.0's 2-bit code beside them (1020; a layer with that one alone stays on
hotcold_fitq.py's launches), and groups of ggml types. Every code multiplies the same
rotated 8-bit activations, so the steps are those of hotcold_fitq.py, one launch a step
whatever the list:

* a decode batch: the activations (in the launch of the layer's route split:
  ``split_with_rows``), gate/up, the SwiGLU, down, the folded sum. The vector
  launch (kernels/ops/moe/fitq_codes_vec.py) takes every code, 1020 too, and the ggml
  types it is built for;
* a prompt batch: the tensor-core launch (fitq_codes_mmq.py) takes every code of 2.0 and
  the ggml types of the staged launch; the 1020 group has its own launch beside it.

The ggml groups a launch does not take run on their own kernels beside it. A route's row is
the same bits whichever launch makes it.
"""

from __future__ import annotations

import logging
from typing import NamedTuple, Optional, Sequence, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.quantization import hotcold as hc
from sglang.srt.layers.quantization import hotcold_fitq as hf
from sglang.srt.model_loader import fitq_matrix
from sglang.srt.model_loader.fitq import FITQ_2BIT
from sglang.srt.model_loader.fitq_codes import FITQ_CODES
from sglang.srt.model_loader.fitq_matrix import FITQ_COLD_TYPES

logger = logging.getLogger(__name__)

_KERNELS_LOGGED: set = set()

# The most tokens whose rows the route split's launch makes: a decode batch's.
SPLIT_ROWS_MAX_TOKENS = 64


def _read_block(ggml_type: int, weight: torch.Tensor, matrices: int) -> int:
    """The input rotation of a tensor's matrices, from the first one's header (a read on
    the host), kept on the tensor: ``build_kernels`` reads every tensor at load."""
    first = weight[:1, : weight.shape[1] // matrices]
    weight.fitq_input_block = fitq_matrix.input_block(ggml_type, first)
    return weight.fitq_input_block


def _block(ggml_type: int, weight: torch.Tensor, matrices: int) -> int:
    found = getattr(weight, "fitq_input_block", None)
    return _read_block(ggml_type, weight, matrices) if found is None else found


def _joined(plan, rest_plans, serves: bool) -> bool:
    """Whether the ggml groups go into the codes' launch: every group on the same path and
    block, of types the launch is built for. One answer per (plans, types), so a captured
    graph and its replay agree."""
    return (
        bool(rest_plans)
        and serves
        and bool(envs.SGLANG_HOTCOLD_GROUP_FUSED.get())
        and all(p == plan for p in rest_plans)
    )


def _joined_decode(plan, rest_plans, codes, types13, types2) -> bool:
    from sglang.kernels.ops.moe.fitq_codes_vec import fitq_codes_vec_serves

    serves = all(fitq_codes_vec_serves(codes, t) for t in (types13, types2))
    return _joined(plan, rest_plans, serves)


def _joined_prompt(plan, rest_plans, codes, types13, types2, shapes) -> bool:
    from sglang.kernels.ops.moe.fitq_codes_mmq import fitq_codes_mmq_serves

    path, block = plan
    serves = path == "staged" and all(
        fitq_codes_mmq_serves(codes + types, block, rows)
        for types, rows in zip((types13, types2), shapes)
    )
    return _joined(plan, rest_plans, serves)


def _in_slot_order(codes, others, joined: bool):
    """The tensors of a prompt launch, ascending: ((type, first slot), its index in
    ``codes`` or, behind them, in ``others``)."""
    both = list(codes) + (list(others) if joined else [])
    return sorted(enumerate(both), key=lambda item: item[1][1])


class ReadyRows(NamedTuple):
    """The gate/up projection's input as the route split's launch left it: the rotated
    rows and, for the ggml groups in the codes' launch, the Q8_1 rows (or None)."""

    rotated: tuple
    quantized: Optional[torch.Tensor]


def split_with_rows(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    remap_hot: torch.Tensor,
    remap_cold: torch.Tensor,
    groups: Sequence,
    weights: Sequence,
    num_cold: int,
) -> Optional[tuple]:
    """(hot_ids, cold_ids, aligned) of a decode batch whose route split also makes the
    rows the gate/up projection reads (SGLANG_HOTCOLD_DECODE_SPLIT_ROWS): ``aligned`` is
    what the cold call takes, (block, sorted_ids, expert_ids, num_post_padded,
    ReadyRows), block 0 and None for the grouping of the one-route launch. None: the
    split and the rows are launches of their own. The same bits either way; one answer
    per (tokens, groups), so a captured graph and its replay agree."""
    from sglang.kernels.ops.moe.fitq_codes_moe import fitq_codes_split_rows

    tokens, top_k = topk_ids.shape
    if (
        not envs.SGLANG_HOTCOLD_DECODE_SPLIT_ROWS.get()
        or not 0 < tokens <= SPLIT_ROWS_MAX_TOKENS
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or hc._cold_kernel_mode() == "legacy"
        or hc.HotColdImatrixCollector.get() is not None
    ):
        return None
    groups = tuple(groups)
    if len(groups) == 1:
        plans = (hf._plan(tokens, top_k, None),)
        g = groups[0]
        grouped = hc.select_decode_align(tokens, g.w13_type, g.w2_type, num_cold)
    else:
        plans = hc.select_cold_group_paths(tokens, groups, None, top_k)
        grouped = hc.select_decode_align_groups(tokens, groups, num_cold)
    if plans is None:
        return None
    mine = [i for i, g in enumerate(groups) if g.w13_type in FITQ_COLD_TYPES]
    rest = [i for i in range(len(groups)) if i not in mine]
    path, block = plans[mine[0]]
    if path not in ("vec", "vecm") or block != grouped:
        return None
    with_q8 = _joined_decode(
        (path, block),
        tuple(plans[i] for i in rest),
        tuple(groups[i].w13_type for i in mine),
        tuple(groups[i].w13_type for i in rest),
        tuple(groups[i].w2_type for i in rest),
    )
    code, w13 = groups[mine[0]].w13_type, weights[mine[0]][0]
    made = fitq_codes_split_rows(
        topk_ids,
        remap_hot,
        remap_cold,
        num_cold,
        block,
        x,
        w13,
        code,
        _block(code, w13, 2),
        with_q8,
    )
    ready = ReadyRows(made.rotated, made.quantized)
    aligned = (block, made.sorted_ids, made.expert_ids, made.num_post_padded, ready)
    return made.hot_ids, made.cold_ids, aligned


class CodesCall(hf._Call):
    """One cold call: the groups in FITQ's codes, the ggml groups and what all read."""

    def __init__(self, x, groups, weights, ids, plans, swiglu_limit, aligned):
        from sglang.kernels.ops.moe.fitq_codes_moe import CodeGroups

        self.x, self.ids, self.limit = x, ids, swiglu_limit
        self.collector, self.layer_id = None, -1
        self.tokens, self.top_k = ids.shape
        self.routes = self.tokens * self.top_k
        self.flat = ids.view(-1)
        mine = [i for i, g in enumerate(groups) if g.w13_type in FITQ_COLD_TYPES]
        rest = [i for i in range(len(groups)) if i not in mine]
        self.path, self.block = plans[mine[0]]
        types = tuple(groups[i].w13_type for i in mine)
        w13 = [weights[i][0] for i in mine]
        w2 = [weights[i][1] for i in mine]
        self.codes = CodeGroups(
            w13,
            w2,
            types,
            tuple(groups[i].lo for i in mine),
            _block(types[0], w13[0], 2),
            tuple(_block(t, w, 1) for t, w in zip(types, w2)),
        )
        self.width13, self.hidden = w13[0].shape[1], w2[0].shape[1]
        # hf._Call.rest_rows
        self.rest = [groups[i] for i in rest]
        self.rest13 = [weights[i][0] for i in rest]
        self.rest2 = [weights[i][1] for i in rest]
        self.plans = tuple(plans[i] for i in rest)
        self.types13 = tuple(g.w13_type for g in self.rest)
        self.types2 = tuple(g.w2_type for g in self.rest)
        num_cold = max(g.hi for g in groups)
        self.aligns = {}
        for _, block in plans:
            if block and block not in self.aligns:
                if aligned is not None and aligned[0] == block:
                    self.aligns[block] = tuple(aligned[1:4])
                else:
                    self.aligns[block] = hc._mmq_align(ids, block, num_cold)
        self.lanes = hc.select_vecm_lanes(self.tokens)
        self.ready = aligned[4] if aligned is not None and len(aligned) > 4 else None

    def vec(self, act, weights, top_k, matrices, others):
        from sglang.kernels.ops.moe import fitq_codes_vec as op

        experts = op.CodeExperts(weights, self.codes.types, self.codes.first)
        if self.path == "vec":
            return op.fitq_codes_vec(act, experts, self.flat, top_k, matrices, others)
        return op.fitq_codes_vec_multi(
            act,
            experts,
            *self.aligns[self.block],
            top_k,
            matrices,
            others,
            routes_a_block=self.block,
            lanes=self.lanes,
        )

    def decode(self, topk_weights, fold_into, rows_only):
        from sglang.kernels.ops.moe import fitq_codes_moe as op
        from sglang.kernels.ops.moe.fitq_moe import OtherExperts

        joined = self.collector is None and _joined_decode(
            (self.path, self.block),
            self.plans,
            self.codes.types,
            self.types13,
            self.types2,
        )
        first = [g.lo for g in self.rest]
        if self.ready is not None and joined == (self.ready.quantized is not None):
            act, quantized = self.ready
        else:
            act, quantized = op.fitq_codes_input_rows(
                self.x, self.codes, with_q8=joined, ids=self.ids
            )
        others = None
        if joined:
            others = OtherExperts(self.rest13, self.types13, first, quantized)
        rotated, h = self.vec(act, self.codes.w13, self.top_k, 2, others)
        if self.rest and not joined:
            h = self.rest_rows(
                self.x, self.rest13, self.types13, self.width13, self.top_k, self.tokens
            )
        if self.collector is not None:
            every = op.fitq_codes_rows(
                rotated, self.flat, self.codes, 2, self.top_k, out=h
            )
            a = hc._clamped_swiglu(every, self.limit)
            self.collector.accumulate(self.layer_id, self.x, a, self.ids)
        act, quantized = op.fitq_codes_swiglu_routes(
            rotated, self.flat, self.codes, self.limit, others=h if joined else None
        )
        if joined:
            others = OtherExperts(self.rest2, self.types2, first, quantized)
        rotated, y = self.vec(act, self.codes.w2, 1, 1, others)
        if self.rest and not joined:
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
            y = op.fitq_codes_rows(rotated, self.flat, self.codes, 1, self.top_k, out=y)
            if rows_only:
                return y
            y = hc._weight_and_sum(y, topk_weights, self.ids, self.tokens, self.top_k)
            return y if fold_into is None else fold_into.add_(y)
        return op.fitq_codes_fold(
            rotated,
            topk_weights,
            self.ids,
            self.codes,
            out,
            others=y if self.rest else None,
        )

    def mmq(self, act, down: bool, joined, others, routing, sorted_rows, count, out):
        """The tensor-core rows of the codes' routes and, ``joined``, of the ggml types':
        one launch, and one more when a group is in the 1020 code."""
        from sglang.kernels.ops.moe.fitq_codes_mmq import ExpertTensors, fitq_codes_mmq
        from sglang.kernels.ops.moe.fitq_moe import fitq_moe_mmq

        top_k, matrices = (1, 1) if down else (self.top_k, 2)
        weights = list(self.codes.w2 if down else self.codes.w13)
        rest = zip(self.types2 if down else self.types13, [g.lo for g in self.rest])
        order = _in_slot_order(zip(self.codes.types, self.codes.first), rest, joined)
        weights += self.rest2 if down else self.rest13
        launch = [item for item in order if item[1][0] != FITQ_2BIT]
        if len(launch) < len(order):
            ((i, (_, lo)),) = [item for item in order if item[1][0] == FITQ_2BIT]
            shape = (top_k, matrices, self.block, lo, sorted_rows)
            fitq_moe_mmq(act, weights[i], *routing, *shape, out=out)
        fitq_codes_mmq(
            act,
            ExpertTensors(
                [weights[i] for i, _ in launch],
                tuple(t for _, (t, _) in launch),
                [lo for _, (_, lo) in launch],
            ),
            *routing,
            top_k,
            matrices,
            self.block,
            sorted_rows,
            others=others if joined else None,
            row_count=count if joined else None,
            out=out,
        )

    def prompt(self, topk_weights, fold_into, rows_only):
        from sglang.kernels.ops.moe import fitq_codes_moe as op

        act, _ = op.fitq_codes_input_rows(self.x, self.codes, ids=self.ids)
        routing = self.aligns[self.block]
        sorted_ids, expert_ids, post_padded = routing
        joined = _joined_prompt(
            (self.path, self.block),
            self.plans,
            tuple(t for t in self.codes.types if t != FITQ_2BIT),
            self.types13,
            self.types2,
            (self.width13, self.hidden),
        )
        compact = (
            self.path == "staged"
            and not rows_only
            and (joined or not self.rest)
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
            self.mmq(act, False, joined, self.x, routing, sorted_rows, None, h)
            act = op.fitq_codes_swiglu_rows(
                h, self.flat, self.codes, self.limit, rows.view(-1)
            )
            a = hc._counted_swiglu(h, count, self.limit) if joined else None
            down = (sorted_rows, expert_ids, post_padded)
            self.mmq(act, True, joined, a, down, None, count, y)
            out = hc._compact_weight_and_sum(y, topk_weights, rows)
            return out if fold_into is None else fold_into.add_(out)
        if joined or not self.rest:
            h = self.x.new_empty((self.routes, self.width13))
        else:
            h = self.rest_rows(
                self.x, self.rest13, self.types13, self.width13, self.top_k, self.tokens
            )
        self.mmq(act, False, joined, self.x, routing, None, None, h)
        act = op.fitq_codes_swiglu_rows(h, self.flat, self.codes, self.limit)
        a = None
        if self.rest or self.collector is not None:
            a = hc._clamped_swiglu(h, self.limit)
        if self.collector is not None:
            self.collector.accumulate(self.layer_id, self.x, a, self.ids)
        if joined or not self.rest:
            y = self.x.new_empty((self.routes, self.hidden))
        else:
            y = self.rest_rows(a, self.rest2, self.types2, self.hidden, 1, self.routes)
        self.mmq(act, True, joined, a, routing, None, None, y)
        if rows_only:
            return y
        out = hc._weight_and_sum(y, topk_weights, self.ids, self.tokens, self.top_k)
        return out if fold_into is None else fold_into.add_(out)


def token_counts() -> list:
    """The batch sizes at which a call's path or block changes."""
    counts = {
        1,
        envs.SGLANG_HOTCOLD_VEC_MULTI_MIN_TOKENS.get(),
        envs.SGLANG_HOTCOLD_MMQ_MIN_TOKENS.get(),
        envs.SGLANG_HOTCOLD_MMQ_MIN_TOKENS.get() + 1,
        envs.SGLANG_HOTCOLD_MMQ_WIDE_MIN_TOKENS.get(),
    }
    return sorted(t for t in counts if t > 0)


def call_modules(groups: Sequence, shapes: Tuple[int, int], limit: Optional[float]):
    """(modules, paths) of the codes' part of a layer's calls: ``modules`` a dict from
    (launch, its arguments) to the function that builds or loads it, at every token count
    that changes the answer; ``paths`` {tokens: text}. The groups of ggml types have their
    own check (hotcold.py ``_check_kernels_of``)."""
    from sglang.kernels.ops.moe import fitq_codes_moe as moe
    from sglang.kernels.ops.moe import fitq_moe
    from sglang.kernels.ops.moe.fitq_codes_mmq import _jit_fitq_codes_mmq_module
    from sglang.kernels.ops.moe.fitq_codes_vec import _jit_fitq_codes_vec_module

    mine = [i for i, g in enumerate(groups) if g.w13_type in FITQ_COLD_TYPES]
    rest = [i for i in range(len(groups)) if i not in mine]
    types13 = tuple(groups[i].w13_type for i in rest)
    types2 = tuple(groups[i].w2_type for i in rest)
    modules, paths = {}, {}
    apart = False  # ggml groups on their own kernels in some call

    def need(build, *args):
        modules[(build.__name__, *args)] = lambda: build(*args)

    need(moe._jit_fitq_codes_act_module, len(mine))
    # built for DeepSeek-V4's top-k of six, as the other tiers' sums
    need(moe._jit_fitq_codes_sum_module, 6, len(mine))
    for tokens in token_counts():
        plans = hc.select_cold_group_paths(tokens, tuple(groups))
        # None: a loop over the groups, each code in a call of its own
        lists = [mine] if plans is not None else [[i] for i in mine]
        joined = False
        path, block = hf._plan(tokens, 1, None) if plans is None else plans[mine[0]]
        paths[tokens] = f"{path}{f'/{block}' if block else ''}"
        others = () if plans is None else tuple(plans[i] for i in rest)
        for part in lists:
            of = tuple(groups[i].w13_type for i in part)
            new = tuple(t for t in of if t != FITQ_2BIT)
            if not new:
                continue  # the 2-bit group alone: hotcold_fitq.build_kernels' modules
            need(moe._jit_fitq_codes_act_module, len(part))
            need(moe._jit_fitq_codes_sum_module, 6, len(part))
            if path in ("vec", "vecm"):
                joined = _joined_decode((path, block), others, of, types13, types2)
                for types in (types13, types2) if joined else ((),):
                    need(_jit_fitq_codes_vec_module, block, of, types)
            else:
                shape = (path, block), others, new, types13, types2, shapes
                joined = _joined_prompt(*shape)
                for rest_types, rows in zip((types13, types2), shapes):
                    order = _in_slot_order(
                        [(groups[i].w13_type, groups[i].lo) for i in part],
                        [(t, groups[i].lo) for t, i in zip(rest_types, rest)],
                        joined,
                    )
                    types = tuple(t for _, (t, _) in order if t != FITQ_2BIT)
                    # the module depends on whether a block takes 128 or 256 rows
                    rows = 256 if rows % 256 == 0 else 128
                    need(_jit_fitq_codes_mmq_module, block, types, rows)
                if len(new) < len(of):
                    need(fitq_moe._jit_fitq_moe_mmq_module, block)
            if joined:
                paths[tokens] += " with the other groups"
            apart = apart or bool(others and not joined)
        if plans is None:
            paths[tokens] += ", a group after the other"
    if envs.SGLANG_HOTCOLD_PREFILL_COMPACT.get() and limit is not None:
        from sglang.kernels.ops.moe import (
            gguf_moe_cold_rows,
            gguf_moe_cold_sum,
            gguf_moe_cold_swiglu,
        )

        bf16 = torch.bfloat16
        need(gguf_moe_cold_rows._jit_gguf_moe_cold_rows_module)
        need(gguf_moe_cold_sum._jit_gguf_moe_cold_sum_module, bf16, 6, False, False)
        if rest:
            need(gguf_moe_cold_swiglu._jit_gguf_moe_cold_swiglu_module, bf16)
    if apart and limit is not None:
        from sglang.kernels.ops.activation import silu_and_mul_clamp

        need(silu_and_mul_clamp._jit_silu_and_mul_clamp_module, torch.bfloat16)
    if envs.SGLANG_HOTCOLD_SPLIT_KERNEL.get():
        from sglang.kernels.ops.moe.gguf_moe_split import _jit_gguf_moe_split_module

        need(_jit_gguf_moe_split_module)
        need(moe._jit_fitq_codes_split_module)
    return modules, paths


def build_kernels(
    groups: Sequence,
    shapes: Tuple[int, int],
    swiglu_limit: Optional[float],
    weights: Sequence,
) -> None:
    """At load: every module the codes' part of a call runs, and each tensor's input
    rotation read from its matrices (a call then reads nothing on the host)."""
    if len(weights) != len(groups):
        raise ValueError(f"{len(groups)} cold groups, {len(weights)} pairs of tensors")
    for g, (w13, w2) in zip(groups, weights):
        if g.w13_type in FITQ_COLD_TYPES:
            _read_block(g.w13_type, w13, 2)
            _read_block(g.w2_type, w2, 1)
    alone = [g for g in groups if g.w13_type == FITQ_2BIT]
    if alone and any(
        hc.select_cold_group_paths(t, tuple(groups)) is None for t in token_counts()
    ):
        hf.build_kernels(alone, shapes, swiglu_limit)
    modules, paths = call_modules(groups, shapes, swiglu_limit)
    for build in modules.values():
        build()
    codes = [g.w13_type for g in groups if g.w13_type in FITQ_COLD_TYPES]
    rest = [f"{g.w13_type}/{g.w2_type}" for g in groups if g.w13_type not in codes]
    key = (tuple(codes), tuple(rest))
    if key not in _KERNELS_LOGGED:
        _KERNELS_LOGGED.add(key)
        names = [FITQ_CODES[t].name if t in FITQ_CODES else "fitq2" for t in codes]
        logger.info(
            "hot/cold cold experts in FITQ's codes %s%s: %s",
            "+".join(names),
            f" beside ggml types {'+'.join(rest)}" if rest else "",
            "; ".join(f"{t} tokens {p}" for t, p in paths.items()),
        )
