"""One cold call for a layer whose cold experts come in several ggml types, on the GPU.

``cold_moe_groups`` runs one alignment over all cold slots, the gate/up projection once
a group into one buffer (each group's kernel takes its expert range: vector kernel,
multi-route vector kernel, 16-route MMQ, staged MMQ), one activation, the down
projection once a group and one route-weight-and-sum. At DeepSeek-V4.1-Flash's widths
(hidden 5120, moe_intermediate 2304), top-k 6, on 1, 6, 18, 54, 150 and 2048 tokens,
with and without the decode pack's alignment from the route split, folded and plain:

* the kernels' expert range: a call on a group's own weights writes the rows of the
  routes in its range as the call on all experts does and leaves the other rows;
* the layer's output is the weighted sum of the rows one-type layers of each group's
  types give on the group's routes, bit for bit (IQ2_S + IQ3_KS; IQ3_KS + IQ2_KT +
  IQ1_KT; IQ3_KS + Q4_0; IQ2_S after IQ3_KS), also when a group has no route;
* one CUDA graph captured and replayed on new inputs gives the eager output;
* the 16-route MMQ's activations in two layouts in one call (Q4_K and Q5_K share the
  layout with the block sums, Q4_0 has the other), and the kernel's refusal of a
  shared scratch whose layout is not its type's.

TestColdCallCasesGPU adds the cases each docstring names: the call's buffers filled with
NaN before it runs, the default prefill plan (staged kernel, compact rows), two block
sizes in one call, a staged and a wide-block group on one alignment, a multi-route and a
single-route group with the route split's alignment, graph replays at the decode batch sizes a server captures, IQ3_K and a group
of two types, the multi-route kernel with an expert range and the fused SwiGLU-Q8's rows,
and the multi-route template at a width off 256 values.

TestColdCallOneLaunchGPU: one launch a projection for all the groups of a layer on
the vector kernels' paths and on the staged MMQ (``select_group_fused``; IQ2_S +
IQ3_KS, IQ3_KS + IQ2_KT + IQ1_KT and the four types together): the outputs and the rows
of the routes are the one-type layers', the launch is taken where it is built and only
there, and the poison, prefill plan and graph cases above run on it; the ops against
the one-tensor ops, a block of routes with a hole among them.
"""

import contextlib
import math
import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.moe import gguf_moe_mmq as mmq_op
from sglang.kernels.ops.moe.gguf_moe_cold_swiglu import gguf_moe_cold_swiglu_q8
from sglang.kernels.ops.moe.gguf_moe_mmq import gguf_moe_mmq
from sglang.kernels.ops.moe.gguf_moe_mmq_staged import (
    gguf_moe_mmq_staged,
    gguf_moe_mmq_staged_fused,
)
from sglang.kernels.ops.moe.gguf_moe_vec import (
    gguf_moe_a8_vec,
    gguf_moe_a8_vec_quantize,
)
from sglang.kernels.ops.moe.gguf_moe_vec_fused import (
    gguf_moe_vec_fused,
    gguf_moe_vec_multi_fused,
)
from sglang.kernels.ops.moe.gguf_moe_vec_multi import gguf_moe_vec_multi
from sglang.srt.environ import envs
from sglang.srt.layers.moe import hotcold as moe_hc
from sglang.srt.layers.quantization import hotcold as hc
from sglang.srt.model_loader.hotcold_manifest import ColdGroupSlots
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=300, stage="nightly", runner_config="1-gpu-large")

HIDDEN, INTER, TOP_K = 5120, 2304, 6
LIMIT = 10.0
Q4_0, Q4_K, Q5_K, IQ2_S, Q6_0, IQ3_K = 2, 12, 13, 22, 133, 138
IQ4_KS, IQ2_KS, Q8_KV = 144, 145, 151
IQ2_KT, IQ3_KS, IQ1_KT = 153, 156, 158
TOKENS = (1, 6, 18, 54, 150, 2048)
# ggml type -> (row header bytes, values a block, bytes a block, offsets of a block's half scales)
LAYOUT = {
    Q4_0: (0, 32, 18, (0,)),
    Q4_K: (0, 256, 144, (0, 2)),
    Q5_K: (0, 256, 176, (0, 2)),
    IQ2_S: (0, 256, 82, (0,)),
    Q6_0: (0, 32, 26, (0,)),
    IQ3_K: (0, 256, 110, (0,)),
    IQ4_KS: (4, 256, 136, ()),
    IQ2_KS: (2, 256, 70, ()),
    Q8_KV: (8, 256, 256, ()),
    IQ3_KS: (2, 256, 102, ()),
    IQ2_KT: (4, 256, 68, ()),
    IQ1_KT: (4, 256, 56, ()),
}


def packed_rows(qtype, shape, k, gen):
    """Random valid rows, every expert its own bytes: random bytes with a finite scale
    in each scale field (the row's half or float header, or each block's half)."""
    meta, values, block, halves = LAYOUT[qtype]
    blocks = k // values
    rb = meta + blocks * block
    packed = torch.randint(
        0, 256, (*shape, rb), dtype=torch.uint8, device="cuda", generator=gen
    )
    flat = packed.view(-1, rb)
    n = flat.shape[0]

    def scales(count, lo, hi):
        u = torch.rand(count, generator=gen, device="cuda")
        return torch.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))

    if meta >= 4:
        flat[:, 0:4] = scales(n, 1e-5, 1e-4).float().view(torch.uint8).view(n, 4)
    elif meta == 2:
        flat[:, 0:2] = scales(n, 1e-4, 1e-3).half().view(torch.uint8).view(n, 2)
    body = flat[:, meta:].view(n, blocks, block)
    for at in halves:
        half = scales(n * blocks, 1e-4, 1e-3).half().view(torch.uint8)
        body[..., at : at + 2] = half.view(n, blocks, 2)
    return packed


def groups_of(spec):
    """(name, type, count) or (name, w13 type, w2 type, count) a group."""
    out, lo = [], 0
    for name, *types, count in spec:
        t13, t2 = (types * 2)[:2]
        out.append(ColdGroupSlots(name, t13, t2, lo, lo + count))
        lo += count
    return tuple(out)


def one_type(group, w13, w2):
    m = hc.ColdGGUFExperts(
        num_cold=group.count,
        hidden_size=HIDDEN,
        intermediate_size=INTER,
        w13_type=group.w13_type,
        w2_type=group.w2_type,
        swiglu_limit=LIMIT,
        layer_id=0,
    ).cuda()
    m.w13_qweight.data.copy_(w13)
    m.w2_qweight.data.copy_(w2)
    return m


class TestColdCallGPU(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.gen = torch.Generator(device="cuda").manual_seed(1221)

    def _layer(self, spec):
        groups = groups_of(spec)
        layer = hc.ColdGGUFExperts(
            num_cold=groups[-1].hi,
            hidden_size=HIDDEN,
            intermediate_size=INTER,
            w13_type=None,
            w2_type=None,
            swiglu_limit=LIMIT,
            layer_id=0,
            groups=groups,
        ).cuda()
        for g, (w13, w2) in zip(groups, layer.group_weights()):
            w13.data.copy_(
                packed_rows(g.w13_type, (g.count, 2 * INTER), HIDDEN, self.gen)
            )
            w2.data.copy_(packed_rows(g.w2_type, (g.count, HIDDEN), INTER, self.gen))
        layer.check_kernels()
        return layer

    def _inputs(self, tokens, num_cold, skip=None):
        """Routes over 3 x num_cold logical experts (the first num_cold cold, slot =
        expert), never a slot of ``skip`` (lo, hi)."""
        x = (
            torch.randn(tokens, HIDDEN, generator=self.gen, device="cuda") * 0.5
        ).bfloat16()
        logits = torch.randn(tokens, 3 * num_cold, generator=self.gen, device="cuda")
        if skip is not None:
            logits[:, skip[0] : skip[1]] = -1e9
        topk = logits.topk(TOP_K, dim=1).indices.to(torch.int32).contiguous()
        w = (
            torch.rand(tokens, TOP_K, generator=self.gen, device="cuda") + 0.05
        ).bfloat16()
        base = (
            torch.randn(tokens, HIDDEN, generator=self.gen, device="cuda") * 0.1
        ).bfloat16()
        e = torch.arange(3 * num_cold, device="cuda", dtype=torch.int32)
        neg = torch.tensor([-1], device="cuda", dtype=torch.int32)
        remap_cold = torch.cat([neg, torch.where(e < num_cold, e, -1)])
        remap_hot = torch.cat([neg, torch.where(e >= num_cold, e - num_cold, -1)])
        return x, topk, w, base, remap_hot.contiguous(), remap_cold.contiguous()

    def _cold(self, layer, x, topk, w, remaps, fold_into, split_align):
        """HotColdFusedMoE.forward's cold half (the split kernel; its decode grouping
        when the layer asks for it and ``split_align``)."""
        remap_hot, remap_cold = remaps
        block = layer.decode_align_block(x.shape[0]) if split_align else 0
        if block:
            _, ids, s, e, p = moe_hc._split_align_kernel(
                topk, remap_hot, remap_cold, layer.num_cold, block
            )
            return layer(x, w, ids, fold_into=fold_into, aligned=(block, s, e, p))
        _, ids = moe_hc._split_kernel(topk, remap_hot, remap_cold)
        return layer(x, w, ids, fold_into=fold_into)

    def _reference(self, layer, singles, x, ids, w):
        merged = self._reference_rows(layer, singles, x, ids, w)
        return hc._weight_and_sum(merged, w, ids, x.shape[0], TOP_K)

    def _reference_rows(self, layer, singles, x, ids, w):
        """Each route's row from the one-type layer of its group."""
        merged = None
        for g, single in zip(layer.groups, singles):
            local = torch.where((ids >= g.lo) & (ids < g.hi), ids - g.lo, -1).to(
                torch.int32
            )
            rows = hc.cold_moe(
                x,
                single.w13_qweight,
                single.w2_qweight,
                w,
                local,
                g.w13_type,
                g.w2_type,
                LIMIT,
                rows_only=True,
            )
            mask = (local >= 0).view(-1, 1)
            merged = rows if merged is None else torch.where(mask, rows, merged)
        return merged

    @torch.inference_mode()
    def _check(self, spec, skip_group=None, tokens_list=TOKENS):
        layer = self._layer(spec)
        singles = [
            one_type(g, *pair) for g, pair in zip(layer.groups, layer.group_weights())
        ]
        skip = None
        if skip_group is not None:
            g = layer.groups[skip_group]
            skip = (g.lo, g.hi)
        for tokens in tokens_list:
            x, topk, w, base, *remaps = self._inputs(tokens, layer.num_cold, skip)
            _, ids = moe_hc._split_kernel(topk, *remaps)
            want = self._reference(layer, singles, x, ids, w)
            for split_align in (False, True):
                got = self._cold(layer, x, topk, w, remaps, None, split_align)
                self.assertTrue(
                    torch.equal(got, want), f"{spec} T={tokens} {split_align}: output"
                )
                folded = self._cold(
                    layer, x, topk, w, remaps, base.clone(), split_align
                )
                self.assertTrue(
                    torch.equal(folded, base.clone().add_(want)),
                    f"{spec} T={tokens} {split_align}: fold",
                )
            plans = hc.select_cold_group_paths(tokens, layer.groups, top_k=TOP_K)
            print(f"cold call {[s[0] for s in spec]} T={tokens}: {plans}: equal")
        return layer

    def test_iq2s_iq3ks(self):
        layer = self._check((("iq2s", IQ2_S, 14), ("iq3ks", IQ3_KS, 6)))
        self.assertEqual(
            hc.select_cold_group_paths(6, layer.groups), (("vecm", 4), ("vecm", 4))
        )
        self.assertEqual(
            hc.select_cold_group_paths(150, layer.groups),
            (("staged", 64), ("staged", 64)),
        )
        self.assertEqual(layer.decode_align_block(6), 4)

    def test_iq3ks_iq2kt_iq1kt(self):
        self._check((("iq3ks", IQ3_KS, 8), ("iq2kt", IQ2_KT, 8), ("iq1kt", IQ1_KT, 6)))

    def test_classic_control_q4_0(self):
        self._check((("iq3ks", IQ3_KS, 8), ("q40", Q4_0, 6)))

    def test_iq2s_after_another_type(self):
        # every fast path takes the expert range: IQ2_S keeps its kernels off slot 0
        layer = self._check((("iq3ks", IQ3_KS, 6), ("iq2s", IQ2_S, 10)))
        self.assertEqual(
            hc.select_cold_group_paths(1, layer.groups), (("vec", 0), ("vec", 0))
        )
        self.assertEqual(
            hc.select_cold_group_paths(6, layer.groups), (("vecm", 4), ("vecm", 4))
        )
        self.assertEqual(layer.decode_align_block(6), 4)

    def test_group_without_routes(self):
        self._check(
            (("iq2s", IQ2_S, 8), ("iq2kt", IQ2_KT, 6), ("iq1kt", IQ1_KT, 6)),
            skip_group=1,
        )

    def test_two_activation_layouts(self):
        layer = self._check(
            (("q4k", Q4_K, 8), ("q40", Q4_0, 6), ("q5k", Q5_K, 6)),
            tokens_list=(65, 150, 2048),
        )
        for tokens in (65, 150, 2048):
            plans = hc.select_cold_group_paths(tokens, layer.groups)
            self.assertEqual([p for p, _ in plans], ["mmq", "mmq", "mmq"])
        self.assertEqual(
            [mmq_op.gguf_moe_mmq_layout(t) for t in (Q4_K, Q4_0, Q5_K)],
            ["ds4", "d4", "ds4"],
        )

    @torch.inference_mode()
    def test_shared_scratch_of_another_layout_is_refused(self):
        experts, tokens = 4, 70
        w = packed_rows(Q4_K, (experts, 256), HIDDEN, self.gen)
        x = torch.randn(tokens, HIDDEN, generator=self.gen, device="cuda").bfloat16()
        ids = torch.randint(
            0, experts, (tokens, TOP_K), generator=self.gen, device="cuda"
        ).to(torch.int32)
        s, e, p = hc._mmq_align(ids, 16, experts)
        scratch = torch.empty(
            (HIDDEN // 128, tokens, 36), dtype=torch.int32, device="cuda"
        )
        args = (x, w, s, e, p, Q4_K, 256, TOP_K, tokens, 16)
        want = gguf_moe_mmq(*args)
        got = gguf_moe_mmq(*args, quantized_input=scratch)
        self.assertTrue(torch.equal(got, want))
        again = gguf_moe_mmq(*args, quantized_input=scratch, prequantized=True)
        self.assertTrue(torch.equal(again, want))
        # a table that put Q4_K in the layout without the block sums
        with patch.object(mmq_op, "_GGUF_MOE_MMQ_ACT_SUMS_TYPES", frozenset()):
            with self.assertRaisesRegex(Exception, "layout"):
                gguf_moe_mmq(*args, quantized_input=scratch, prequantized=True)
            with self.assertRaisesRegex(Exception, "layout"):
                gguf_moe_mmq(*args, quantized_input=scratch)

    @torch.inference_mode()
    def test_expert_range(self):
        experts, lo, hi, tokens = 9, 3, 7, 40
        for qtype in (IQ3_KS, IQ2_KT, Q4_0):
            w = packed_rows(qtype, (experts, 256), HIDDEN, self.gen)
            x = torch.randn(
                tokens, HIDDEN, generator=self.gen, device="cuda"
            ).bfloat16()
            ids = torch.randint(
                -2, experts, (tokens, TOP_K), generator=self.gen, device="cuda"
            )
            ids = ids.clamp_min(-1).to(torch.int32).contiguous()
            flat = ids.view(-1, 1)
            inside = (flat >= lo) & (flat < hi)
            outside = (flat >= 0) & ~inside
            full = gguf_moe_a8_vec(x, w, ids, TOP_K, qtype, 256, tokens)
            sentinel = torch.full_like(full, 7.0)
            q = gguf_moe_a8_vec_quantize(x, qtype)
            for kw in ({}, {"quantized_input": q, "prequantized": True}):
                part = gguf_moe_a8_vec(
                    x,
                    w[lo:hi].contiguous(),
                    ids,
                    TOP_K,
                    qtype,
                    256,
                    tokens,
                    expert_range=(lo, hi),
                    out=sentinel.clone(),
                    **kw,
                )
                self.assertTrue(torch.equal(part[inside[:, 0]], full[inside[:, 0]]))
                self.assertTrue(bool((part[outside[:, 0]] == 7.0).all()))
                self.assertTrue(bool((part[(flat < 0)[:, 0]] == 0).all()))
            for block in (16, 32):
                s, e, p = hc._mmq_align(ids, block, experts)
                full = gguf_moe_mmq(x, w, s, e, p, qtype, 256, TOP_K, tokens, block)
                part = gguf_moe_mmq(
                    x,
                    w[lo:hi].contiguous(),
                    s,
                    e,
                    p,
                    qtype,
                    256,
                    TOP_K,
                    tokens,
                    block,
                    expert_range=(lo, hi),
                    out=torch.full_like(full, 7.0),
                )
                self.assertTrue(torch.equal(part[inside[:, 0]], full[inside[:, 0]]))
                self.assertTrue(bool((part[(~inside)[:, 0]] == 7.0).all()))

    @torch.inference_mode()
    def test_graph_replay(self):
        layer = self._layer(
            (("iq2s", IQ2_S, 12), ("iq3ks", IQ3_KS, 8), ("iq2kt", IQ2_KT, 4))
        )
        for tokens in (6, 150):
            x, topk, w, base, *remaps = self._inputs(tokens, layer.num_cold)
            out_buf = base.clone()
            self._cold(layer, x, topk, w, remaps, out_buf.clone(), True)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = self._cold(layer, x, topk, w, remaps, out_buf, True)
            x2, topk2, w2, base2, *_ = self._inputs(tokens, layer.num_cold)
            x.copy_(x2)
            topk.copy_(topk2)
            w.copy_(w2)
            out_buf.copy_(base2)
            graph.replay()
            eager = self._cold(layer, x, topk, w, remaps, base2.clone(), True)
            self.assertTrue(torch.equal(out, eager), f"T={tokens}: replay")


# 0xFF bytes: NaN in every float type, -1 in every integer type
POISON = 0xFF


@contextlib.contextmanager
def poisoned_buffers():
    """Every GPU buffer torch.empty or Tensor.new_empty makes while the context is open
    comes filled with POISON: a result that read memory its call did not write changes."""
    real_empty, real_new_empty = torch.empty, torch.Tensor.new_empty

    def fill(t):
        if t.is_cuda and t.numel() > 0 and t.is_contiguous():
            t.view(-1).view(torch.uint8).fill_(POISON)
        return t

    def empty(*args, **kwargs):
        return fill(real_empty(*args, **kwargs))

    def new_empty(self, *args, **kwargs):
        return fill(real_new_empty(self, *args, **kwargs))

    with (
        patch.object(torch, "empty", empty),
        patch.object(torch.Tensor, "new_empty", new_empty),
    ):
        yield


@contextlib.contextmanager
def recorded_sums(store, keep_rows=True):
    """Each route-weight-and-sum of the cold tier, as (name, the rows it reads)."""
    names = ("_weight_and_sum", "_compact_weight_and_sum", "_dense_sum_fold")
    with contextlib.ExitStack() as stack:
        for name in names:

            def wrap(y, *args, _name=name, _real=getattr(hc, name), **kwargs):
                store.append((_name, y.clone() if keep_rows else None))
                return _real(y, *args, **kwargs)

            stack.enter_context(patch.object(hc, name, wrap))
        yield


class TestColdCallCasesGPU(TestColdCallGPU):
    """The cases of the one cold call that the tests above leave out."""

    test_iq2s_iq3ks = test_iq3ks_iq2kt_iq1kt = test_classic_control_q4_0 = None
    test_iq2s_after_another_type = test_group_without_routes = None
    test_two_activation_layouts = test_shared_scratch_of_another_layout_is_refused = (
        None
    )
    test_expert_range = test_graph_replay = None

    POISON_SPECS = (
        # Q4_K: the vector kernel beside the multi-route one, the 16-route MMQ beside
        # the staged kernel
        (("iq2s", IQ2_S, 10), ("iq3ks", IQ3_KS, 6), ("q4k", Q4_K, 6)),
        (("iq2s", IQ2_S, 12), ("iq3ks", IQ3_KS, 8)),
    )
    # IQ2_KS: the ik types' vector kernel at every decode size
    GRAPH_SPECS = ((("iq2s", IQ2_S, 12), ("iq3ks", IQ3_KS, 8), ("iq2ks", IQ2_KS, 6)),)
    PREFILL_SPECS = (
        (("iq2s", IQ2_S, 12), ("iq3ks", IQ3_KS, 8)),
        (("iq3ks", IQ3_KS, 8), ("iq2kt", IQ2_KT, 8)),
    )

    def _split(self, layer, topk, remaps, split_align):
        remap_hot, remap_cold = remaps
        block = layer.decode_align_block(topk.shape[0]) if split_align else 0
        if block:
            _, ids, s, e, p = moe_hc._split_align_kernel(
                topk, remap_hot, remap_cold, layer.num_cold, block
            )
            return ids, (block, s, e, p)
        _, ids = moe_hc._split_kernel(topk, remap_hot, remap_cold)
        return ids, None

    @torch.inference_mode()
    def test_poisoned_buffers(self):
        """A poison run: the buffers of the one call (the gate/up buffer, the
        activation, the down projection's output, the Q8_1 rows of either projection)
        come filled with NaN; the outputs and the rows of the routes are the clean
        run's, and the outputs the one-type layers'. Every path: vector, multi-route
        with the decode pack, 16-route MMQ beside the staged kernel, the compact rows."""
        for spec in self.POISON_SPECS:
            layer = self._layer(spec)
            singles = [
                one_type(g, *pair)
                for g, pair in zip(layer.groups, layer.group_weights())
            ]
            for tokens in TOKENS:
                x, topk, w, base, *remaps = self._inputs(tokens, layer.num_cold)
                _, ref_ids = moe_hc._split_kernel(topk, *remaps)
                want = self._reference(layer, singles, x, ref_ids, w)
                for split_align in (False, True):
                    ids, aligned = self._split(layer, topk, remaps, split_align)
                    for fold in (False, True):
                        runs = []
                        for poison in (False, True):
                            sums = []
                            into = base.clone() if fold else None
                            ctx = (
                                poisoned_buffers()
                                if poison
                                else contextlib.nullcontext()
                            )
                            with ctx, recorded_sums(sums):
                                got = layer(x, w, ids, fold_into=into, aligned=aligned)
                            runs.append((got, sums))
                        label = (
                            f"{[g[0] for g in spec]} T={tokens} {split_align} {fold}"
                        )
                        (clean, clean_sums), (dirty, dirty_sums) = runs
                        expect = base.clone().add_(want) if fold else want
                        self.assertTrue(torch.equal(clean, expect), f"{label}: clean")
                        self.assertTrue(torch.equal(dirty, clean), f"{label}: output")
                        self.assertEqual(len(clean_sums), 1, label)
                        (name, y_clean), (name2, y_dirty) = clean_sums[0], dirty_sums[0]
                        self.assertEqual(name, name2, label)
                        flat = ids.reshape(-1)
                        if name == "_compact_weight_and_sum":
                            n = int((flat >= 0).sum())
                            rows = (y_clean[:n], y_dirty[:n])
                        else:
                            rows = (y_clean[flat >= 0], y_dirty[flat >= 0])
                        self.assertTrue(torch.equal(*rows), f"{label}: route rows")
                print(f"poison {[g[0] for g in spec]} T={tokens}: equal")

    def test_default_prefill_plan(self):
        """The default prefill plan of a mixed layer at 65, 150 and 2048 tokens: two
        groups on the staged kernel with the compact rows and the counted input, each
        with its expert range, into one shared output (IQ2_S's own kernel beside a type
        on the template; two types on the template)."""
        for spec in self.PREFILL_SPECS:
            sums = []
            with recorded_sums(sums, keep_rows=False):
                layer = self._check(spec, tokens_list=(65, 150, 2048))
            for tokens in (65, 150, 2048):
                self.assertEqual(
                    hc.select_cold_group_paths(tokens, layer.groups),
                    (("staged", 64),) * len(spec),
                )
            # the layer's 12 calls (3 token counts, with and without the split's
            # grouping, plain and folded) all sum the compact rows; the other 3 sums
            # are the reference's own, one a token count
            names = [n for n, _ in sums]
            self.assertEqual(names.count("_compact_weight_and_sum"), 12)
            self.assertEqual(names.count("_weight_and_sum"), 3)
            self.assertEqual(len(names), 15)

    def test_two_block_sizes_in_one_call(self):
        """Two alignments of different block sizes in one call: IQ2_S on the staged
        kernel at 64 routes a block, Q4_K on the 16-route MMQ."""
        layer = self._check(
            (("iq2s", IQ2_S, 12), ("q4k", Q4_K, 8)), tokens_list=(65, 150, 2048)
        )
        for tokens in (65, 150, 2048):
            (p0, b0), (p1, b1) = hc.select_cold_group_paths(tokens, layer.groups)
            self.assertEqual((p0, b0, p1), ("staged", 64, "mmq"))
            self.assertNotEqual(b1, b0)

    def test_staged_and_wide_groups_on_one_alignment(self):
        """The staged and the wide-block kernel in one call, on the one alignment of
        their 64 routes a block: IQ2_S beside Q6_0 and Q8_KV, which are off the staged
        table."""
        layer = self._check(
            (("iq2s", IQ2_S, 8), ("q60", Q6_0, 6), ("q8kv", Q8_KV, 6)),
            tokens_list=(6, 65, 150, 2048),
        )
        for tokens in (65, 150, 2048):
            self.assertEqual(
                hc.select_cold_group_paths(tokens, layer.groups),
                (("staged", 64), ("wide", 64), ("wide", 64)),
            )

    def test_multi_and_single_route_groups_aligned_by_the_split(self):
        """A multi-route group and a single-route group in one layer with the route
        split's alignment (IQ2_KS is not in the multi-route table)."""
        layer = self._check(
            (("iq2s", IQ2_S, 10), ("iq2ks", IQ2_KS, 8)), tokens_list=(3, 6, 18, 54)
        )
        for tokens in (3, 6, 18, 54):
            self.assertEqual(
                hc.select_cold_group_paths(tokens, layer.groups),
                (("vecm", 4), ("vec", 0)),
            )
            self.assertEqual(layer.decode_align_block(tokens), 4)

    @torch.inference_mode()
    def test_graph_replay_at_the_decode_buckets(self):
        """Graph capture and replay of a layer of groups at the decode batch sizes a
        server captures (1, 2, 4, 8, 9), folded into the hot output with the route
        split's alignment, and a replay in which one group has no route."""
        for spec in self.GRAPH_SPECS:
            layer = self._layer(spec)
            middle = layer.groups[1]
            for tokens in (1, 2, 4, 8, 9):
                x, topk, w, base, *remaps = self._inputs(tokens, layer.num_cold)
                out_buf = base.clone()
                self._cold(layer, x, topk, w, remaps, out_buf.clone(), True)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = self._cold(layer, x, topk, w, remaps, out_buf, True)
                for skip in (None, (middle.lo, middle.hi)):
                    x2, topk2, w2, base2, *_ = self._inputs(
                        tokens, layer.num_cold, skip
                    )
                    x.copy_(x2)
                    topk.copy_(topk2)
                    w.copy_(w2)
                    out_buf.copy_(base2)
                    graph.replay()
                    eager = self._cold(layer, x, topk, w, remaps, base2.clone(), True)
                    self.assertTrue(
                        torch.equal(out, eager),
                        f"{[g[0] for g in spec]} T={tokens} skip={skip}: replay",
                    )
                del graph

    def test_iq3_k_and_a_group_of_two_types(self):
        """IQ3_K as a group type, and a group whose w13 and w2 types differ (IQ3_K
        and IQ2_S), at every token count."""
        layer = self._check(
            (
                ("iq2s", IQ2_S, 10),
                ("iq3k", IQ3_K, 6),
                ("iq3k-iq2s", IQ3_K, IQ2_S, 6),
            )
        )
        self.assertEqual(
            [(g.w13_type, g.w2_type) for g in layer.groups],
            [(IQ2_S, IQ2_S), (IQ3_K, IQ3_K), (IQ3_K, IQ2_S)],
        )

    @torch.inference_mode()
    def test_multi_route_range_with_the_fused_q8_rows(self):
        """The multi-route vector kernel with an expert range and the Q8_1 rows of the
        fused SwiGLU-Q8 in one call (a group's down projection in the decode pack), for
        IQ2_S's own kernel and the template (IQ3_KS)."""
        experts, lo, hi, tokens = 12, 4, 9, 6
        routes = tokens * TOP_K
        for qtype in (IQ2_S, IQ3_KS):
            w = packed_rows(qtype, (experts, HIDDEN), INTER, self.gen)
            ids = torch.randint(
                -3, experts, (tokens, TOP_K), generator=self.gen, device="cuda"
            )
            ids = ids.clamp_min(-1).to(torch.int32).contiguous()
            h = (
                torch.randn(routes, 2 * INTER, generator=self.gen, device="cuda") * 2
            ).bfloat16()
            a, q = gguf_moe_cold_swiglu_q8(h, ids.view(-1), LIMIT)
            s, e, p = hc._mmq_align(ids, 4, experts)
            args = (s, e, p, qtype, HIDDEN, 1, routes, 4)
            flat = ids.view(-1)
            active = flat >= 0
            inside = (flat >= lo) & (flat < hi)
            own = gguf_moe_vec_multi(a, w, *args)
            full = gguf_moe_vec_multi(a, w, *args, quantized_input=q)
            self.assertTrue(torch.equal(full[active], own[active]), f"{qtype}: q8")
            part = gguf_moe_vec_multi(
                a,
                w[lo:hi].contiguous(),
                *args,
                quantized_input=q,
                expert_range=(lo, hi),
                out=torch.full_like(full, 7.0),
            )
            self.assertTrue(torch.equal(part[inside], full[inside]), f"{qtype}")
            self.assertTrue(bool((part[~inside] == 7.0).all()), f"{qtype}: others")

    @torch.inference_mode()
    def test_multi_route_template_off_256(self):
        """The multi-route template at a width that is not whole 256-value steps (Q4_0
        at 288 values): its kernel walks the blocks of a row with a bound, as the
        vector kernel does, so the rows are the vector kernel's."""
        experts, tokens, k, n = 5, 7, 288, 64
        w = packed_rows(Q4_0, (experts, n), k, self.gen)
        x = torch.randn(tokens, k, generator=self.gen, device="cuda").bfloat16()
        ids = torch.randint(
            0, experts, (tokens, TOP_K), generator=self.gen, device="cuda"
        ).to(torch.int32)
        want = gguf_moe_a8_vec(x, w, ids, TOP_K, Q4_0, n, tokens)
        s, e, p = hc._mmq_align(ids, 4, experts)
        got = gguf_moe_vec_multi(x, w, s, e, p, Q4_0, n, TOP_K, tokens, 4)
        self.assertTrue(torch.equal(got, want))


@contextlib.contextmanager
def recorded_launches(store):
    """Each projection the cold call makes for all its groups in one launch, as its
    path ('vec', 'vecm' or 'staged')."""

    def vector(path, *args, _real=hc._fused_project, **kwargs):
        if path != "staged":  # the staged one is recorded below
            store.append(path)
        return _real(path, *args, **kwargs)

    def staged(*args, _real=hc._mmq_staged_fused_project, **kwargs):
        store.append("staged")
        return _real(*args, **kwargs)

    with (
        patch.object(hc, "_fused_project", vector),
        patch.object(hc, "_mmq_staged_fused_project", staged),
    ):
        yield


TWO_TYPES = (("iq2s", IQ2_S, 12), ("iq3ks", IQ3_KS, 8))
THREE_TYPES = (("iq3ks", IQ3_KS, 8), ("iq2kt", IQ2_KT, 8), ("iq1kt", IQ1_KT, 6))
FOUR_TYPES = (
    ("iq2s", IQ2_S, 8),
    ("iq3ks", IQ3_KS, 6),
    ("iq2kt", IQ2_KT, 6),
    ("iq1kt", IQ1_KT, 4),
)


class TestColdCallOneLaunchGPU(TestColdCallCasesGPU):
    """One launch a projection for all the cold groups of a layer, on the vector
    kernels' paths and on the staged MMQ, for the types the fused kernels are built
    for."""

    test_two_block_sizes_in_one_call = None
    test_staged_and_wide_groups_on_one_alignment = None
    test_multi_and_single_route_groups_aligned_by_the_split = None
    test_iq3_k_and_a_group_of_two_types = None
    test_multi_route_range_with_the_fused_q8_rows = None
    test_multi_route_template_off_256 = None

    # the poison run, the prefill plan and the graph replays of the class above
    POISON_SPECS = (TWO_TYPES, THREE_TYPES, FOUR_TYPES)
    GRAPH_SPECS = (TWO_TYPES, THREE_TYPES, FOUR_TYPES)
    PREFILL_SPECS = (TWO_TYPES, THREE_TYPES, FOUR_TYPES)

    @torch.inference_mode()
    def test_rows_and_outputs(self):
        """At every token count, with and without the route split's grouping, folded
        and plain: the output and the rows of the cold routes are those of the
        one-type layers. Both projections go in one launch: the one-route kernel at 1
        and 2 tokens, the multi-route one from 3, the staged MMQ above the MMQ
        threshold (the compact rows, and the dense layout with the compact rows off).
        With the switch off every group launches its own, with the same bits."""
        for spec in (TWO_TYPES, THREE_TYPES, FOUR_TYPES):
            layer = self._layer(spec)
            singles = [
                one_type(g, *pair)
                for g, pair in zip(layer.groups, layer.group_weights())
            ]
            for tokens in (1, 2, 3, 6, 18, 54, 64, 65, 150, 2048):
                x, topk, w, base, *remaps = self._inputs(tokens, layer.num_cold)
                _, ref_ids = moe_hc._split_kernel(topk, *remaps)
                rows_want = self._reference_rows(layer, singles, x, ref_ids, w)
                # the sum weights its rows in place: on a copy
                want = hc._weight_and_sum(rows_want.clone(), w, ref_ids, tokens, TOP_K)
                path = "vec" if tokens < 3 else "vecm" if tokens <= 64 else "staged"
                for split_align, fold, one_launch, compact in (
                    (s, f, o, c)
                    for s in (False, True)
                    for f in (False, True)
                    for o in (True, False)
                    for c in ((True, False) if path == "staged" else (True,))
                ):
                    ids, aligned = self._split(layer, topk, remaps, split_align)
                    flat = ids.reshape(-1)
                    label = (
                        f"{[g[0] for g in spec]} T={tokens} {split_align} {fold} "
                        f"{one_launch} {compact}"
                    )
                    launches, sums = [], []
                    into = base.clone() if fold else None
                    with (
                        envs.SGLANG_HOTCOLD_GROUP_FUSED.override(one_launch),
                        envs.SGLANG_HOTCOLD_PREFILL_COMPACT.override(compact),
                        recorded_launches(launches),
                        recorded_sums(sums),
                    ):
                        got = layer(x, w, ids, fold_into=into, aligned=aligned)
                    expect = base.clone().add_(want) if fold else want
                    self.assertTrue(torch.equal(got, expect), f"{label}: output")
                    self.assertEqual(launches, [path, path] if one_launch else [])
                    ((name, y),) = sums
                    self.assertEqual(
                        name == "_compact_weight_and_sum", path == "staged" and compact
                    )
                    if name != "_compact_weight_and_sum":
                        self.assertTrue(
                            torch.equal(y[flat >= 0], rows_want[flat >= 0]),
                            f"{label}: route rows",
                        )
                print(f"one launch {[g[0] for g in spec]} T={tokens}: {path}: equal")

    def test_a_one_group_layer_and_other_types_keep_their_launches(self):
        """The one launch is for layers of several groups whose types the fused
        kernels are built for, all on one of their paths; anything else keeps a launch
        a group."""
        vecm, vec, staged = ("vecm", 4), ("vec", 0), ("staged", 64)
        self.assertEqual(hc.select_group_fused((vecm, vecm), (IQ2_S, IQ3_KS)), "vecm")
        self.assertEqual(hc.select_group_fused((vec, vec, vec), (156, 153, 158)), "vec")
        self.assertEqual(
            hc.select_group_fused((staged, staged), (IQ2_S, IQ3_KS)), "staged"
        )
        self.assertIsNone(hc.select_group_fused((vecm,), (IQ2_S,)))
        self.assertIsNone(hc.select_group_fused((vecm, vec), (IQ2_S, IQ3_KS)))
        self.assertIsNone(hc.select_group_fused((vecm, vecm), (IQ2_S, IQ4_KS)))
        self.assertIsNone(hc.select_group_fused((staged, staged), (IQ2_S, IQ3_K)))
        self.assertIsNone(hc.select_group_fused((("mmq", 16),) * 2, (IQ2_S, IQ3_KS)))
        self.assertIsNone(hc.select_group_fused((("wide", 64),) * 2, (IQ2_S, IQ3_KS)))
        with envs.SGLANG_HOTCOLD_GROUP_FUSED.override(False):
            self.assertIsNone(hc.select_group_fused((vecm, vecm), (IQ2_S, IQ3_KS)))
            self.assertIsNone(hc.select_group_fused((staged, staged), (IQ2_S, IQ3_KS)))

    @torch.inference_mode()
    def test_ops_against_the_one_tensor_ops(self):
        """The ops on three tensors that hold the experts 2 to 16 of 20: the rows of a
        tensor's routes are the one-tensor op's on that tensor, the rows of the
        experts below and above are not written; a negative route is written zero by
        the one-route op; a block of routes with a hole in it gives the same rows."""
        experts, tokens, first = 20, 7, 2
        routes = tokens * TOP_K
        types = (IQ3_KS, IQ2_S, IQ1_KT)
        ranges = ((2, 7), (7, 12), (12, 17))
        weights = [
            packed_rows(t, (hi - lo, HIDDEN), INTER, self.gen)
            for t, (lo, hi) in zip(types, ranges)
        ]
        ids = torch.randint(
            -3, experts, (tokens, TOP_K), generator=self.gen, device="cuda"
        )
        flat = ids.clamp_min(-1).to(torch.int32).view(-1, 1).contiguous()
        a = (
            torch.randn(routes, INTER, generator=self.gen, device="cuda") * 2
        ).bfloat16()
        ids1 = flat.view(-1)
        inside = (ids1 >= ranges[0][0]) & (ids1 < ranges[-1][1])

        def untouched():
            return torch.full((routes, HIDDEN), 7.0, device="cuda").bfloat16()

        def written_by(sorted_ids):
            written = torch.zeros_like(inside)
            written[sorted_ids[(sorted_ids >= 0) & (sorted_ids < routes)].long()] = True
            return written & inside

        one = gguf_moe_vec_fused(
            a,
            weights,
            types,
            flat,
            1,
            HIDDEN,
            routes,
            first_expert=first,
            out=untouched(),
        )
        want = untouched()
        for w, t, r in zip(weights, types, ranges):
            gguf_moe_a8_vec(a, w, flat, 1, t, HIDDEN, routes, expert_range=r, out=want)
        self.assertTrue(torch.equal(one, want), "one-route op")
        self.assertTrue(bool((one[ids1 < 0] == 0).all()))
        self.assertTrue(bool((one[(ids1 >= 0) & ~inside] == 7.0).all()))
        self.assertGreater(int(((ids1 >= 0) & ~inside).sum()), 0)

        s, e, p = hc._mmq_align(flat, 4, experts)
        holed = s.clone()
        blocks = holed.view(-1, 4)
        # a hole in every block of several routes: its first route becomes padding
        several = (blocks[:, 1] >= 0) & (blocks[:, 1] < routes)
        blocks[several, 0] = routes
        self.assertGreater(int(several.sum()), 0)
        for name, sorted_ids in (("aligned", s), ("with holes", holed)):
            multi = gguf_moe_vec_multi_fused(
                a,
                weights,
                types,
                sorted_ids,
                e,
                p,
                HIDDEN,
                1,
                routes,
                4,
                first_expert=first,
                out=untouched(),
            )
            want = untouched()
            for w, t, r in zip(weights, types, ranges):
                gguf_moe_vec_multi(
                    a,
                    w,
                    sorted_ids,
                    e,
                    p,
                    t,
                    HIDDEN,
                    1,
                    routes,
                    4,
                    expert_range=r,
                    out=want,
                )
            self.assertTrue(torch.equal(multi, want), f"multi-route op, {name}")
            written = written_by(sorted_ids)
            self.assertTrue(bool((multi[~written] == 7.0).all()), name)
            self.assertTrue(torch.equal(multi[written], one[written]), name)

        # the staged MMQ at both block sizes: the dense output of its one-tensor launches
        for wide in (32, 64):
            s, e, p = hc._mmq_align(flat, wide, experts)
            staged = gguf_moe_mmq_staged_fused(
                a,
                weights,
                types,
                s,
                e,
                p,
                HIDDEN,
                1,
                routes,
                wide,
                first_expert=first,
                out=untouched(),
            )
            want = untouched()
            for w, t, r in zip(weights, types, ranges):
                gguf_moe_mmq_staged(
                    a, w, s, e, p, t, HIDDEN, 1, routes, wide, expert_range=r, out=want
                )
            self.assertTrue(torch.equal(staged, want), f"staged op, {wide}")
            self.assertTrue(bool((staged[~written_by(s)] == 7.0).all()), f"{wide}")


IQ3KS_THEN_IQ2S = (("iq3ks", IQ3_KS, 8), ("iq2s", IQ2_S, 12))


class TestColdCallOneLaunchMoreGPU(TestColdCallOneLaunchGPU):
    """The one launch in the layer beside what the class above runs: one projection
    in one launch and the other a launch a group in the same call, the staged MMQ at
    32 routes a block, the multi-route kernel at 2 and 8 routes a block, and IQ3_KS
    before IQ2_S (also at 156 and 22 slots), with the launches recorded and the rows
    of the routes compared, not only the sums."""

    test_poisoned_buffers = test_default_prefill_plan = None
    test_graph_replay_at_the_decode_buckets = test_rows_and_outputs = None
    test_a_one_group_layer_and_other_types_keep_their_launches = None
    test_ops_against_the_one_tensor_ops = None

    @torch.inference_mode()
    def _one_launch_case(self, spec, tokens_list, block_of, fused):
        """The output and the rows of the cold routes against the one-type layers at
        each token count, with and without the route split's grouping, folded and
        plain, the switch on and off, and on the staged path the compact rows on and
        off. ``block_of``: tokens -> (path, block) every group takes; ``fused``: the
        projections in one launch when the switch is on."""
        layer = self._layer(spec)
        singles = [
            one_type(g, *pair) for g, pair in zip(layer.groups, layer.group_weights())
        ]
        for tokens in tokens_list:
            path, block = block_of(tokens)
            self.assertEqual(
                hc.select_cold_group_paths(tokens, layer.groups, top_k=TOP_K),
                ((path, block),) * len(spec),
            )
            x, topk, w, base, *remaps = self._inputs(tokens, layer.num_cold)
            _, ref_ids = moe_hc._split_kernel(topk, *remaps)
            rows_want = self._reference_rows(layer, singles, x, ref_ids, w)
            want = hc._weight_and_sum(rows_want.clone(), w, ref_ids, tokens, TOP_K)
            for split_align, fold, one_launch, compact in (
                (s, f, o, c)
                for s in (False, True)
                for f in (False, True)
                for o in (True, False)
                for c in ((True, False) if path == "staged" else (True,))
            ):
                ids, aligned = self._split(layer, topk, remaps, split_align)
                flat = ids.reshape(-1)
                label = (
                    f"{[g[0] for g in spec]} T={tokens} {path} {block} "
                    f"{split_align} {fold} {one_launch} {compact}"
                )
                launches, sums = [], []
                into = base.clone() if fold else None
                with (
                    envs.SGLANG_HOTCOLD_GROUP_FUSED.override(one_launch),
                    envs.SGLANG_HOTCOLD_PREFILL_COMPACT.override(compact),
                    recorded_launches(launches),
                    recorded_sums(sums),
                ):
                    got = layer(x, w, ids, fold_into=into, aligned=aligned)
                expect = base.clone().add_(want) if fold else want
                self.assertTrue(torch.equal(got, expect), f"{label}: output")
                self.assertEqual(
                    launches, [path] * fused if one_launch else [], f"{label}"
                )
                ((name, y),) = sums
                if name == "_compact_weight_and_sum":
                    # the compact rows hold the cold routes in route order
                    n = int((flat >= 0).sum())
                    rows = y[:n]
                else:
                    rows = y[flat >= 0]
                self.assertTrue(
                    torch.equal(rows, rows_want[flat >= 0]), f"{label}: route rows"
                )
            print(
                f"one launch {[g[0] for g in spec]} T={tokens}: {path} {block}: equal"
            )

    @staticmethod
    def _default_block(tokens):
        if tokens < 3:
            return "vec", 0
        return ("vecm", 4) if tokens <= 64 else ("staged", 64)

    def test_one_projection_in_one_launch_the_other_a_launch_a_group(self):
        """IQ2_S + IQ3_K/IQ2_S: the gate/up types (IQ2_S, IQ3_K) have no fused
        kernel, the down types (IQ2_S, IQ2_S) do: the down projection alone is one
        launch, in the same call as the gate/up projection's launch a group."""
        spec = (("iq2s", IQ2_S, 12), ("iq3k-iq2s", IQ3_K, IQ2_S, 8))
        self._one_launch_case(spec, (1, 6, 150), self._default_block, fused=1)

    def test_staged_at_32_routes_a_block(self):
        """The staged MMQ at 32 routes a block through the layer (compact rows and
        counted input, and the dense layout)."""
        with envs.SGLANG_HOTCOLD_MMQ_STAGED.override(32):
            for spec in (TWO_TYPES, IQ3KS_THEN_IQ2S, THREE_TYPES):
                self._one_launch_case(
                    spec, (65, 150, 2048), lambda t: ("staged", 32), fused=2
                )

    def test_multi_route_at_2_and_8_routes_a_block(self):
        for routes in (2, 8):
            with envs.SGLANG_HOTCOLD_VECM_ROUTES.override(routes):
                for spec in (TWO_TYPES, IQ3KS_THEN_IQ2S, THREE_TYPES):
                    self._one_launch_case(
                        spec,
                        (3, 6, 18, 54, 64),
                        lambda t, r=routes: ("vecm", r),
                        fused=2,
                    )

    def test_iq3ks_then_iq2s(self):
        """IQ3_KS's slots before IQ2_S's, as a checkpoint orders them: both
        projections in one launch on every path, at the test's slot counts and at
        156 and 22 slots."""
        tokens = (1, 2, 3, 6, 8, 18, 54, 64, 65, 150, 2048)
        for spec in (
            IQ3KS_THEN_IQ2S,
            (("iq3ks", IQ3_KS, 156), ("iq2s", IQ2_S, 22)),
        ):
            self._one_launch_case(spec, tokens, self._default_block, fused=2)

    @torch.inference_mode()
    def test_groups_out_of_order_or_apart_keep_a_launch_a_group(self):
        """cold_moe_groups given groups whose slot ranges do not follow each other
        from the first one up (the ranges reversed; a gap between them): the one
        launch, which finds a route's tensor from the first group's first expert and
        the tensors' shapes, is not taken, and the launches a group (each with its
        own range) give the one-type layers' rows, compact rows on and off."""
        layer = self._layer(IQ3KS_THEN_IQ2S)
        a, b = layer.groups
        pa, pb = layer.group_weights()
        moved = ColdGroupSlots(b.name, b.w13_type, b.w2_type, b.lo + 3, b.hi + 3)
        cases = (
            ("reversed", ((b, pb), (a, pa)), None),
            ("gap", ((a, pa), (moved, pb)), (a.hi, moved.lo)),
        )
        for name, pairs, skip in cases:
            groups = tuple(g for g, _ in pairs)
            weights = tuple(pair for _, pair in pairs)
            singles = [one_type(g, *pair) for g, pair in pairs]
            num_cold = max(g.hi for g in groups)
            for tokens in (1, 6, 150, 2048):
                x, topk, w, base, *remaps = self._inputs(tokens, num_cold, skip)
                _, ids = moe_hc._split_kernel(topk, *remaps)
                plans = hc.select_cold_group_paths(tokens, groups, top_k=TOP_K)
                # without the ranges' check these would be one launch
                self.assertIsNotNone(
                    hc.select_group_fused(plans, [g.w13_type for g in groups])
                )
                merged = None
                for g, single in zip(groups, singles):
                    local = torch.where(
                        (ids >= g.lo) & (ids < g.hi), ids - g.lo, -1
                    ).to(torch.int32)
                    rows = hc.cold_moe(
                        x,
                        single.w13_qweight,
                        single.w2_qweight,
                        w,
                        local,
                        g.w13_type,
                        g.w2_type,
                        LIMIT,
                        rows_only=True,
                    )
                    mask = (local >= 0).view(-1, 1)
                    merged = rows if merged is None else torch.where(mask, rows, merged)
                want = hc._weight_and_sum(merged, w, ids, tokens, TOP_K)
                for compact in (True, False):
                    launches = []
                    with (
                        envs.SGLANG_HOTCOLD_PREFILL_COMPACT.override(compact),
                        recorded_launches(launches),
                    ):
                        got = hc.cold_moe_groups(
                            x, groups, weights, None, w, ids, LIMIT
                        )
                    label = f"{name} T={tokens} {plans} {compact}"
                    self.assertTrue(torch.equal(got, want), f"{label}: output")
                    self.assertEqual(launches, [], label)
                print(f"groups {name} T={tokens}: {plans}: a launch a group, equal")
            for proj in (0, 1):
                self.assertFalse(
                    hc._groups_in_one_range(groups, [p[proj] for p in weights])
                )
        self.assertTrue(hc._groups_in_one_range(layer.groups, [p[0] for p in (pa, pb)]))


if __name__ == "__main__":
    unittest.main()
