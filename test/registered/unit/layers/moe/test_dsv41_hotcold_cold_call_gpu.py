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
  layout with the block sums, IQ4_KS has the other), and the kernel's refusal of a
  shared scratch whose layout is not its type's.
"""

import math
import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.moe import gguf_moe_mmq as mmq_op
from sglang.kernels.ops.moe.gguf_moe_mmq import gguf_moe_mmq
from sglang.kernels.ops.moe.gguf_moe_vec import (
    gguf_moe_a8_vec,
    gguf_moe_a8_vec_quantize,
)
from sglang.srt.layers.moe import hotcold as moe_hc
from sglang.srt.layers.quantization import hotcold as hc
from sglang.srt.model_loader.hotcold_manifest import ColdGroupSlots
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=300, stage="nightly", runner_config="1-gpu-large")

HIDDEN, INTER, TOP_K = 5120, 2304, 6
LIMIT = 10.0
Q4_0, Q4_K, Q5_K, IQ2_S, IQ4_KS, IQ2_KT, IQ3_KS, IQ1_KT = (
    2,
    12,
    13,
    22,
    144,
    153,
    156,
    158,
)
TOKENS = (1, 6, 18, 54, 150, 2048)
# ggml type -> (row header bytes, values a block, bytes a block, offsets of a block's half scales)
LAYOUT = {
    Q4_0: (0, 32, 18, (0,)),
    Q4_K: (0, 256, 144, (0, 2)),
    Q5_K: (0, 256, 176, (0, 2)),
    IQ2_S: (0, 256, 82, (0,)),
    IQ4_KS: (4, 256, 136, ()),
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

    if meta == 4:
        flat[:, 0:4] = scales(n, 1e-5, 1e-4).float().view(torch.uint8).view(n, 4)
    elif meta == 2:
        flat[:, 0:2] = scales(n, 1e-4, 1e-3).half().view(torch.uint8).view(n, 2)
    body = flat[:, meta:].view(n, blocks, block)
    for at in halves:
        half = scales(n * blocks, 1e-4, 1e-3).half().view(torch.uint8)
        body[..., at : at + 2] = half.view(n, blocks, 2)
    return packed


def groups_of(spec):
    out, lo = [], 0
    for name, t, count in spec:
        out.append(ColdGroupSlots(name, t, t, lo, lo + count))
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
        return hc._weight_and_sum(merged, w, ids, x.shape[0], TOP_K)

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
            hc.select_cold_group_paths(6, layer.groups), (("vecm", 4), ("vec", 0))
        )
        self.assertEqual(
            hc.select_cold_group_paths(150, layer.groups),
            (("staged", 64), ("mmq", 16)),
        )
        self.assertEqual(layer.decode_align_block(6), 4)

    def test_iq3ks_iq2kt_iq1kt(self):
        self._check((("iq3ks", IQ3_KS, 8), ("iq2kt", IQ2_KT, 8), ("iq1kt", IQ1_KT, 6)))

    def test_classic_control_q4_0(self):
        self._check((("iq3ks", IQ3_KS, 8), ("q40", Q4_0, 6)))

    def test_iq2s_after_another_type(self):
        # IQ2_S's fast paths take no expert range yet: off slot 0 the layer runs its
        # groups one after the other where IQ2_S takes one of them
        layer = self._check((("iq3ks", IQ3_KS, 6), ("iq2s", IQ2_S, 10)))
        self.assertEqual(
            hc.select_cold_group_paths(1, layer.groups), (("vec", 0), ("vec", 0))
        )
        self.assertIsNone(hc.select_cold_group_paths(6, layer.groups))
        self.assertEqual(layer.decode_align_block(6), 0)

    def test_group_without_routes(self):
        self._check(
            (("iq2s", IQ2_S, 8), ("iq2kt", IQ2_KT, 6), ("iq1kt", IQ1_KT, 6)),
            skip_group=1,
        )

    def test_two_activation_layouts(self):
        layer = self._check(
            (("q4k", Q4_K, 8), ("iq4ks", IQ4_KS, 6), ("q5k", Q5_K, 6)),
            tokens_list=(65, 150, 2048),
        )
        for tokens in (65, 150, 2048):
            plans = hc.select_cold_group_paths(tokens, layer.groups)
            self.assertEqual([p for p, _ in plans], ["mmq", "mmq", "mmq"])
        self.assertEqual(
            [mmq_op.gguf_moe_mmq_layout(t) for t in (Q4_K, IQ4_KS, Q5_K)],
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


if __name__ == "__main__":
    unittest.main()
