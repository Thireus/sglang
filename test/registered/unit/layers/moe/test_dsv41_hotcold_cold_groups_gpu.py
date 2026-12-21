"""A cold tier in groups of its own ggml types (format dsv41-hotcold/2) on the GPU.

``cold_moe_groups`` runs each group on the kernels a one-type layer of that type
chooses, up to the projected rows, and the route weights and the sum over top-k once.
At DeepSeek-V4.1-Flash's widths (hidden 5120, moe_intermediate 2304), top-k 6, on
1, 6, 54, 200 and 2048 tokens (the vector kernel, the multi-route vector kernel, the
MoE MMQ kernel and its staged build), with and without the sum folded into a hot output:

* the rows a group's call keeps (``rows_only``) are those of a one-type layer of the
  group's type: that layer's own output on the group's routes is the weighted sum of
  them, bit for bit;
* the layer's output is the weighted sum of the merged rows of its groups, bit for bit
  (IQ2_S + IQ4_KS, and IQ2_S + IQ4_KS + IQ1_KT);
* two groups of one type give the one-group layer's output bit for bit (IQ2_S split
  in two);
* one CUDA graph captured and replayed on new inputs gives the eager output.
"""

import math
import unittest

import torch

from sglang.srt.layers.quantization import hotcold as hc
from sglang.srt.model_loader.hotcold_manifest import ColdGroupSlots
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=300, stage="nightly", runner_config="1-gpu-large")

HIDDEN, INTER, TOP_K = 5120, 2304, 6
LIMIT = 10.0
IQ2_S, IQ4_KS, IQ1_KT = 22, 144, 158
TOKENS = (1, 6, 54, 200, 2048)
# ggml type -> (row header bytes, bytes a 256 values)
LAYOUT = {IQ2_S: (0, 82), IQ4_KS: (4, 136), IQ1_KT: (4, 56)}


def packed_rows(qtype, shape, k, gen):
    """Random valid rows: random bytes with a finite scale in each scale field (the
    block's half for IQ2_S, the row's float for IQ4_KS and IQ1_KT)."""
    meta, block = LAYOUT[qtype]
    rb = meta + k // 256 * block
    packed = torch.randint(
        0, 256, (*shape, rb), dtype=torch.uint8, device="cuda", generator=gen
    )
    flat = packed.view(-1, rb)
    n = flat.shape[0]
    lo, hi = (1e-5, 1e-4) if meta == 4 else (1e-4, 1e-3)
    if meta == 4:
        u = torch.rand(n, generator=gen, device="cuda")
        d = torch.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
        flat[:, 0:4] = d.float().view(torch.uint8).view(n, 4)
    else:
        blocks = k // 256
        u = torch.rand(n * blocks, generator=gen, device="cuda")
        d = torch.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
        half = d.to(torch.float16).view(torch.uint8)
        flat.view(n, blocks, block)[..., 0:2] = half.view(n, blocks, 2)
    return packed


def groups_of(spec):
    """((name, type, count), ...) -> ColdGroupSlots with contiguous slot ranges."""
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


class TestColdGroupsGPU(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.gen = torch.Generator(device="cuda").manual_seed(2026)

    def _layer(self, spec):
        groups = groups_of(spec)
        num_cold = groups[-1].hi
        layer = hc.ColdGGUFExperts(
            num_cold=num_cold,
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

    def _inputs(self, tokens, num_cold):
        x = (
            torch.randn(tokens, HIDDEN, generator=self.gen, device="cuda") * 0.5
        ).bfloat16()
        # routes over 3 x num_cold experts: about a third cold, the rest hot (-1)
        ids = torch.randint(
            -2 * num_cold, num_cold, (tokens, TOP_K), generator=self.gen, device="cuda"
        )
        ids = ids.clamp_min(-1).to(torch.int32)
        w = (
            torch.rand(tokens, TOP_K, generator=self.gen, device="cuda") + 0.05
        ).bfloat16()
        base = (
            torch.randn(tokens, HIDDEN, generator=self.gen, device="cuda") * 0.1
        ).bfloat16()
        return x, ids, w, base

    @torch.inference_mode()
    def _check_against_one_type_layers(self, spec):
        layer = self._layer(spec)
        singles = [
            one_type(g, *pair) for g, pair in zip(layer.groups, layer.group_weights())
        ]
        for tokens in TOKENS:
            x, ids, w, base = self._inputs(tokens, layer.num_cold)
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
                # the one-type layer's own output on the group's routes is their sum
                own = single(x, w, local)
                self.assertTrue(
                    torch.equal(
                        own, hc._weight_and_sum(rows.clone(), w, local, tokens, TOP_K)
                    ),
                    f"{spec} T={tokens} group {g.name}: rows_only rows differ from the layer's",
                )
                mask = (local >= 0).view(-1, 1)
                merged = rows if merged is None else torch.where(mask, rows, merged)
            want = hc._weight_and_sum(merged, w, ids, tokens, TOP_K)
            got = layer(x, w, ids)
            self.assertTrue(torch.equal(got, want), f"{spec} T={tokens}: output")
            folded = layer(x, w, ids, fold_into=base.clone())
            self.assertTrue(
                torch.equal(folded, base.clone().add_(want)), f"{spec} T={tokens}: fold"
            )
            kernels = [
                hc.select_cold_kernel(tokens, g.w13_type, g.w2_type)
                for g in layer.groups
            ]
            print(
                f"cold groups {[s[0] for s in spec]} T={tokens}: kernels {kernels}: equal"
            )

    def test_two_groups(self):
        self._check_against_one_type_layers((("iq2s", IQ2_S, 12), ("iq4ks", IQ4_KS, 8)))

    def test_three_groups(self):
        self._check_against_one_type_layers(
            (("iq2s", IQ2_S, 10), ("iq4ks", IQ4_KS, 6), ("iq1kt", IQ1_KT, 6))
        )

    @torch.inference_mode()
    def test_one_type_in_two_groups_is_the_one_group_layer(self):
        layer = self._layer((("a", IQ2_S, 7), ("b", IQ2_S, 5)))
        (wa13, wa2), (wb13, wb2) = layer.group_weights()
        whole = one_type(
            ColdGroupSlots("g0", IQ2_S, IQ2_S, 0, 12),
            torch.cat([wa13.data, wb13.data]),
            torch.cat([wa2.data, wb2.data]),
        )
        for tokens in TOKENS:
            x, ids, w, base = self._inputs(tokens, 12)
            self.assertTrue(
                torch.equal(layer(x, w, ids), whole(x, w, ids)), f"T={tokens}"
            )
            self.assertTrue(
                torch.equal(
                    layer(x, w, ids, fold_into=base.clone()),
                    whole(x, w, ids, fold_into=base.clone()),
                ),
                f"T={tokens} fold",
            )

    @torch.inference_mode()
    def test_graph_replay(self):
        layer = self._layer(
            (("iq2s", IQ2_S, 12), ("iq4ks", IQ4_KS, 8), ("iq1kt", IQ1_KT, 4))
        )
        for tokens in (6, 200):
            x, ids, w, base = self._inputs(tokens, layer.num_cold)
            out_buf = base.clone()
            layer(x, w, ids, fold_into=out_buf.clone())  # warm-up: builds, allocator
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = layer(x, w, ids, fold_into=out_buf)
            x2, ids2, w2, base2 = self._inputs(tokens, layer.num_cold)
            x.copy_(x2)
            ids.copy_(ids2)
            w.copy_(w2)
            out_buf.copy_(base2)
            graph.replay()
            eager = layer(x, w, ids, fold_into=base2.clone())
            self.assertTrue(torch.equal(out, eager), f"T={tokens}: replay")


if __name__ == "__main__":
    unittest.main()
