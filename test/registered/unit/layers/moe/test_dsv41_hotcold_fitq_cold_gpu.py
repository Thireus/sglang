"""Cold experts in FITQ's 2-bit code in a hot/cold layer, on the GPU: the layer's one cold
call (quantization/hotcold_fitq.py) at DeepSeek-V4.1-Flash's widths, top-k 6.

* Beside IQ3_NT and IQ1_KT, with the 2-bit group last and between the two, beside IQ3_KS
  and IQ2_S, and beside a type its launches do not take (IQ4_KS): the output is the
  weighted sum of the rows one-type layers of each group give, bit for bit, on every path
  (one route a block of threads at 1 and 2 tokens, several from 3, the tensor cores above
  the MMQ threshold), folded and plain, with and without the route split's grouping, the
  one launch for all groups on and off, the compact prompt rows on and off.
* A layer of the 2-bit code alone: the rows of every path are the same bits, and close to
  the product with the dequantised matrices.
* The call's buffers filled with NaN, graph replays on new inputs, no module loaded by a
  call.
"""

import unittest
from unittest.mock import patch

import numpy as np
import test_dsv41_hotcold_cold_call_gpu as cold_call
import torch
from test_dsv41_hotcold_nt_cold_gpu import packed_rows as nt_packed_rows

from sglang.kernels.jit.utils.compile import cache as jit_cache
from sglang.srt.environ import envs
from sglang.srt.layers.moe import hotcold as moe_hc
from sglang.srt.layers.quantization import hotcold as hc
from sglang.srt.model_loader import fitq
from sglang.srt.model_loader.fitq import FITQ_2BIT
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels import fitq_reference as ref

register_cuda_ci(est_time=200, stage="nightly", runner_config="1-gpu-large")

IQ2_S, IQ4_KS, IQ3_KS, IQ1_KT, IQ3_NT = 22, 144, 156, 158, 172
HIDDEN, INTER, TOP_K = cold_call.HIDDEN, cold_call.INTER, cold_call.TOP_K
LAST = (("iq3nt", IQ3_NT, 8), ("iq1kt", IQ1_KT, 6), ("fitq2", FITQ_2BIT, 6))
MIDDLE = (("iq3nt", IQ3_NT, 8), ("fitq2", FITQ_2BIT, 6), ("iq1kt", IQ1_KT, 6))
FIRST = (("fitq2", FITQ_2BIT, 6), ("iq3ks", IQ3_KS, 6), ("iq2s", IQ2_S, 8))
APART = (("iq4ks", IQ4_KS, 8), ("fitq2", FITQ_2BIT, 8))
TOKENS = (1, 2, 3, 6, 54, 65, 150, 2048)


def packed_rows(qtype, shape, k, gen):
    """cold_call.packed_rows with the nibble trellis types and the 2-bit code: a tensor of
    2 * INTER rows is gate and up, whose matrices share their input signs."""
    if qtype != FITQ_2BIT:
        return nt_packed_rows(qtype, shape, k, gen)
    experts, rows = shape
    if rows != 2 * INTER:
        return ref.random_matrices(experts, rows, k, gen)
    signs = torch.rand(k, generator=gen, device="cuda") < 0.5
    parts = [ref.random_matrices(experts, INTER, k, gen, signs) for _ in range(2)]
    return torch.cat(parts, 1)


class TestColdFitqGPU(cold_call.TestColdCallGPU):
    test_iq2s_iq3ks = test_iq3ks_iq2kt_iq1kt = test_classic_control_q4_0 = None
    test_iq2s_after_another_type = test_group_without_routes = None
    test_two_activation_layouts = test_expert_range = test_graph_replay = None
    test_shared_scratch_of_another_layout_is_refused = None

    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(cold_call, "packed_rows", packed_rows))

    @torch.inference_mode()
    def _case(self, spec, switches=((1, 1, 1), (0, 1, 1), (1, 0, 1), (1, 1, 0))):
        layer = self._layer(spec)
        singles = [
            cold_call.one_type(g, *pair)
            for g, pair in zip(layer.groups, layer.group_weights())
        ]
        for tokens in TOKENS:
            x, topk, w, base, *remaps = self._inputs(tokens, layer.num_cold)
            _, ids = moe_hc._split_kernel(topk, *remaps)
            want = self._reference(layer, singles, x, ids, w)
            for split_align in (False, True):
                for fused, compact, fold in switches:
                    label = f"{[s[0] for s in spec]} T={tokens} {split_align} "
                    label += f"{fused} {compact} {fold}"
                    with (
                        envs.SGLANG_HOTCOLD_GROUP_FUSED.override(bool(fused)),
                        envs.SGLANG_HOTCOLD_PREFILL_COMPACT.override(bool(compact)),
                        envs.SGLANG_HOTCOLD_DECODE_SUM_FOLD.override(bool(fold)),
                    ):
                        got = self._cold(layer, x, topk, w, remaps, None, split_align)
                        into = base.clone()
                        same = self._cold(layer, x, topk, w, remaps, into, split_align)
                    self.assertTrue(torch.equal(got, want), f"{label}: output")
                    self.assertIs(same, into)
                    self.assertTrue(torch.equal(into, base.add(want)), f"{label}: fold")
            plans = hc.select_cold_group_paths(tokens, layer.groups, top_k=TOP_K)
            print(f"cold call {[s[0] for s in spec]} T={tokens}: {plans}: equal")
        return layer

    def test_last_beside_iq3nt_and_iq1kt(self):
        layer = self._case(LAST)
        self.assertEqual(layer.decode_align_block(6), 4)

    def test_between_iq3nt_and_iq1kt(self):
        self._case(MIDDLE)

    def test_first_beside_iq3ks_and_iq2s(self):
        self._case(FIRST, switches=((1, 1, 1),))

    def test_beside_a_type_on_its_own_kernels(self):
        self._case(APART, switches=((1, 1, 1),))

    @torch.inference_mode()
    def test_16_routes_a_block(self):
        """The prompt path with the staged and the wide-block kernels switched off."""
        layer = self._layer(LAST)
        for tokens in (65, 150, 2048):
            x, topk, w, base, *remaps = self._inputs(tokens, layer.num_cold)
            want = self._cold(layer, x, topk, w, remaps, base.clone(), False)
            with (
                envs.SGLANG_HOTCOLD_MMQ_STAGED.override(0),
                envs.SGLANG_HOTCOLD_MMQ_WIDE.override(0),
            ):
                plans = hc.select_cold_group_paths(tokens, layer.groups, top_k=TOP_K)
                self.assertEqual(plans, (("mmq", 16),) * 3)
                got = self._cold(layer, x, topk, w, remaps, base.clone(), False)
            self.assertTrue(torch.equal(got, want), f"T={tokens}")

    @torch.inference_mode()
    def test_a_layer_of_the_2_bit_code(self):
        (group,) = cold_call.groups_of((("fitq2", FITQ_2BIT, 10),))
        w13 = packed_rows(FITQ_2BIT, (10, 2 * INTER), HIDDEN, self.gen)
        w2 = packed_rows(FITQ_2BIT, (10, HIDDEN), INTER, self.gen)
        layer = cold_call.one_type(group, w13, w2)
        layer.check_kernels()
        whole = w13.view(20, INTER, -1)
        f13 = torch.stack([fitq.dequantize(m) for m in whole]).view(10, 2 * INTER, -1)
        f2 = torch.stack([fitq.dequantize(m) for m in w2])
        for tokens in (1, 2, 6, 54, 65, 300):
            x, topk, w, base, *remaps = self._inputs(tokens, layer.num_cold)
            _, ids = moe_hc._split_kernel(topk, *remaps)
            flat = ids.view(-1)
            cold = flat >= 0
            rows = {}
            for kernel in ("vec", "vecm", "mmq"):
                for staged in (64, 32, 0) if kernel == "mmq" else (64,):
                    with envs.SGLANG_HOTCOLD_MMQ_STAGED.override(staged):
                        rows[kernel, staged] = hc.cold_moe(
                            x,
                            w13,
                            w2,
                            w,
                            ids,
                            FITQ_2BIT,
                            FITQ_2BIT,
                            cold_call.LIMIT,
                            kernel=kernel,
                            rows_only=True,
                        )[cold]
            first = rows["vec", 64]
            for path, got in rows.items():
                self.assertTrue(torch.equal(got, first), f"T={tokens} {path}")
            e = flat[cold].long()
            xs = x[cold.nonzero().view(-1) // TOP_K].float()
            y = torch.empty(first.shape, device="cuda")
            for expert in range(layer.num_cold):
                h = xs[e == expert] @ f13[expert].T
                a = ref.swiglu(h, cold_call.LIMIT).float()
                y[e == expert] = a @ f2[expert].T
            error = (first - y).pow(2).sum() / y.pow(2).sum()
            print(f"2-bit layer T={tokens}: relative squared error {float(error):.1e}")
            self.assertLess(float(error), 1e-3)
            every = torch.zeros(flat.numel(), HIDDEN, device="cuda").bfloat16()
            every[cold] = first
            want = hc._weight_and_sum(every, w, ids, tokens, TOP_K)
            for split_align in (False, True):
                got = self._cold(layer, x, topk, w, remaps, base.clone(), split_align)
                self.assertTrue(torch.equal(got, base.add(want)), f"T={tokens}")
        # past the one-route kernel's grid of 65,535 routes
        tokens = 11000
        x, topk, w, base, *remaps = self._inputs(tokens, layer.num_cold)
        _, ids = moe_hc._split_kernel(topk, *remaps)
        got = [layer(x, w, ids, kernel=kernel) for kernel in ("vec", "mmq")]
        self.assertTrue(torch.equal(*got))

    @torch.inference_mode()
    def test_poisoned_buffers(self):
        layer = self._layer(LAST)
        for tokens in TOKENS[:-1]:
            x, topk, w, base, *remaps = self._inputs(tokens, layer.num_cold)
            for compact in (True, False):
                with envs.SGLANG_HOTCOLD_PREFILL_COMPACT.override(compact):
                    clean = self._cold(layer, x, topk, w, remaps, base.clone(), True)
                    with cold_call.poisoned_buffers():
                        dirty = self._cold(
                            layer, x, topk, w, remaps, base.clone(), True
                        )
                self.assertTrue(torch.equal(clean, dirty), f"T={tokens} {compact}")
                self.assertTrue(bool(torch.isfinite(clean).all()))

    @torch.inference_mode()
    def test_graph_replay(self):
        layer = self._layer(LAST)
        mine = layer.groups[-1]
        for tokens in (1, 2, 4, 9, 54, 150):
            x, topk, w, base, *remaps = self._inputs(tokens, layer.num_cold)
            out_buf = base.clone()
            self._cold(layer, x, topk, w, remaps, out_buf.clone(), True)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = self._cold(layer, x, topk, w, remaps, out_buf, True)
            for skip in (None, (mine.lo, mine.hi), (0, mine.lo)):
                x2, topk2, w2, base2, *_ = self._inputs(tokens, layer.num_cold, skip)
                for old, new in ((x, x2), (topk, topk2), (w, w2), (out_buf, base2)):
                    old.copy_(new)
                graph.replay()
                eager = self._cold(layer, x, topk, w, remaps, base2.clone(), True)
                self.assertTrue(torch.equal(out, eager), f"T={tokens} {skip}")
            del graph

    @torch.inference_mode()
    def test_no_call_loads_a_module(self):
        real, loaded = jit_cache.find_prebuilt, []

        def find(**kwargs):
            loaded.append(kwargs["module_name"])
            return real(**kwargs)

        layer = self._layer(LAST)  # with check_kernels
        with patch.object(jit_cache, "find_prebuilt", find):
            for tokens in (1, 2, 3, 9, 54, 65, 2048):
                x, topk, w, base, *remaps = self._inputs(tokens, layer.num_cold)
                self._cold(layer, x, topk, w, remaps, base, True)
        projections = ("gguf_moe_vec", "gguf_moe_mmq", "fitq_moe")
        self.assertEqual([n for n in loaded if any(p in n for p in projections)], [])


class TestFitqImatrixCollector(cold_call.TestColdCallGPU):
    """The imatrix collector counts the 2-bit experts' routes as the other groups'."""

    test_iq2s_iq3ks = test_iq3ks_iq2kt_iq1kt = test_classic_control_q4_0 = None
    test_iq2s_after_another_type = test_group_without_routes = None
    test_two_activation_layouts = test_expert_range = test_graph_replay = None
    test_shared_scratch_of_another_layout_is_refused = None

    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(cold_call, "packed_rows", packed_rows))

    @torch.inference_mode()
    def test_same_statistics_on_every_path(self):
        layer = self._layer(LAST)
        for tokens in (6, 150):
            x, topk, w, base, *remaps = self._inputs(tokens, layer.num_cold)
            _, ids = moe_hc._split_kernel(topk, *remaps)
            seen = []
            for kernel in ("vecm", "mmq"):
                c = hc.HotColdImatrixCollector("")
                c.set_num_slots(0, layer.num_cold, HIDDEN, INTER, "cuda")
                got = hc.cold_moe_groups(
                    x,
                    layer.groups,
                    layer.group_weights(),
                    (),
                    w,
                    ids,
                    cold_call.LIMIT,
                    layer_id=0,
                    collector=c,
                    kernel=kernel,
                )
                want = layer(x, w, ids, kernel=kernel)
                self.assertTrue(torch.equal(got, want), f"T={tokens} {kernel}")
                seen.append((c.sum_x2[0], c.sum_a2[0], c.count[0]))
            mine = layer.groups[-1]
            for a, b in zip(*seen):
                # the 2-bit rows are the same bits on both paths, the others' are close
                part = slice(mine.lo, mine.hi)
                self.assertTrue(torch.allclose(a[part], b[part], rtol=1e-12))
                self.assertLess(float((a - b).abs().sum() / a.abs().sum()), 1e-3)
            count = np.bincount(ids[ids >= 0].cpu(), minlength=layer.num_cold)
            self.assertEqual(seen[0][2].tolist(), count.tolist())


if __name__ == "__main__":
    unittest.main()
