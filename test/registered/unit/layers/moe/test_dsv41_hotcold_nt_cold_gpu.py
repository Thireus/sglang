"""Cold experts of ik_llama.cpp's nibble trellis types IQ4_NT and IQ3_NT in a hot/cold layer,
on the GPU: the one cold call of a layer whose cold groups include such a type, on the cases
of test_dsv41_hotcold_cold_call_gpu.py (its class says what each compares).

* One launch a projection for all the groups on every path (one route a CTA at 1 and 2
  tokens, several from 3, the staged MMQ above the MMQ threshold): the outputs and the rows
  of the routes are those of the one-type layers of each group, with the switch off (a
  launch a group) too, the compact prefill rows on and off.
* The buffers of the call filled with NaN, and graph replays at the decode batch sizes.
* A layer of one type: the rows of the kernels that serve one tensor (the vector kernel up
  to the MMQ threshold, the 16-route MMQ above it).
* Every projection module of the calls is built by check_kernels: none is loaded by a call.
"""

import unittest
from unittest.mock import patch

import numpy as np
import test_dsv41_hotcold_cold_call_gpu as cold_call
import torch

from sglang.kernels.jit.utils.compile import cache as jit_cache
from sglang.kernels.ops.moe.gguf_moe_mmq import gguf_moe_mmq
from sglang.kernels.ops.moe.gguf_moe_vec import gguf_moe_a8_vec
from sglang.srt.layers.moe import hotcold as moe_hc
from sglang.srt.layers.quantization import hotcold as hc
from sglang.srt.model_loader.gguf_ik import types as T
from sglang.srt.model_loader.gguf_ik.nt import with_exact_columns
from sglang.srt.model_loader.hotcold_manifest import check_cold_nt_rows
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.ggml_quant_reference import nt_exact_trailer, random_rows

register_cuda_ci(est_time=300, stage="nightly", runner_config="1-gpu-large")

IQ4_NT, IQ3_NT = 171, 172
IQ2_S, IQ2_KT, IQ3_KS, IQ1_KT = 22, 153, 156, 158
HIDDEN, INTER, TOP_K = cold_call.HIDDEN, cold_call.INTER, cold_call.TOP_K
SPECS = (
    (("iq3nt", IQ3_NT, 8), ("iq2s", IQ2_S, 12)),
    (("iq3nt", IQ3_NT, 6), ("iq3ks", IQ3_KS, 6), ("iq2s", IQ2_S, 8)),
    (("iq3nt", IQ3_NT, 8), ("iq2kt", IQ2_KT, 6), ("iq1kt", IQ1_KT, 6)),
)
_plain_rows = cold_call.packed_rows


def packed_rows(qtype, shape, k, gen):
    """cold_call.packed_rows, for the nibble trellis types too: random valid rows with
    the exact columns of each expert (the last one of a tensor has none)."""
    if qtype not in (IQ4_NT, IQ3_NT):
        return _plain_rows(qtype, shape, k, gen)
    seed = int(torch.randint(0, 2**31, (1,), generator=gen, device="cuda"))
    rng = np.random.default_rng(seed)
    experts, rows = shape
    t = T.by_id(qtype)
    out = with_exact_columns(t, t.name, random_rows(qtype, experts * rows, k, rng))
    out = out.reshape(experts, rows, -1)
    for e in range(experts - 1):
        vals = rng.standard_normal((4, rows)).astype(np.float32) * 2e-2
        bits = (vals.view(np.uint32) >> 16).astype(np.uint16)
        out[e, :, -16:] = nt_exact_trailer(rng.choice(k, 4, replace=False), bits)
    out = torch.from_numpy(out)
    check_cold_nt_rows(out, k, t.name)
    return out.cuda()


class TestColdNibbleTrellisGPU(cold_call.TestColdCallOneLaunchMoreGPU):
    test_one_projection_in_one_launch_the_other_a_launch_a_group = None
    test_staged_at_32_routes_a_block = None
    test_multi_route_at_2_and_8_routes_a_block = None
    test_iq3ks_then_iq2s = None
    test_groups_out_of_order_or_apart_keep_a_launch_a_group = None

    POISON_SPECS = GRAPH_SPECS = SPECS[:2]
    test_poisoned_buffers = cold_call.TestColdCallCasesGPU.test_poisoned_buffers
    test_graph_replay_at_the_decode_buckets = (
        cold_call.TestColdCallCasesGPU.test_graph_replay_at_the_decode_buckets
    )

    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(cold_call, "packed_rows", packed_rows))

    def test_groups_in_one_launch(self):
        for spec in SPECS:
            self._one_launch_case(
                spec, (1, 2, 3, 6, 54, 65, 150, 2048), self._default_block, fused=2
            )

    @torch.inference_mode()
    def test_a_layer_of_one_type(self):
        for qtype in (IQ3_NT, IQ4_NT):
            groups = cold_call.groups_of((("nt", qtype, 10),))
            shapes = ((2 * INTER, HIDDEN), (HIDDEN, INTER))
            w13, w2 = (packed_rows(qtype, (10, n), k, self.gen) for n, k in shapes)
            layer = cold_call.one_type(groups[0], w13, w2)
            layer.check_kernels()
            for tokens in (1, 2, 3, 6, 54, 65, 300, 2048):
                x, topk, w, base, *remaps = self._inputs(tokens, layer.num_cold)
                _, ids = moe_hc._split_kernel(topk, *remaps)

                def project(inp, weight, routes, top_k):
                    n, rows = weight.shape[1], inp.shape[0]
                    if tokens <= 64:
                        return gguf_moe_a8_vec(
                            inp, weight, routes, top_k, qtype, n, rows
                        )
                    aligned = hc._mmq_align(routes, 16, layer.num_cold)
                    args = (qtype, n, top_k, rows, 16)
                    return gguf_moe_mmq(inp, weight, *aligned, *args)

                h = project(x, w13, ids, TOP_K)
                a = hc._clamped_swiglu(h, cold_call.LIMIT)
                y = project(a, w2, ids.view(-1, 1).contiguous(), 1)
                want = hc._weight_and_sum(y, w, ids, tokens, TOP_K)
                for split_align in (False, True):
                    got = self._cold(layer, x, topk, w, remaps, None, split_align)
                    label = f"{T.by_id(qtype).name} T={tokens} {split_align}"
                    self.assertTrue(torch.equal(got, want), label)
                    got = self._cold(
                        layer, x, topk, w, remaps, base.clone(), split_align
                    )
                    self.assertTrue(torch.equal(got, base.add(want)), f"{label} fold")

    @torch.inference_mode()
    def test_no_call_loads_a_projection_module(self):
        real, loaded = jit_cache.find_prebuilt, []

        def find(**kwargs):
            loaded.append(kwargs["module_name"])
            return real(**kwargs)

        for spec in (SPECS[0], SPECS[1]):
            layer = self._layer(spec)  # with check_kernels
            with patch.object(jit_cache, "find_prebuilt", find):
                for tokens in (1, 2, 3, 9, 54, 65, 2048):
                    x, topk, w, base, *remaps = self._inputs(tokens, layer.num_cold)
                    self._cold(layer, x, topk, w, remaps, base, True)
        projections = ("gguf_moe_vec", "gguf_moe_mmq")
        self.assertEqual([n for n in loaded if any(p in n for p in projections)], [])


if __name__ == "__main__":
    unittest.main()
