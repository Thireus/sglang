"""The routes a block of the multi-route vector kernel takes in an all-GGUF MoE layer.

* SGLANG_GGUF_MOE_VECM_ROUTES at 0 (the default) follows the layer's types: 8 for Q8_0,
  Q8_KV, Q8_K_R8 and IQ5_KS, 4 for every other type, the smaller value for a layer of
  two types; 2, 4 or 8 names it; anything else is an error.
* The layer on blocks of 8 routes against the vector kernel, ``torch.equal``, at loads
  from half a route per expert up to the types' MMQ load, routes with inactive entries;
  blocks with 5 to 8 routes of one expert occur.
* A layer builds the 8-route modules at load.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.moe import gguf_moe_vec_multi as op
from sglang.srt.environ import envs
from sglang.srt.layers.quantization import gguf as layer
from sglang.srt.layers.quantization.gguf import GGUFConfig, fused_moe_gguf
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.gguf_kernel_rows import kernel_rows
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="nightly", runner_config="1-gpu-large")

HIDDEN, INTER, EXPERTS, TOP_K = 1024, 512, 32, 8
Q8_0, IQ5_KS, IQ3_K, IQ2_S, Q8_KV, Q8_K_R8 = 8, 152, 138, 22, 151, 399


def _experts(qtype, gen):
    w13 = kernel_rows(qtype, (EXPERTS, 2 * INTER), HIDDEN, gen)
    w2 = kernel_rows(qtype, (EXPERTS, HIDDEN), INTER, gen)
    return w13, w2


def _batch(tokens, gen, inactive=0.1, experts=EXPERTS):
    """Routes on the first ``experts`` experts."""
    x = (torch.randn(tokens, HIDDEN, generator=gen, device="cuda") * 0.05).bfloat16()
    ids = (
        torch.rand(tokens, experts, generator=gen, device="cuda")
        .argsort(1)[:, :TOP_K]
        .int()
    )
    ids[torch.rand(tokens, TOP_K, generator=gen, device="cuda") < inactive] = -1
    weights = torch.rand(tokens, TOP_K, generator=gen, device="cuda") + 0.05
    return x, weights, ids.contiguous()


def _run(mode, x, weights, ids, w13, w2, qtype):
    with envs.SGLANG_GGUF_MOE_KERNEL.override(mode):
        return fused_moe_gguf(x, w13, w2, weights, ids, qtype, qtype, "silu")


class TestGgufMoeVecmRoutes(CustomTestCase):
    def test_the_routes_follow_the_types(self):
        for types, want in (
            ((Q8_0, Q8_0), 8),
            ((IQ5_KS, IQ5_KS), 8),
            ((IQ5_KS, Q8_0), 8),
            ((Q8_KV, Q8_K_R8), 8),
            ((IQ3_K, IQ3_K), 4),
            ((IQ2_S, IQ2_S), 4),
            ((Q8_0, IQ3_K), 4),
            ((IQ3_K, IQ5_KS), 4),
        ):
            self.assertEqual(layer.moe_vecm_routes(*types), want, types)
        for routes in (2, 4, 8):
            with envs.SGLANG_GGUF_MOE_VECM_ROUTES.override(routes):
                self.assertEqual(layer.moe_vecm_routes(Q8_0, Q8_0), routes)
                self.assertEqual(layer.moe_vecm_routes(IQ3_K, IQ3_K), routes)
        for routes in (-1, 1, 3, 16):
            with envs.SGLANG_GGUF_MOE_VECM_ROUTES.override(routes):
                with self.assertRaises(ValueError):
                    layer.moe_vecm_routes(Q8_0, Q8_0)

    @torch.inference_mode()
    def test_the_layer_on_blocks_of_eight(self):
        real = op.gguf_moe_vec_multi
        for qtype, max_load in ((Q8_0, 4), (IQ5_KS, 2), (Q8_KV, 4), (Q8_K_R8, 4)):
            gen = torch.Generator(device="cuda").manual_seed(9100 + qtype)
            w13, w2 = _experts(qtype, gen)
            blocks = []
            fullest = 0

            def watch(*args, **kwargs):
                blocks.append(args[9])
                return real(*args, **kwargs)

            # top-8 of 32 experts: 2 tokens are half a route per expert
            for tokens in range(2, 4 * max_load):
                # nine experts for eight routes a token: 7 tokens fill a block of 8
                for inactive, experts in ((0.0, EXPERTS), (0.3, EXPERTS), (0.0, 9)):
                    batch = _batch(tokens, gen, inactive, experts)
                    ids = batch[2]
                    active = ids[ids >= 0]
                    fullest = max(fullest, int(active.bincount().max()))
                    with patch.object(layer, "gguf_moe_vec_multi", watch):
                        got = _run("auto", *batch, w13, w2, qtype)
                    want = _run("vec", *batch, w13, w2, qtype)
                    self.assertTrue(bool(want.isfinite().all()))
                    self.assertGreater(int(want.count_nonzero()), 0)
                    self.assertTrue(
                        torch.equal(got, want),
                        f"type {qtype} T={tokens} {inactive} {experts}",
                    )
            # both projections of every batch, on blocks of 8; a block with 5 routes or more
            self.assertEqual(blocks, [8] * (6 * (4 * max_load - 2)))
            self.assertGreaterEqual(fullest, 5)

    @torch.inference_mode()
    def test_built_at_load(self):
        gen = torch.Generator(device="cuda").manual_seed(9200)
        w13, w2 = _experts(Q8_0, gen)
        moe = SimpleNamespace(
            w13_qweight=w13,
            w13_qweight_type=SimpleNamespace(weight_type=Q8_0),
            w2_qweight=w2,
            w2_qweight_type=SimpleNamespace(weight_type=Q8_0),
            top_k=TOP_K,
        )
        layer.GGUFMoEMethod(GGUFConfig()).process_weights_after_loading(moe)
        batch = _batch(8, gen)
        with patch.object(op, "load_jit", side_effect=AssertionError("built late")):
            out = _run("auto", *batch, w13, w2, Q8_0)
        self.assertGreater(int(out.count_nonzero()), 0)


if __name__ == "__main__":
    unittest.main()
