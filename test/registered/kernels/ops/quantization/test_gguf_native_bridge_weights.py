"""The weights the native Marlin kernels multiply a bridged GGUF layer with (GPU).

One-hot inputs through a GGUF linear layer return its weight matrix, one nonzero
product a sum. On the bridge (layers/quantization/gguf_native_bridge.py) that must be
the reference dequantiser's matrix rounded to bf16: exactly for MXFP4 and F8_E4M3_KS,
to one bf16 step for NVFP4_KS, whose row scale is applied to the output. The rows hold
every scale byte and every code, NVFP4's block scales below 2^-6 (which Marlin's bf16
decode does not read) and MXFP4's smallest exponents among them.

Rows that stay off the bridge run the GGUF kernels, or the dequantise path with
SGLANG_GGUF_NATIVE_TYPES=none, which gives the reference matrix exactly.

And whole layers of experts on the Marlin MoE kernel against the product with the
reference weights, at batches that take the smallest, a middle and the largest M tile
of the kernel, with inactive routes.
"""

import os
import unittest

import numpy as np
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.quantization import gguf as gguf_layer
from sglang.srt.layers.quantization import gguf_native_bridge as B
from sglang.srt.model_loader.gguf_ik import types as T
from sglang.srt.runtime_context import get_context, get_flags, get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels import ggml_quant_reference as ref
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="nightly", runner_config="1-gpu-large")

K = 512


def order(x):
    """bf16 values as integers one apart for neighbouring values."""
    i = x.contiguous().view(torch.int16).to(torch.int32)
    return torch.where(i < 0, -(i & 0x7FFF), i)


class TestBridgeWeights(CustomTestCase):
    def setUp(self):
        self.old = os.environ.get(B.SWITCH)
        self.rng = np.random.default_rng(31)

    def tearDown(self):
        os.environ.pop(B.SWITCH, None)
        if self.old is not None:
            os.environ[B.SWITCH] = self.old

    def weights(self, tid, rows, switch, kernels="all"):
        """(on the bridge, bf16 steps from the rounded reference) of a layer of ``rows``;
        ``kernels``: SGLANG_GGUF_NATIVE_TYPES."""
        os.environ[B.SWITCH] = switch
        layer = ReplicatedLinear(
            K,
            rows.shape[0],
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=gguf_layer.GGUFConfig(),
        ).cuda()
        layer.weight_loader(layer.qweight_type, torch.tensor(T.by_id(tid)))
        layer.weight_loader(layer.qweight, torch.from_numpy(rows))
        layer.quant_method.process_weights_after_loading(layer)
        with torch.inference_mode(), envs.SGLANG_GGUF_NATIVE_TYPES.override(kernels):
            seen = layer(torch.eye(K, dtype=torch.bfloat16, device="cuda"))[0].T
        want = torch.from_numpy(ref.dequantize(tid, rows, K)).cuda().bfloat16()
        on = getattr(layer, "gguf_native", None) is not None
        return on, (order(seen) - order(want)).abs()

    def nvfp4(self, scales):
        rows = ref.random_rows(168, scales.shape[0], K, self.rng)
        rows[:, 4:].reshape(-1, K // 64, 36)[..., :4] = scales.reshape(-1, K // 64, 4)
        return rows

    def test_nvfp4_every_scale_byte(self):
        one = np.repeat(np.arange(256, dtype=np.uint8)[:, None], K // 16, 1)
        small = self.rng.integers(0, 8, (64, K // 16), dtype=np.uint8)
        small[:, 3] = 0x3F  # 1.875 beside 2^-9
        on, d = self.weights(168, self.nvfp4(np.concatenate([one, small])), "auto")
        self.assertTrue(on)
        self.assertLessEqual(int(d.max()), 1)
        self.assertLess(int((d > 0).sum()), d.numel() // 100)

    def test_nvfp4_rows_that_do_not_fit_stay_exact(self):
        sc = np.full((64, K // 16), 0x40, np.uint8)
        sc[9, 0], sc[9, 1] = 0x01, 0x7E
        rows = self.nvfp4(sc)
        on, d = self.weights(168, rows, "auto", kernels="none")
        self.assertFalse(on)
        self.assertEqual(int(d.max()), 0)
        # the GGUF kernels round the activations' scale to fp16
        on, d = self.weights(168, rows, "auto")
        self.assertFalse(on)
        self.assertLessEqual(int(d.max()), 1)
        self.assertLess(int((d > 0).sum()), d.numel() // 100)

    def test_mxfp4_every_exponent(self):
        rows = ref.random_rows(39, 256, K, self.rng)
        b = rows.reshape(256, K // 32, 17)
        # from 253 up a row holds infinities, which no matmul gives back
        b[..., 0] = np.minimum(np.arange(256), 252).astype(np.uint8)[:, None]
        on, d = self.weights(39, rows, "auto", kernels="none")
        self.assertFalse(on)  # nonzero codes under the smallest exponents
        self.assertEqual(int(d.max()), 0)
        # from 2^119 (byte 246) up a scale times the kernels' integer sum overflows fp32
        on, d = self.weights(39, rows, "auto")
        self.assertFalse(on)
        self.assertEqual(int(d[:246].max()), 0)
        b[..., 0] = np.maximum(b[..., 0], B.MXFP4_MIN_EXPONENT)
        b[5] = 0  # a row of all-zero blocks, as ik's quantiser writes them
        on, d = self.weights(39, rows, "auto")
        self.assertTrue(on)
        self.assertEqual(int(d.max()), 0)

    def test_fp8_every_code(self):
        codes = np.array([c for c in range(256) if c & 0x7F != 0x7F], np.uint8)
        for tid, at, switch in ((169, 16, "auto"), (170, 4, "all")):
            with self.subTest(T.by_id(tid).name):
                rows = ref.random_rows(tid, 64, K, self.rng)
                if tid == 169:
                    rows[:, at:] = self.rng.choice(codes, (64, K))
                on, d = self.weights(tid, rows, switch)
                self.assertTrue(on)
                # B128's block scales are held in bf16
                self.assertLessEqual(int(d.max()), 0 if tid == 169 else 1)
        on, d = self.weights(170, rows, "auto")
        self.assertFalse(on)
        self.assertEqual(int(d.max()), 0)


class TestBridgeExperts(CustomTestCase):
    E, HIDDEN, INTER, TOP_K = 8, 1024, 512, 2

    def setUp(self):
        old = os.environ.get(B.SWITCH)

        def restore():
            os.environ.pop(B.SWITCH, None)
            if old is not None:
                os.environ[B.SWITCH] = old

        self.addCleanup(restore)
        self.enterContext(
            get_context().override_server_args(model_path="dummy", device="cuda")
        )
        self.enterContext(
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.AUTO, a2a_backend=MoeA2ABackend.NONE
            )
        )
        self.enterContext(
            get_parallel().override(
                tp_size=1,
                tp_rank=0,
                attn_tp_size=1,
                attn_tp_rank=0,
                attn_dp_size=1,
                attn_cp_size=1,
                tp_group=None,
                moe_tp_size=1,
                moe_tp_rank=0,
                moe_ep_size=1,
                moe_ep_rank=0,
            )
        )

    def experts(self, tid, switch, rng):
        """A layer of random experts, and its w1, w3 and w2 [E, rows, k] in fp64."""
        os.environ[B.SWITCH] = switch
        with torch.device("cuda"):
            layer = FusedMoE(
                num_experts=self.E,
                top_k=self.TOP_K,
                hidden_size=self.HIDDEN,
                intermediate_size=self.INTER,
                layer_id=0,
                params_dtype=torch.bfloat16,
                quant_config=gguf_layer.GGUFConfig(),
            )
        layer.weight_loader(
            layer.w2_qweight_type, torch.tensor(tid), "qweight_type", "w2", 0
        )
        layer.weight_loader(
            layer.w13_qweight_type, torch.tensor(tid), "qweight_type", "w1", 0
        )
        dense = {}
        for shard, param, n, k in (
            ("w1", layer.w13_qweight, self.INTER, self.HIDDEN),
            ("w3", layer.w13_qweight, self.INTER, self.HIDDEN),
            ("w2", layer.w2_qweight, self.HIDDEN, self.INTER),
        ):
            rows = ref.random_rows(tid, self.E * n, k, rng)
            if tid == 39:  # scales a weight has, not random_rows' 2^-28 .. 2^21
                b = rows.reshape(-1, k // 32, 17)
                b[..., 0] = rng.integers(120, 124, b.shape[:-1], dtype=np.uint8)
            dense[shard] = (
                torch.from_numpy(ref.dequantize(tid, rows, k))
                .cuda()
                .double()
                .view(self.E, n, k)
            )
            rows = rows.reshape(self.E, n, -1)
            for e in range(self.E):
                layer.weight_loader(
                    param, torch.from_numpy(rows[e].copy()), "qweight", shard, e
                )
        layer.quant_method.process_weights_after_loading(layer)
        return layer, dense

    @torch.inference_mode()
    def test_experts_with_inactive_routes(self):
        rng = np.random.default_rng(149)
        gen = torch.Generator(device="cuda").manual_seed(149)

        def rand(*shape):
            return torch.rand(*shape, generator=gen, device="cuda")

        for tid, switch in ((39, "auto"), (169, "all"), (170, "all")):
            layer, dense = self.experts(tid, switch, rng)
            for tokens in (1, 48, 300, 2048):
                with self.subTest(T.by_id(tid).name, tokens=tokens):
                    native = getattr(layer, "gguf_native_moe", None) is not None
                    self.assertEqual(native, B.serves("moe", tid))
                    x = (rand(tokens, self.HIDDEN) * 0.2 - 0.1).bfloat16()
                    ids = rand(tokens, self.E).argsort(1)[:, : self.TOP_K].int()
                    ids = ids.contiguous()
                    if tokens > 1:
                        ids[rand(tokens, self.TOP_K) < 0.125] = -1
                        ids[5] = -1  # a token without a route
                    weights = rand(tokens, self.TOP_K) + 0.05
                    want = torch.zeros(
                        tokens, self.HIDDEN, dtype=torch.float64, device="cuda"
                    )
                    for e in range(self.E):
                        gate = x.double() @ dense["w1"][e].T
                        up = x.double() @ dense["w3"][e].T
                        out = torch.nn.functional.silu(gate) * up @ dense["w2"][e].T
                        want += out * ((ids == e) * weights).sum(1, True).double()
                    routes = StandardTopKOutput(weights, ids, None)
                    got = layer.quant_method.apply(
                        layer, StandardDispatchOutput(x, None, routes)
                    ).hidden_states
                    err = (got.double() - want).abs().max() / want.abs().max()
                    self.assertLessEqual(float(err), 2.0**-5)
                    if tokens > 1:
                        self.assertEqual(int(got[5].count_nonzero()), 0)


if __name__ == "__main__":
    unittest.main()
