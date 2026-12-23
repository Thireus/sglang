"""The weights the native Marlin kernels multiply a bridged GGUF layer with (GPU).

One-hot inputs through a GGUF linear layer return its weight matrix, one nonzero
product a sum. On the bridge (layers/quantization/gguf_native_bridge.py) that must be
the reference dequantiser's matrix rounded to bf16: exactly for MXFP4 and F8_E4M3_KS,
to one bf16 step for NVFP4_KS, whose row scale is applied to the output. The rows hold
every scale byte and every code, NVFP4's block scales below 2^-6 (which Marlin's bf16
decode does not read) and MXFP4's smallest exponents among them.

Rows that stay off the bridge run the GGUF kernels, or the dequantise path with
SGLANG_GGUF_NATIVE_TYPES=none, which gives the reference matrix exactly.
"""

import os
import unittest

import numpy as np
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization import gguf as gguf_layer
from sglang.srt.layers.quantization import gguf_native_bridge as B
from sglang.srt.model_loader.gguf_ik import types as T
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


if __name__ == "__main__":
    unittest.main()
