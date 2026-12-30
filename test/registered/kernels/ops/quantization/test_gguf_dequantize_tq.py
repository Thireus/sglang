"""The Gyro trellis types on the GPU (dequant/tq.cuh): what test_gguf_dequantize.py's
random rows do not reach.

Every state of every type, the states whose bits wrap around a block's stream, streams
of zeros and of ones, the scales 1, -1, 0, -0 and the smallest and largest half; then a
dense product, a MoE layer and an embedding lookup over rows of an odd number of
128-value blocks, which no matmul kernel of 256-value steps takes. The reference is
ggml_quant_reference_tq, which test_gguf_ik_tq.py holds to ik_llama.cpp's CPU code.
"""

import unittest

import numpy as np
import torch

from sglang.kernels.ops.quantization.gguf_dequantize import (
    gguf_dequantize,
    gguf_dequantize_warmup,
)
from sglang.srt.layers.quantization import gguf as gguf_layer
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels import ggml_quant_reference as ref
from sglang.test.kernels import ggml_quant_reference_tq as tqref
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=300, stage="nightly", runner_config="1-gpu-large")

DTYPES = (torch.float32, torch.bfloat16)


def same_bits(y: torch.Tensor, want: torch.Tensor) -> bool:
    view = {4: torch.int32, 2: torch.int16}[y.dtype.itemsize]
    return y.shape == want.shape and torch.equal(
        y.contiguous().view(view).cpu(), want.contiguous().view(view).cpu()
    )


class TestGgufDequantizeTq(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        for dtype in DTYPES:
            gguf_dequantize_warmup(dtype, tqref.TQ_TYPE_IDS)
        gguf_dequantize_warmup(torch.float16, (164, 167))

    @torch.inference_mode()
    def test_every_state(self):
        for tid in tqref.TQ_TYPE_IDS:
            with self.subTest(ref.TYPES[tid].name):
                blocks = tqref.constructed_rows(tid)
                want = torch.from_numpy(ref.dequantize(tid, blocks, 128))
                w = torch.from_numpy(blocks).cuda()
                for dtype in DTYPES + ((torch.float16,) if tid in (164, 167) else ()):
                    y = gguf_dequantize(w, tid, dtype)
                    self.assertTrue(same_bits(y, want.to(dtype)), str(dtype))

    @torch.inference_mode()
    def test_rows_of_an_odd_number_of_blocks(self):
        rng = np.random.default_rng(164)
        gen = torch.Generator(device="cuda").manual_seed(164)
        E, inter, hidden, top_k = 4, 384, 640, 2
        for tid in tqref.TQ_TYPE_IDS:
            with self.subTest(ref.TYPES[tid].name):
                up = ref.random_rows(tid, E * 2 * inter, hidden, rng)
                down = ref.random_rows(tid, E * hidden, inter, rng)
                d1 = torch.from_numpy(ref.dequantize(tid, up, hidden))
                d2 = torch.from_numpy(ref.dequantize(tid, down, inter))
                w1 = torch.from_numpy(up).cuda()
                w2 = torch.from_numpy(down).cuda()
                b1, b2 = d1.bfloat16().cuda(), d2.bfloat16().cuda()
                ids = torch.tensor([[7, 0], [500, 7]], device="cuda")
                e = gguf_layer.apply_gguf_embedding(ids, w1, tid, hidden, torch.float32)
                self.assertTrue(same_bits(e.view(4, hidden), d1[ids.flatten().cpu()]))
                for tokens in (1, 7, 64):
                    x = torch.randn(tokens, hidden, generator=gen, device="cuda")
                    x = x.bfloat16()
                    y = gguf_layer.fused_mul_mat_gguf(x, w1, tid)
                    self.assertTrue(torch.equal(y, x @ b1.T), f"dense, {tokens}")
                    routes = torch.randint(
                        0, E, (tokens, top_k), generator=gen, device="cuda"
                    )
                    routes[tokens // 2, 1] = -1
                    share = torch.rand(tokens, top_k, generator=gen, device="cuda")
                    y = gguf_layer.fused_moe_gguf(
                        x,
                        w1.view(E, 2 * inter, -1),
                        w2.view(E, hidden, -1),
                        share,
                        routes.int(),
                        tid,
                        tid,
                        "silu",
                    )
                    g, u = b1.view(E, 2, inter, hidden).double().unbind(1)
                    d = b2.view(E, hidden, inter).double()
                    want = torch.zeros(
                        tokens, hidden, dtype=torch.float64, device="cuda"
                    )
                    for t in range(tokens):
                        for r in range(top_k):
                            i = int(routes[t, r])
                            if i >= 0:
                                h = torch.nn.functional.silu(g[i] @ x[t].double())
                                h = h * (u[i] @ x[t].double())
                                want[t] += share[t, r].double() * (d[i] @ h)
                    err = float((y.double() - want).abs().max() / want.abs().max())
                    self.assertLessEqual(err, 2.0**-5, f"MoE, {tokens}")


if __name__ == "__main__":
    unittest.main()
