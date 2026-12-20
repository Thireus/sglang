"""IQ3_S is decoded with today's grid by the kernels that read the table of ggml-common.h.

ggml's IQ3_S grid is 512 entries of four values each, 1, 3, ... 15, and a block's scale
d x (1 + 2 x 4-bit scale). The table kept here (``iq3xs_grid``) holds four times each
value under the scale d x (0.5 + scale) x 0.5: the same weights, as long as the largest
entry is 60. An earlier form of the grid had 62 there, which decoded the largest magnitude
of a file written by today's quantiser 3.3 % high.

The GGUF MoE vector kernel is compiled from that table at run time: on inputs whose sums
are exact in fp32 it must give the exact product of gguf-py's dequantised IQ3_S weights
bit for bit. The dequantise kernel and the vector kernel of the prebuilt library read the
same table and are checked against the same reference when the library is built from this
tree (``SGLANG_TEST_GGUF_AOT_IQ3_S=1``).
"""

import os
import unittest

import gguf
import torch

from sglang.kernels.ops.moe.gguf_moe_vec import gguf_moe_a8_vec
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="nightly", runner_config="1-gpu-large")

IQ3_S, BLOCK = 21, 110
SCALE, STEP = 2.0**-10, 2.0**-6


def rows(n, k, gen):
    """Random IQ3_S rows uint8 [n, k / 256 x 110] with the block scale 2**-10."""
    raw = torch.randint(
        0, 256, (n, k // 256, BLOCK), dtype=torch.uint8, device="cuda", generator=gen
    )
    half = torch.tensor([SCALE], dtype=torch.float16).view(torch.uint8).cuda()
    raw[:, :, 0:2] = half
    return raw.view(n, -1)


def reference(w):
    out = gguf.quants.dequantize(w.cpu().numpy(), gguf.GGMLQuantizationType.IQ3_S)
    return torch.from_numpy(out).cuda()


def activations(tokens, k, gen):
    """Whole steps of 2**-6: +-127 once a 32 values, the rest in -1, 0, 1; a quarter of the runs."""
    q = torch.randint(-1, 2, (tokens, k // 32, 32), generator=gen, device="cuda")
    pos = torch.randint(0, 32, (tokens, k // 32, 1), generator=gen, device="cuda")
    q.scatter_(
        2,
        pos,
        127 * (1 - 2 * torch.randint(0, 2, pos.shape, generator=gen, device="cuda")),
    )
    q = q * (torch.rand(pos.shape, generator=gen, device="cuda") < 0.25)
    return (q.float() * STEP).view(tokens, k)


class TestGgufIq3SGrid(CustomTestCase):
    def test_table_top_value(self):
        """Every value of the reference grid is odd and at most 15."""
        gguf.quants.IQ3_S.init_grid()
        grid = torch.from_numpy(gguf.quants.IQ3_S.grid.copy()).flatten()
        self.assertEqual(
            sorted(set(grid.tolist())), [1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0]
        )

    @torch.inference_mode()
    def test_vector_kernel_gives_the_exact_product(self):
        gen = torch.Generator(device="cuda").manual_seed(21)
        k, n = 512, 384
        w = rows(n, k, gen)
        weights = reference(w).double()
        self.assertGreater(
            int((weights.abs() == 15 * SCALE * 31).sum()), 0
        )  # the top value at the top scale
        for tokens in (1, 6, 40):
            x = activations(tokens, k, gen)
            ids = torch.zeros((tokens, 1), dtype=torch.int32, device="cuda")
            ref = x.double() @ weights.T
            ok = (x.double().abs() @ weights.abs().T) / (SCALE * STEP) < 2**24
            self.assertGreater(float(ok.double().mean()), 0.99)
            for dtype in (torch.float32, torch.bfloat16):
                y = gguf_moe_a8_vec(
                    x.to(dtype), w.unsqueeze(0), ids, 1, IQ3_S, n, tokens
                )
                self.assertTrue(
                    bool(((y == ref.to(dtype)) | ~ok).all()), f"T={tokens} {dtype}"
                )

    @unittest.skipUnless(
        os.environ.get("SGLANG_TEST_GGUF_AOT_IQ3_S"),
        "the prebuilt library is not from this tree",
    )
    @torch.inference_mode()
    def test_prebuilt_kernels(self):
        from sgl_kernel.quantization import ggml_dequantize, ggml_mul_mat_vec_a8

        gen = torch.Generator(device="cuda").manual_seed(22)
        k, n = 512, 384
        w = rows(n, k, gen)
        weights = reference(w)
        self.assertTrue(
            torch.equal(ggml_dequantize(w, IQ3_S, n, k, torch.float32), weights)
        )
        x = activations(4, k, gen)
        ref = (x.double() @ weights.double().T).float()
        self.assertTrue(torch.equal(ggml_mul_mat_vec_a8(w, x, IQ3_S, n), ref))


if __name__ == "__main__":
    unittest.main()
