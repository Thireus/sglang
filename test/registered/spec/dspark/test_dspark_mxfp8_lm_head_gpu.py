"""The DSpark draft's MXFP8 lm_head on a Blackwell GPU: values against the exact product,
a captured graph replayed on new inputs, and rows that do not depend on their batch."""

import unittest

import torch

from sglang.srt.models.dspark import _mxfp8_lm_head_backend, _mxfp8_lm_head_matmul
from sglang.srt.runtime_context import get_platform
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

N, K = 4096, 1024
# Rows of a draft of five tokens for 1 to 9 requests, and one above b12x's 128-row tile.
ROWS = (5, 10, 15, 40, 45, 160)
# Rounding to E4M3 errs by 0.026 of a value (rms), so two rounded operands give 0.037 on
# a product of random ones. A single wrong 32 x 128 tile in 45 rows would give 0.2.
MAX_ERROR = 0.045


def _head(hidden, lm_head):
    return _mxfp8_lm_head_matmul(hidden, lm_head, _mxfp8_lm_head_backend(K))


def _hidden(rows, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn((rows, K), generator=g, device="cuda").to(torch.bfloat16)


@unittest.skipUnless(
    torch.cuda.is_available() and get_platform().is_blackwell, "needs a Blackwell GPU"
)
class TestDsparkMxfp8LmHeadGpu(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        g = torch.Generator(device="cuda").manual_seed(0)
        weight = torch.randn((N, K), generator=g, device="cuda").to(torch.bfloat16)
        cls.lm_head = torch.nn.Linear(K, N, bias=False, device="meta")
        cls.lm_head.weight = torch.nn.Parameter(weight, requires_grad=False)

    def test_close_to_the_exact_product(self):
        for rows in ROWS:
            with self.subTest(rows=rows):
                x = _hidden(rows, rows)
                got = _head(x, self.lm_head)
                self.assertEqual(got.dtype, torch.bfloat16)
                want = x.float() @ self.lm_head.weight.float().T
                error = (got.float() - want).pow(2).mean().sqrt() / want.std()
                self.assertLess(float(error), MAX_ERROR)

    def test_graph_replays_on_new_inputs(self):
        for rows in ROWS:
            with self.subTest(rows=rows):
                x = _hidden(rows, 1)
                _head(x, self.lm_head)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = _head(x, self.lm_head)
                for seed in range(2, 6):
                    x.copy_(_hidden(rows, seed))
                    want = _head(x, self.lm_head).clone()
                    out.fill_(float("nan"))
                    graph.replay()
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(out, want))

    def test_a_row_does_not_depend_on_its_neighbours(self):
        x = _hidden(45, 7)
        full = _head(x, self.lm_head)
        for rows in (10, 15, 40):
            other = torch.cat([_hidden(45 - rows, rows), x[:rows]])
            moved = _head(other, self.lm_head)[45 - rows :]
            self.assertTrue(torch.equal(moved, full[:rows]))
            alone = _head(x[:rows], self.lm_head)
            self.assertTrue(torch.equal(alone, full[:rows]))


if __name__ == "__main__":
    unittest.main()
