"""The sum a Q8_1 block of activations carries (quantize_q8_1.cuh).

A block holds 32 activations as int8 values q, their scale d and their sum. Five
dot products of the vector kernels read the sum: Q4_0 and Q5_0 take their offset
(8 and 16 a value) off through it, Q4_1 and Q5_1 add their block minimum times it,
IQ1_S its delta times it. All of them add that term to products of the int8 values,
so the sum has to be d times the sum of the int8 values; the sum of the activations
before rounding leaves an error of the size of the activation rounding times the
offset in every block.

* For those five types the vector kernel's fp32 output is the float64 product of the
  dequantised weights (the numpy reference) and the activations as Q8_1 rounds them,
  up to the halves the format stores (the scale and the sum are halves; Q4_1 and Q5_1
  multiply two halves).
* The types that do not read the sum give the same product as before, to float
  rounding (Q8_0, Q4_K, Q6_K here; their bits are held by the regression digests).
"""

import unittest

import numpy as np
import torch
from test_gguf_moe_ik_native import q8_1

from sglang.kernels.jit.utils import parallel_compile
from sglang.kernels.ops.moe.gguf_moe_vec import (
    _jit_gguf_moe_vec_module,
    gguf_moe_a8_vec,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels import ggml_quant_reference as ref
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="nightly", runner_config="1-gpu-large")

# Q4_0, Q4_1, Q5_0, Q5_1, IQ1_S
SUM_TYPES = (2, 3, 6, 7, 19)
# Relative rms of the kernel's output against the product with the activations as
# Q8_1 rounds them. With the sum of the activations before rounding these rows gave
# 8.6e-3 (Q4_0), 6.4e-4 (Q4_1), 9.3e-3 (Q5_0), 3.9e-4 (Q5_1) and 1.0e-2 (IQ1_S);
# with d times the sum of the int8 values 5.4e-4, 2.6e-4, 5.1e-4, 2.5e-4 and 3.7e-4:
# what is left is the half the sum is stored in.
SUM_BOUND = {2: 1e-3, 3: 4e-4, 6: 1e-3, 7: 3e-4, 19: 1e-3}
OTHER_TYPES = (8, 12, 14)
K, N = 2560, 256


class TestGgufQ81BlockSum(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        parallel_compile(
            [
                (lambda t=t: _jit_gguf_moe_vec_module(torch.float32, t))
                for t in SUM_TYPES + OTHER_TYPES
            ],
            max_workers=8,
        )

    def _relative_rms(self, qtype, tokens, gen):
        rows = ref.random_rows(qtype, N, K, np.random.default_rng(100 + qtype))
        w = torch.from_numpy(rows).cuda()
        dense = torch.from_numpy(ref.dequantize(qtype, rows, K).astype(np.float64))
        x = torch.randn(tokens, K, generator=gen, device="cuda")
        ids = torch.zeros(tokens, 1, dtype=torch.int32, device="cuda")
        y = gguf_moe_a8_vec(x, w[None], ids, 1, qtype, N, tokens).double()
        expect = q8_1(x) @ dense.cuda().T
        return float(((y - expect) ** 2).sum().sqrt() / (expect**2).sum().sqrt())

    def test_sum_is_of_the_rounded_activations(self):
        gen = torch.Generator(device="cuda").manual_seed(7)
        for qtype in SUM_TYPES:
            for tokens in (1, 24):
                err = self._relative_rms(qtype, tokens, gen)
                print(f"type={qtype} T={tokens}: relative rms {err:.2e}")
                self.assertLessEqual(err, SUM_BOUND[qtype], f"type={qtype} T={tokens}")

    def test_other_types_keep_their_product(self):
        gen = torch.Generator(device="cuda").manual_seed(8)
        for qtype in OTHER_TYPES:
            err = self._relative_rms(qtype, 24, gen)
            self.assertLessEqual(err, 1e-6, f"type={qtype}")


if __name__ == "__main__":
    unittest.main()
