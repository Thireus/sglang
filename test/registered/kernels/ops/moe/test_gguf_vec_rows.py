"""The dense GGUF vector kernel: several rows of input in one pass over the packed
weights of one matrix (ops/moe/gguf_moe_vec.py ``gguf_vec_rows_matmul``), for the
ik_llama.cpp types and for ggml's own (Q4_0 to IQ1_M).

* With one warp a weight row each row of the result is what the GGUF MoE vector
  kernel writes for it (the matrix as the only expert, one pass over the weights a
  row), bit for bit, in bf16 and fp32, whatever the rows a pass, the weight rows a
  CTA and the height of the matrix (one row, a height off the CTA, 1 to 33 rows of
  input: one row, a full pass, a pass and a remainder, the largest pass).
* With several warps a weight row the same products are added in another order: on
  inputs whose sums are exact in fp32 the result is the exact product bit for bit
  (fp32 and bf16), on real-valued inputs it is the float64 product of the
  dequantised weights and the Q8_1 activations up to float rounding.
* The launch shape the call picks by itself (``gguf_vec_rows_shape``) and its
  setting, a replayed CUDA graph against the eager call, and a dense layer of a
  ggml type (the AOT vector kernel's bits with one warp a weight row).

The helpers and the type tables are those of test_gguf_moe_ik_native.py, which holds
the MoE vector kernel itself to the exact products.
"""

import os
import unittest
from contextlib import nullcontext

import numpy as np
import torch
from test_gguf_moe_ik_native import (
    EXACT_ACT_SCALE,
    EXACT_ACTIVE,
    EXACT_WEIGHT_SCALE,
    FLOAT_BOUND,
    GYRO,
    HIDDEN,
    INTER,
    K_EXACT_ACTIVE,
    NMSE_BOUND,
    TYPES,
    exact_activations,
    kernel_weights,
    nmse,
    packed_rows,
    q8_1,
)

from sglang.kernels.jit.utils import parallel_compile
from sglang.kernels.ops.moe.gguf_moe_vec import (
    _GGML_VEC_TYPES,
    _VEC_ROWS_SMALL_WEIGHTS,
    GGUF_VEC_ROWS_MAX,
    _jit_gguf_moe_vec_module,
    _jit_gguf_vec_rows_module,
    gguf_a8_vec_matmul,
    gguf_moe_a8_vec,
    gguf_vec_rows_matmul,
    gguf_vec_rows_serves,
    gguf_vec_rows_shape,
)
from sglang.kernels.ops.quantization.gguf_dequantize import (
    _jit_gguf_dequantize_module,
)
from sglang.srt.environ import envs
from sglang.srt.layers.quantization import gguf as gguf_layer
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels import ggml_quant_reference as ref
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=600, stage="nightly", runner_config="1-gpu-large")

# Types whose AOT vector kernel reads a table or a sum this tree changed: the
# prebuilt library matches the dense vector kernel bit for bit only when it is built
# from this tree. IQ3_S's grid (SGLANG_TEST_GGUF_AOT_IQ3_S=1); the Q8_1 block sum
# that Q4_0, Q4_1, Q5_0, Q5_1 and IQ1_S read (SGLANG_TEST_GGUF_AOT_Q8=1).
AOT_OLDER_TYPES = (() if os.environ.get("SGLANG_TEST_GGUF_AOT_IQ3_S") else (21,)) + (
    () if os.environ.get("SGLANG_TEST_GGUF_AOT_Q8") else (2, 3, 6, 7, 19)
)

CLASSIC = tuple(sorted(_GGML_VEC_TYPES))
# (rows of input, rows a pass, weight rows a CTA)
CASES = (
    (1, 1, 8),
    (1, 16, 1),
    (2, 2, 8),
    (3, 8, 8),
    (7, 4, 6),
    (8, 8, 8),
    (9, 8, 5),
    (16, 16, 8),
    (17, 16, 2),
    (33, 8, 8),
    (33, 5, 3),
)
# (warps a weight row, weight rows a CTA); 0 = a thread a run of values
GEOMETRIES = ((0, 1), (2, 1), (4, 2), (5, 1), (8, 1), (2, 4))
ORDER_BOUND = 1e-5  # x sum of |terms|: fp32 sums in another order


class TestGgufVecRows(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        builders = []
        for qtype in TYPES + CLASSIC:
            for dtype in (torch.float32, torch.bfloat16):
                builders.append(lambda t=qtype, d=dtype: _jit_gguf_moe_vec_module(d, t))
                builders.append(
                    lambda t=qtype, d=dtype: _jit_gguf_vec_rows_module(d, t)
                )
        for qtype in TYPES:
            builders.append(
                lambda t=qtype: _jit_gguf_dequantize_module(torch.float32, t)
            )
        parallel_compile(builders, max_workers=8)

    @staticmethod
    def _classic_rows(qtype, n, k, seed):
        rows = ref.random_rows(qtype, n, k, np.random.default_rng(seed))
        return torch.from_numpy(rows).cuda()

    def _check_one_warp(self, qtype, w, k, gen):
        n = w.shape[0]
        ids = torch.zeros(33, 1, dtype=torch.int32, device="cuda")
        for dtype in (torch.bfloat16, torch.float32):
            x = torch.randn(33, k, generator=gen, device="cuda").to(dtype)
            moe = gguf_moe_a8_vec(x, w[None], ids, 1, qtype, n, 33)
            for tokens, per_pass, per_block in CASES:
                y = gguf_vec_rows_matmul(x[:tokens], w, qtype, per_pass, per_block, 1)
                self.assertTrue(
                    torch.equal(y, moe[:tokens]),
                    f"type={qtype} {dtype} K={k} N={n} T={tokens} "
                    f"pass={per_pass} block={per_block}",
                )

    def test_rows_share_a_pass(self):
        """One warp a weight row: the MoE vector kernel's result bit for bit."""
        gen = torch.Generator(device="cuda").manual_seed(161)
        for qtype in TYPES:
            for k, n in ((256, 1), (HIDDEN, 37)):
                self._check_one_warp(qtype, packed_rows(qtype, (n,), k, gen), k, gen)
        for qtype in CLASSIC:
            for k, n in ((256, 1), (1280, 37)):
                w = self._classic_rows(qtype, n, k, 1000 * qtype + k)
                self._check_one_warp(qtype, w, k, gen)

    def test_several_warps_a_row_exact(self):
        """Any launch shape gives the exact product on exact inputs, bit for bit."""
        gen = torch.Generator(device="cuda").manual_seed(162)
        unit = EXACT_WEIGHT_SCALE * EXACT_ACT_SCALE
        for qtype in (t for t in TYPES if t not in GYRO):  # no exact products
            checked = exact = 0
            for k, n in ((256, 3), (HIDDEN, 37), (INTER, 64)):
                w = packed_rows(qtype, (n,), k, gen, exact=True)
                weights = kernel_weights(w, qtype)
                active = EXACT_ACTIVE.get(qtype, K_EXACT_ACTIVE.get(qtype, 1.0))
                for tokens in (1, 4, 9):
                    x = exact_activations(tokens, k, gen, active)
                    self.assertTrue(torch.equal(q8_1(x), x.double()))
                    expect = x.double() @ weights.double().T
                    # every partial sum of every order is a whole number of units
                    # below 2**24: exact in fp32
                    bound = (x.abs().double() @ weights.abs().double().T) / unit
                    ok = bound < 2**24
                    self.assertGreater(float(ok.double().mean()), 0.99)
                    for dtype in (torch.float32, torch.bfloat16):
                        for warps, per_block in GEOMETRIES:
                            y = gguf_vec_rows_matmul(
                                x.to(dtype), w, qtype, 8, per_block, warps
                            )
                            same = y == expect.to(dtype)
                            self.assertTrue(
                                bool((same | ~ok).all()),
                                f"type={qtype} {dtype} K={k} N={n} T={tokens} "
                                f"warps={warps} block={per_block}",
                            )
                            checked += int(ok.sum())
                            exact += int((same & ok).sum())
            print(f"warps exact type={qtype}: {exact} of {checked} bit-identical")
            self.assertEqual(exact, checked)

    def test_several_warps_a_row_real(self):
        """Real-valued inputs: the float64 product up to float rounding (ik types), the
        one-warp result up to the order of the fp32 sums (ggml types)."""
        gen = torch.Generator(device="cuda").manual_seed(163)
        for qtype in TYPES:
            worst = 0.0
            for k, n in ((256, 3), (HIDDEN, 37), (INTER, 64)):
                w = packed_rows(qtype, (n,), k, gen)
                weights = kernel_weights(w, qtype).double()
                x = torch.randn(9, k, generator=gen, device="cuda").bfloat16()
                xq = q8_1(x)
                expect = xq @ weights.T
                terms = (xq.abs() @ weights.abs().T).clamp_min(1e-30)
                for warps, per_block in GEOMETRIES:
                    y = gguf_vec_rows_matmul(x.float(), w, qtype, 8, per_block, warps)
                    ratio = float(((y.double() - expect).abs() / terms).max())
                    self.assertLessEqual(
                        ratio, FLOAT_BOUND, f"type={qtype} K={k} warps={warps}"
                    )
                    worst = max(worst, ratio)
            print(f"warps real type={qtype}: max |y - ref| / sum|terms| {worst:.2e}")
        for qtype in CLASSIC:
            k, n = 2560, 37
            w = self._classic_rows(qtype, n, k, 2000 * qtype)
            dense = torch.from_numpy(
                ref.dequantize(qtype, w.cpu().numpy(), k).astype(np.float64)
            ).cuda()
            x = torch.randn(9, k, generator=gen, device="cuda")
            one = gguf_vec_rows_matmul(x, w, qtype, 8, 8, 1).double()
            terms = (x.double().abs() @ dense.abs().T).clamp_min(1e-30)
            # the product itself, up to the activation rounding
            self.assertLessEqual(nmse(one, x.double() @ dense.T), NMSE_BOUND, qtype)
            for warps, per_block in GEOMETRIES:
                y = gguf_vec_rows_matmul(x, w, qtype, 8, per_block, warps).double()
                ratio = float(((y - one).abs() / terms).max())
                self.assertLessEqual(
                    ratio, ORDER_BOUND, f"type={qtype} warps={warps} block={per_block}"
                )

    def test_launch_shape(self):
        """The shape a call takes by itself, and its setting."""
        small = _VEC_ROWS_SMALL_WEIGHTS // HIDDEN
        dense, light = HIDDEN // 2 + 4, HIDDEN // 2 - 4  # packed row bytes
        # a small matrix at every batch size
        self.assertEqual(gguf_vec_rows_shape(16, small, HIDDEN, light, 157), (0, 1))
        self.assertEqual(gguf_vec_rows_shape(16, small + 1, HIDDEN, light, 157), (1, 8))
        # one row of input on long packed rows: the ik types by their row bytes,
        # ggml's Q4_0 and IQ4_XS
        self.assertEqual(gguf_vec_rows_shape(1, 17408, HIDDEN, dense, 144), (0, 1))
        self.assertEqual(gguf_vec_rows_shape(1, 17408, HIDDEN, light, 157), (1, 8))
        self.assertEqual(gguf_vec_rows_shape(1, 17408, HIDDEN, 2880, 2), (0, 1))
        self.assertEqual(gguf_vec_rows_shape(1, 17408, HIDDEN, 2720, 23), (0, 1))
        self.assertEqual(gguf_vec_rows_shape(1, 17408, HIDDEN, 4200, 14), (1, 8))
        self.assertEqual(gguf_vec_rows_shape(1, 17408, HIDDEN, 2880, 20), (1, 8))
        self.assertEqual(gguf_vec_rows_shape(4, 17408, HIDDEN, dense, 144), (1, 8))
        with envs.SGLANG_GGUF_VEC_ROW_WARPS.override(1):
            self.assertEqual(gguf_vec_rows_shape(1, 48, HIDDEN, dense, 144), (1, 8))
        with envs.SGLANG_GGUF_VEC_ROW_WARPS.override(4):
            self.assertEqual(gguf_vec_rows_shape(4, 17408, HIDDEN, dense, 144), (4, 1))
        with envs.SGLANG_GGUF_VEC_ROW_WARPS.override(9):
            with self.assertRaises(ValueError):
                gguf_vec_rows_shape(1, 48, HIDDEN, dense, 144)
        with envs.SGLANG_GGUF_VEC_ROWS_PER_PASS.override(GGUF_VEC_ROWS_MAX + 1):
            with self.assertRaises(ValueError):
                gguf_a8_vec_matmul(
                    torch.zeros(1, 256, device="cuda"),
                    torch.zeros(1, 140, dtype=torch.uint8, device="cuda"),
                    144,
                )
        # the dense entry of the GGUF layer: the setting at 0 is the MoE kernel itself,
        # at its default the product within the activation rounding of it
        gen = torch.Generator(device="cuda").manual_seed(164)
        w = packed_rows(144, (384,), HIDDEN, gen)
        ids = torch.zeros(6, 1, dtype=torch.int32, device="cuda")
        x = torch.randn(6, HIDDEN, generator=gen, device="cuda").bfloat16()
        moe = gguf_moe_a8_vec(x, w[None], ids, 1, 144, 384, 6)
        with envs.SGLANG_GGUF_VEC_ROWS_PER_PASS.override(0):
            self.assertTrue(torch.equal(gguf_a8_vec_matmul(x, w, 144), moe))
        self.assertLessEqual(nmse(gguf_a8_vec_matmul(x, w, 144), moe), 1e-6)
        self.assertEqual(tuple(gguf_vec_rows_matmul(x[:0], w, 144).shape), (0, 384))

    def test_ggml_types_in_the_layer(self):
        """A dense layer of a ggml type at a vector-size batch below its first batched
        row (or at SGLANG_GGUF_CLASSIC_MMQ=legacy) runs the dense vector kernel: with
        one warp a weight row the AOT vector kernel's bits."""
        gen = torch.Generator(device="cuda").manual_seed(166)
        for qtype in CLASSIC:
            k, n = 2560, 200
            w = self._classic_rows(qtype, n, k, 4000 * qtype)
            for tokens in (1, 2):
                x = torch.randn(tokens, k, generator=gen, device="cuda").bfloat16()
                self.assertTrue(gguf_vec_rows_serves(x, w, qtype))
                # from a type's first batched row (_CLASSIC_DENSE_MMQ_MIN_ROWS) the
                # layer runs the batched MMQ kernel; the vector branch is then the
                # one of SGLANG_GGUF_CLASSIC_MMQ=legacy
                batched = gguf_layer.native_dense_route(x, w, qtype) == "mmq"
                with (
                    envs.SGLANG_GGUF_CLASSIC_MMQ.override("legacy")
                    if batched
                    else nullcontext()
                ):
                    y = gguf_layer.fused_mul_mat_gguf(x, w, qtype)
                    self.assertTrue(torch.equal(y, gguf_vec_rows_matmul(x, w, qtype)))
                    if qtype in AOT_OLDER_TYPES:
                        continue
                    aot = gguf_layer.ggml_mul_mat_vec_a8(w, x, qtype, n)
                    with envs.SGLANG_GGUF_VEC_ROW_WARPS.override(1):
                        self.assertTrue(
                            torch.equal(
                                gguf_layer.fused_mul_mat_gguf(x, w, qtype), aot
                            ),
                            f"type={qtype} T={tokens}",
                        )
                self.assertLessEqual(nmse(y, aot), 1e-6, f"type={qtype} T={tokens}")
        # the calls that keep the AOT kernel
        w = self._classic_rows(12, 8, 512, 1)
        x = torch.randn(2, 512, generator=gen, device="cuda").bfloat16()
        self.assertTrue(gguf_vec_rows_serves(x, w, 12))
        self.assertFalse(gguf_vec_rows_serves(x.double(), w, 12))
        self.assertFalse(gguf_vec_rows_serves(x[:, :256], w, 12))
        self.assertFalse(gguf_vec_rows_serves(x.t().contiguous().t(), w, 12))
        self.assertFalse(gguf_vec_rows_serves(x, w, 144))
        buf = torch.zeros(8 * w.shape[1] + 2, dtype=torch.uint8, device="cuda")
        odd = buf[1 : 1 + 8 * w.shape[1]].view(8, -1)
        self.assertFalse(gguf_vec_rows_serves(x, odd, 12))

    def test_graph_replay_matches_eager(self):
        gen = torch.Generator(device="cuda").manual_seed(165)
        for qtype in (144, 155, 139, 12):
            if qtype in CLASSIC:
                w = self._classic_rows(qtype, 200, HIDDEN, 7)
            else:
                w = packed_rows(qtype, (200,), HIDDEN, gen)
            for tokens in (1, 5, 16, 20):
                x = torch.randn(tokens, HIDDEN, generator=gen, device="cuda").bfloat16()
                eager = gguf_vec_rows_matmul(x, w, qtype)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = gguf_vec_rows_matmul(x, w, qtype)
                x2 = torch.randn(
                    tokens, HIDDEN, generator=gen, device="cuda"
                ).bfloat16()
                expect = gguf_vec_rows_matmul(x2, w, qtype)
                x.copy_(x2)
                graph.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(out, expect), f"type={qtype} T={tokens}")
                self.assertFalse(torch.equal(out, eager))

    def test_ggml_types_off_the_kernel(self):
        """A ggml type keeps the AOT vector kernel where the dense one does not take the
        call: with SGLANG_GGUF_VEC_ROWS_PER_PASS=0 (the kernel off: the AOT kernel's
        bits, no exception), and for packed rows 2 bytes off a 4-byte address of a type
        whose blocks hold a half2 (d, m) pair (Q4_1, Q5_1, Q2_K, Q4_K, Q5_K) or whose
        dot product loads its codes as 32-bit words (IQ4_XS, IQ1_M)."""
        gen = torch.Generator(device="cuda").manual_seed(167)
        k, n = 512, 8
        for qtype in CLASSIC:
            w = self._classic_rows(qtype, n, k, 5000 + qtype)
            x = torch.randn(2, k, generator=gen, device="cuda").bfloat16()
            aot = gguf_layer.ggml_mul_mat_vec_a8(w, x, qtype, n)
            # two rows: the batched MMQ kernel's from a type's first batched row, so
            # the vector branch is the one of SGLANG_GGUF_CLASSIC_MMQ=legacy
            with (
                envs.SGLANG_GGUF_VEC_ROWS_PER_PASS.override(0),
                envs.SGLANG_GGUF_CLASSIC_MMQ.override("legacy"),
            ):
                self.assertFalse(gguf_vec_rows_serves(x, w, qtype))
                y = gguf_layer.fused_mul_mat_gguf(x, w, qtype)
            self.assertTrue(torch.equal(y, aot), f"type={qtype}")
            rb = w.shape[1]
            buf = torch.zeros(n * rb + 8, dtype=torch.uint8, device="cuda")
            for offset in (2, 4):
                view = buf[offset : offset + n * rb].view(n, rb)
                served = offset == 4 or qtype not in (3, 7, 10, 12, 13, 23, 29)
                self.assertEqual(
                    gguf_vec_rows_serves(x, view, qtype),
                    served,
                    f"type={qtype} offset={offset}",
                )


class TestGgufVecRowsPastTheMatrix(CustomTestCase):
    """Several warps a weight row and several weight rows a CTA on a matrix whose
    height is off the CTA: the last CTA's rows past the matrix reach the barrier of
    the several-warp form and write nothing, and every live row has the bits of one
    weight row a CTA. With one warp a row the result stays the MoE vector kernel's."""

    QTYPES = (144, 155, 2, 23)  # IQ4_KS, IQ4_KT, Q4_0, IQ4_XS

    @classmethod
    def setUpClass(cls):
        builders = []
        for qtype in cls.QTYPES:
            for dtype in (torch.float32, torch.bfloat16):
                builders.append(lambda t=qtype, d=dtype: _jit_gguf_moe_vec_module(d, t))
                builders.append(
                    lambda t=qtype, d=dtype: _jit_gguf_vec_rows_module(d, t)
                )
        parallel_compile(builders, max_workers=3)

    def test_rows_past_the_matrix(self):
        gen = torch.Generator(device="cuda").manual_seed(168)
        k = 1024
        for qtype in self.QTYPES:
            for n in (1, 3, 7, 37):
                if qtype in CLASSIC:
                    w = TestGgufVecRows._classic_rows(qtype, n, k, 100 * qtype + n)
                else:
                    w = packed_rows(qtype, (n,), k, gen)
                ids = torch.zeros(5, 1, dtype=torch.int32, device="cuda")
                for dtype in (torch.float32, torch.bfloat16):
                    x = torch.randn(5, k, generator=gen, device="cuda").to(dtype)
                    moe = gguf_moe_a8_vec(x, w[None], ids, 1, qtype, n, 5)
                    one = gguf_vec_rows_matmul(x, w, qtype, 8, 3, 1)
                    self.assertTrue(torch.equal(one, moe), f"type={qtype} N={n}")
                    for warps, per_block in ((2, 2), (2, 3), (4, 2), (2, 4)):
                        alone = gguf_vec_rows_matmul(x, w, qtype, 8, 1, warps)
                        y = gguf_vec_rows_matmul(x, w, qtype, 8, per_block, warps)
                        self.assertTrue(
                            torch.equal(y, alone),
                            f"type={qtype} {dtype} N={n} warps={warps} "
                            f"block={per_block}",
                        )
        # more warps than a CTA holds: refused
        with self.assertRaises(Exception):
            gguf_vec_rows_matmul(x, w, qtype, 8, 4, 4)
        torch.cuda.synchronize()


if __name__ == "__main__":
    unittest.main()
