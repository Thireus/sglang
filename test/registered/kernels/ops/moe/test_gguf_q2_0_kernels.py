"""The matmul kernels of Q2_0 (ggml id 42: blocks of a half scale and 64 two-bit codes) and
PQ2_0 (142: the same with 128 codes).

The loader stores Q1_0_G128, PTQ1_0 and the 8-row repacks of the four as such rows too, where
a row has more than one scale (gguf_ik/ternary.py).

* Every weight on its own: activations with one value each, 127 x 2**-7 in column k of row k,
  are exact in Q8_1, so output (k, n) is weight (n, k) times 127 / 128 to the last bit. Every
  kernel (dense vector and tensor-core, MoE single-route, multi-route, 16-route, wide-block
  and staged) must give the numpy reference's values, which are checked against ik_llama.cpp's
  dequantiser (test_gguf_ik_ternary.py). A changed code must change the output.
* The source types through the loader's re-encoding: a dense layer multiplies the mixed-scale
  rows on these kernels, not by dequantising; the launch shapes and row limits it picks.
* An all-GGUF MoE layer: every kernel against the one whose arithmetic it keeps, graph
  replays on new inputs with the output filled with NaN before each, and no module loaded in
  service.
"""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sglang.kernels.ops.moe import (
    gguf_moe_cold_sum,
    gguf_moe_mmq,
    gguf_moe_mmq_staged,
    gguf_moe_mmq_wide,
    gguf_moe_vec,
    gguf_moe_vec_multi,
)
from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)
from sglang.srt.layers.quantization import gguf as layer
from sglang.srt.model_loader.gguf_ik import ternary
from sglang.srt.model_loader.gguf_ik.types import BY_NAME
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels import ggml_quant_reference as ref
from sglang.test.kernels import ggml_quant_reference_ternary as sources
from sglang.test.kernels.gguf_kernel_rows import kernel_rows
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=200, stage="nightly", runner_config="1-gpu-large")

TYPES = (42, 142)  # Q2_0, PQ2_0
HOT = 127.0 / 128.0
EXPERTS, AT = 3, 1  # the matrix is one expert of three in the MoE calls


def _kernels(qtype, n):
    """(name, call): call(x [T, K], rows uint8 [n, row bytes]) -> [T, n]."""

    def experts(x, w):
        ids = torch.full((x.shape[0], 1), AT, dtype=torch.int32, device="cuda")
        return torch.stack([w.flip(0), w, w ^ 1]).contiguous(), ids

    def vec(x, w):
        e, ids = experts(x, w)
        return gguf_moe_vec.gguf_moe_a8_vec(x, e, ids, 1, qtype, n, x.shape[0])

    def routed(op, block):
        def call(x, w):
            e, ids = experts(x, w)
            aligned = moe_align_block_size(ids, block, EXPERTS, pad_expert_ids=True)
            return op(x, e, *aligned, qtype, n, 1, x.shape[0], block)

        return call

    yield "moe vector", vec
    for routes in (2, 4, 8):
        yield (
            f"moe {routes} routes",
            routed(gguf_moe_vec_multi.gguf_moe_vec_multi, routes),
        )
    yield "moe mmq", routed(gguf_moe_mmq.gguf_moe_mmq, 16)
    yield "moe wide", routed(gguf_moe_mmq_wide.gguf_moe_mmq_wide, 64)
    for wide in (32, 64):
        yield (
            f"moe staged {wide}",
            routed(gguf_moe_mmq_staged.gguf_moe_mmq_staged, wide),
        )
    for rows, warps in ((1, 1), (5, 1), (16, 1), (1, 0), (8, 4)):
        yield (
            f"dense vector {rows} rows {warps} warps",
            lambda x, w, r=rows, a=warps: gguf_moe_vec.gguf_vec_rows_matmul(
                x, w, qtype, rows_per_pass=r, warps_per_row=a
            ),
        )
    for tile in gguf_moe_mmq.GGUF_MMQ_DENSE_TILES:
        for ranges in (0, 37):
            yield (
                f"dense mmq {tile} ranges {ranges}",
                lambda x, w, t=tile, r=ranges: gguf_moe_mmq.gguf_mmq_matmul(
                    x, w, qtype, tile=t, ranges=r
                ),
            )


class TestQ2_0EveryWeight(CustomTestCase):
    @torch.inference_mode()
    def test_every_weight_through_every_kernel(self):
        rng = np.random.default_rng(4200)
        for qtype, name in zip(TYPES, ("Q2_0", "PQ2_0")):
            for k, n in ((256, 4), (768, 200)):
                rows = sources.random_source(name, n, k, rng, False)
                want = torch.from_numpy(ref.dequantize(qtype, rows, k)).cuda()
                w = torch.from_numpy(rows).cuda()
                changed = w.clone()
                changed[0, 2] ^= 1  # the first code of the first row
                for dtype in (torch.float32, torch.bfloat16):
                    x = torch.zeros(k, k, dtype=dtype, device="cuda")
                    x.fill_diagonal_(HOT)
                    exact = (want.double() * HOT).T.to(dtype)
                    for kernel, call in _kernels(qtype, n):
                        msg = f"{name} {kernel} K={k} N={n} {dtype}"
                        self.assertTrue(torch.equal(call(x, w), exact), msg)
                        self.assertFalse(torch.equal(call(x, changed), exact), msg)

    @torch.inference_mode()
    def test_sources_reach_the_kernels(self):
        rng = np.random.default_rng(4201)
        gen = torch.Generator(device="cuda").manual_seed(4201)
        n, k = 256, 1024
        for name in ("Q2_0", "PQ2_0", "Q1_0_G128", "PTQ1_0", "Q2_0_R8", "PTQ1_0_R8"):
            rows = sources.random_source(name, n, k, rng, False)
            tensor = SimpleNamespace(
                name="w", shape=np.array([k, n]), data=rows, tensor_type=BY_NAME[name]
            )
            served, packed = ternary.recode(BY_NAME[name], tensor)
            qtype = int(served)
            self.assertEqual(qtype, 42 if name.startswith("Q2_0") else 142, name)
            w = torch.from_numpy(np.ascontiguousarray(packed)).cuda()
            dense = torch.from_numpy(ref.dequantize(qtype, packed, k)).cuda()
            for tokens, route in ((1, "vec"), (40, "mmq")):
                x = torch.randn(tokens, k, generator=gen, device="cuda").bfloat16()
                self.assertEqual(layer.native_dense_route(x, w, qtype), route, name)
                got = layer.fused_mul_mat_gguf(x, w, qtype).float()
                want = x.float() @ dense.T
                self.assertLess(
                    float((got - want).abs().max()), 2e-2 * float(want.abs().max())
                )

    def test_launch_shapes_and_row_limits(self):
        shape, limit = gguf_moe_vec.gguf_vec_rows_shape, layer.native_vec_max_rows
        for qtype, step in ((42, 72), (142, 68)):
            row_bytes = lambda k: k // 256 * step
            wide, high, small = (5120, 17408), (17408, 5120), (2048, 5120)
            for (n, k), tokens, want in (
                (wide, 1, (1, 8)),
                (wide, 4, (2, 4)),
                (high, 4, (1, 8)),
                (small, 1, (0, 1)),
                (small, 4, (2, 4)),
                ((512, 5120), 4, (0, 1)),
            ):
                self.assertEqual(shape(tokens, n, k, row_bytes(k), qtype), want)
            self.assertEqual(limit(qtype), 4)
            self.assertEqual(limit(qtype, *high), 4)
            self.assertEqual(limit(qtype, *wide), 3 if qtype == 42 else 4)
            self.assertEqual(limit(qtype, *small), 6)
            self.assertEqual(limit(qtype, 512, 5120), 8)


HIDDEN, INTER, MOE_EXPERTS, TOP_K = 1024, 512, 32, 8


class _MoeLayer:
    """The cases of one type (``qtype``)."""

    def setUp(self):
        self.gen = torch.Generator(device="cuda").manual_seed(4202)
        q = self.qtype
        self.w13 = kernel_rows(q, (MOE_EXPERTS, 2 * INTER), HIDDEN, self.gen)
        self.w2 = kernel_rows(q, (MOE_EXPERTS, HIDDEN), INTER, self.gen)

    def batch(self, tokens, inactive=0.1):
        shape = (tokens, MOE_EXPERTS)
        x = torch.randn(tokens, HIDDEN, generator=self.gen, device="cuda") * 0.05
        ids = torch.rand(shape, generator=self.gen, device="cuda").argsort(1)
        ids = ids[:, :TOP_K].int().contiguous()
        drop = torch.rand(ids.shape, generator=self.gen, device="cuda") < inactive
        ids[drop] = -1
        weights = torch.rand(ids.shape, generator=self.gen, device="cuda") + 0.05
        return x.bfloat16(), weights, ids

    def run_layer(self, mode, batch, **switches):
        x, weights, ids = batch
        with ExitStack() as stack:
            stack.enter_context(envs.SGLANG_GGUF_MOE_KERNEL.override(mode))
            for name, value in switches.items():
                stack.enter_context(getattr(envs, name).override(value))
            return layer.fused_moe_gguf(
                x, self.w13, self.w2, weights, ids, self.qtype, self.qtype, "silu"
            )

    def choice(self, tokens):
        types = (self.qtype, self.qtype)
        served = layer.moe_native_kernels(self.w13, self.w2, *types, tokens * TOP_K)
        fast = layer.moe_fast_kernels(self.w13, self.w2, *types, *served)
        return layer.select_moe_kernel(
            "auto", tokens, TOP_K, MOE_EXPERTS, *types, *served, *fast
        )[0]

    @torch.inference_mode()
    def test_every_kernel_keeps_its_reference_bits(self):
        for tokens in (1, 3, 18, 65, 512):
            batch = self.batch(tokens)
            vec, mmq = self.run_layer("vec", batch), self.run_layer("mmq", batch)
            self.assertTrue(bool(vec.isfinite().all()))
            self.assertGreater(float(vec.float().abs().max()), 0.0)
            close = (vec.float() - mmq.float()).abs().max()
            self.assertLess(float(close), 2e-2 * float(vec.float().abs().max()))
            for routes in (2, 4, 8):
                got = self.run_layer("vecm", batch, SGLANG_GGUF_MOE_VECM_ROUTES=routes)
                self.assertTrue(torch.equal(got, vec), f"T={tokens} {routes} routes")
            self.assertTrue(torch.equal(self.run_layer("wide", batch), mmq))
            for block in (32, 64):
                got = self.run_layer("staged", batch, SGLANG_GGUF_MOE_MMQ_STAGED=block)
                self.assertTrue(torch.equal(got, mmq), f"T={tokens} staged {block}")
            want = vec if self.choice(tokens) in ("vec", "vecm") else mmq
            self.assertTrue(torch.equal(self.run_layer("auto", batch), want))

    @torch.inference_mode()
    def test_graph_replay_on_new_inputs(self):
        for tokens in (1, 6, 200):
            batch = self.batch(tokens)
            self.run_layer("auto", batch)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = self.run_layer("auto", batch)
            for inactive in (0.0, 0.5, 1.0, 0.1):
                for old, new in zip(batch, self.batch(tokens, inactive)):
                    old.copy_(new)
                out.fill_(float("nan"))
                graph.replay()
                want = self.run_layer("auto", batch)
                self.assertTrue(torch.equal(out, want), f"T={tokens} {inactive}")

    @torch.inference_mode()
    def test_the_layer_builds_its_modules_at_load(self):
        ops = (
            gguf_moe_cold_sum,
            gguf_moe_mmq,
            gguf_moe_mmq_staged,
            gguf_moe_mmq_wide,
            gguf_moe_vec,
            gguf_moe_vec_multi,
        )
        moe = SimpleNamespace(
            w13_qweight=self.w13,
            w13_qweight_type=SimpleNamespace(weight_type=self.qtype),
            w2_qweight=self.w2,
            w2_qweight_type=SimpleNamespace(weight_type=self.qtype),
            top_k=TOP_K,
            materialize_gguf_weights=lambda: None,
        )
        layer.GGUFMoEMethod(layer.GGUFConfig()).process_weights_after_loading(moe)
        loads, kernels = [], set()
        with ExitStack() as stack:
            for op in ops:

                def counting(*args, _real=op.load_jit, **kwargs):
                    loads.append(args[0])
                    return _real(*args, **kwargs)

                stack.enter_context(patch.object(op, "load_jit", counting))
            for tokens in (1, 4, 8, 16, 300, 2048):
                kernels.add(self.choice(tokens))
                self.run_layer("auto", self.batch(tokens))
        self.assertLessEqual({"vec", "vecm"}, kernels)
        self.assertGreater(len(kernels), 2)
        self.assertEqual(loads, [], "modules loaded in service")


class TestQ2_0MoeLayer(_MoeLayer, CustomTestCase):
    qtype = 42


class TestPq2_0MoeLayer(_MoeLayer, CustomTestCase):
    qtype = 142


if __name__ == "__main__":
    unittest.main()
