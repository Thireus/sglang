"""The matmul kernels of the FP4 GGUF types MXFP4 (39) and NVFP4_KS (168) against ik_llama.cpp's values.

Every kernel of the type table runs on the same packed rows: the MoE vector kernel (one route
and 2, 4 and 8 routes a CTA), the dense vector kernel (one and several warps a row), the
16-route, the wide-block and the staged MoE MMQ kernels, and the dense MMQ kernel (plain tiling
and stream-k). The reference is the fp64 product of the weights ik_llama.cpp's CPU
dequantiser gives (the numpy reference, which test_ggml_quant_reference.py holds to ik's library
bit for bit; with IK_LIBGGML set, ik's library itself) and the activations as the kernels
round them (Q8_1). An fp32 output must be within the rounding of the fp32 scales, products and
sums.

The rows: random codes and scales with a row scale of its own for every NVFP4_KS row (what
llama-quantize writes), every E8M0 exponent and every UE4M3 byte once, and with IK_LIBGGML rows of
ik's own quantiser. Bit equality between the kernels of a type is test_gguf_moe_vec_multi_types.py
and test_gguf_moe_staged_types.py, which walk every type of the table.

The layers: an all-GGUF MoE layer whose NVFP4_KS rows have scales of their own, on the Marlin MoE
kernel (gguf_native_moe.py) and on these kernels: no per-token loop at any batch size, every
module built at load, a captured call replayed on new inputs; a dense layer on the GGUF rows
runs the vector kernel, then the batched one.
"""

import os
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sglang.kernels.ops.moe import (
    gguf_moe_cold_sum,
)
from sglang.kernels.ops.moe import gguf_moe_mmq as mmq_op
from sglang.kernels.ops.moe import gguf_moe_mmq_staged as staged_op
from sglang.kernels.ops.moe import gguf_moe_mmq_wide as wide_op
from sglang.kernels.ops.moe import gguf_moe_vec as vec_op
from sglang.kernels.ops.moe import gguf_moe_vec_multi as vecm_op
from sglang.kernels.ops.moe import gguf_row_scale as row_scale_op
from sglang.kernels.ops.moe import moe_align as align_op
from sglang.kernels.ops.moe import moe_wna16_marlin as marlin_op
from sglang.kernels.ops.moe.gguf_moe_mmq import (
    GGUF_MOE_MMQ_TYPES,
    gguf_mmq_matmul,
    gguf_mmq_matmul_serves,
    gguf_moe_mmq,
)
from sglang.kernels.ops.moe.gguf_moe_mmq_staged import gguf_moe_mmq_staged
from sglang.kernels.ops.moe.gguf_moe_mmq_wide import gguf_moe_mmq_wide
from sglang.kernels.ops.moe.gguf_moe_vec import (
    GGUF_MOE_VEC_IK_TYPES,
    gguf_a8_vec_matmul_serves,
    gguf_moe_a8_vec,
    gguf_moe_vec_whole_rows,
    gguf_vec_rows_matmul,
)
from sglang.kernels.ops.moe.gguf_moe_vec_multi import gguf_moe_vec_multi
from sglang.kernels.ops.quantization.gguf_dequantize import gguf_dequantize
from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)
from sglang.srt.layers.quantization import gguf as layer
from sglang.srt.layers.quantization import gguf_native_bridge as bridge
from sglang.srt.model_loader.gguf_ik import types as T
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels import ggml_quant_reference as ref
from sglang.test.kernels.ggml_quant_reference_fp import KVALUES_MXFP4
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=300, stage="nightly", runner_config="1-gpu-large")

MXFP4, NVFP4_KS, F8_E4M3_KS, F8_E4M3_B128 = 39, 168, 169, 170
TYPES = (MXFP4, NVFP4_KS)
EXPERTS, TOP_K = 4, 3
MOE_TOP_K = 6  # of the layer cases
FLOAT_BOUND = 1e-6  # x sum of |terms|: fp32 rounding of the scales, products and sums
IK = os.environ.get("IK_LIBGGML")


def q8_1(x):
    """The activations as the kernels round them: a 32 values d = amax / 127 in fp32,
    q = roundf(x / d), and the products use half(d). float64 [T, K]."""
    t, k = x.shape
    xf = x.float().view(t, k // 32, 32)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    d = amax / torch.full_like(amax, 127.0)
    ratio = (xf / d).double()
    q = torch.sign(ratio) * torch.floor(ratio.abs() + 0.5)
    q = torch.where(amax > 0, q, torch.zeros_like(q))
    return (q * d.to(torch.float16).double()).view(t, k)


def ik_weights(qtype, rows, k):
    """float64 [n, k] on the GPU: ik's to_float of packed rows (numpy uint8 [n, row bytes])."""
    lib = ref.LibGGML(IK) if IK else None
    w = lib.dequant(qtype, rows, k) if lib else ref.dequantize(qtype, rows, k)
    return torch.from_numpy(np.asarray(w, np.float64)).cuda()


def random_rows(qtype, n, k, rng):
    """Random valid rows with moderate scales; a row scale of its own for every row."""
    rows = ref.random_rows(qtype, n, k, rng)
    if qtype == MXFP4:
        b = rows.reshape(n, k // 32, 17)
        b[..., 0] = rng.integers(111, 122, size=b.shape[:-1], dtype=np.uint8)
    return rows


def edge_rows(qtype, k, rng):
    """One row for every value of the scale byte (E8M0 up to 2^10, past which a bf16 sum of
    real activations is no use, and the smallest ones), each row all of that scale."""
    if qtype == MXFP4:
        scales = np.concatenate([np.arange(0, 4), np.arange(90, 139)]).astype(np.uint8)
        rows = random_rows(qtype, len(scales), k, rng)
        rows.reshape(len(scales), k // 32, 17)[..., 0] = scales[:, None]
    else:
        scales = np.arange(256).astype(np.uint8)
        rows = random_rows(qtype, 256, k, rng)
        rows[:, 4:].reshape(256, k // 64, 36)[..., :4] = scales[:, None, None]
    return rows


def quantiser_rows(qtype, n, k, rng):
    x = rng.standard_normal((n, k), dtype=np.float32) * 0.02
    x *= np.exp(rng.standard_normal((n, 1), dtype=np.float32))
    return ref.LibGGML(IK).quantize(qtype, x, np.ones(k, np.float32))


def routes(tokens, experts, top_k, gen, inactive=0.2):
    ids = torch.rand(tokens, experts, generator=gen, device="cuda").argsort(1)[
        :, :top_k
    ]
    ids = ids.to(torch.int32)
    if inactive:
        ids[torch.rand(tokens, top_k, generator=gen, device="cuda") < inactive] = -1
    return ids.contiguous()


def per_expert(fn):
    """A dense kernel on the routes of each expert."""

    def run(x, w, ids, qtype, top_k):
        flat = ids.reshape(-1)
        out = torch.zeros(flat.numel(), w.shape[1], dtype=x.dtype, device="cuda")
        for e in flat[flat >= 0].unique().tolist():
            r = (flat == e).nonzero().squeeze(1)
            out[r] = fn(x[r // top_k], w[e], qtype)
        return out

    return run


def aligned(fn, block, **kw):
    """A kernel that takes the routes grouped per expert in blocks."""

    def run(x, w, ids, qtype, top_k):
        s, e, p = moe_align_block_size(ids, block, w.shape[0], pad_expert_ids=True)
        return fn(x, w, s, e, p, qtype, w.shape[1], top_k, x.shape[0], block, **kw)

    return run


KERNELS = {
    "vec": lambda x, w, ids, q, top_k: gguf_moe_a8_vec(
        x, w, ids, top_k, q, w.shape[1], x.shape[0]
    ),
    "vecm2": aligned(gguf_moe_vec_multi, 2),
    "vecm4": aligned(gguf_moe_vec_multi, 4),
    "vecm8": aligned(gguf_moe_vec_multi, 8),
    "mmq16": aligned(gguf_moe_mmq, 16),
    "wide64": aligned(gguf_moe_mmq_wide, 64),
    "staged32": aligned(gguf_moe_mmq_staged, 32),
    "staged64": aligned(gguf_moe_mmq_staged, 64),
    "dense vec": per_expert(gguf_vec_rows_matmul),
    "dense vec warps": per_expert(
        lambda x, w, q: gguf_vec_rows_matmul(x, w, q, warps_per_row=0)
    ),
    "dense mmq16": per_expert(lambda x, w, q: gguf_mmq_matmul(x, w, q, 16)),
    "dense mmq128": per_expert(lambda x, w, q: gguf_mmq_matmul(x, w, q, 128)),
    "dense stream-k": per_expert(lambda x, w, q: gguf_mmq_matmul(x, w, q, 32, 37)),
}


def reference(x, weights, ids, top_k):
    """float64 [routes, N]: x[route // top_k] @ W[expert].T, 0 for a negative route."""
    flat = ids.reshape(-1)
    out = torch.zeros(
        flat.numel(), weights.shape[1], dtype=torch.float64, device="cuda"
    )
    for e in flat[flat >= 0].unique().tolist():
        r = (flat == e).nonzero().squeeze(1)
        out[r] = x[r // top_k] @ weights[e].T
    return out


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TestGGUFFp4Kernels(CustomTestCase):
    def _check(self, qtype, rows, k, tokens_list, gen, label, experts=EXPERTS):
        """fp32 outputs of every kernel on ``rows`` (experts x n rows) against ik's weights."""
        n = rows.shape[0] // experts
        weights = ik_weights(qtype, rows, k).view(experts, n, k)
        w = torch.from_numpy(rows).cuda().view(experts, n, -1).contiguous()
        top_k = min(TOP_K, experts)
        for tokens in tokens_list:
            x = torch.randn(tokens, k, generator=gen, device="cuda")
            ids = routes(tokens, experts, top_k, gen)
            xq = q8_1(x)
            want = reference(xq, weights, ids, top_k)
            terms = reference(xq.abs(), weights.abs(), ids, top_k).clamp_min(1e-300)
            off = ids.reshape(-1) < 0
            for name, fn in KERNELS.items():
                y = fn(x, w, ids, qtype, top_k)
                tag = f"{T.by_id(qtype).name} {label} {name} T={tokens}"
                self.assertEqual(int(y[off].count_nonzero()), 0, tag)
                ratio = float(((y.double() - want).abs() / terms).max())
                self.assertLessEqual(ratio, FLOAT_BOUND, tag)
                self.worst[name] = max(self.worst.get(name, 0.0), ratio)

    @torch.inference_mode()
    def test_every_kernel_against_ik_values(self):
        gen = torch.Generator(device="cuda").manual_seed(39)
        rng = np.random.default_rng(39)
        for qtype in TYPES:
            self.worst = {}
            # one step; a height off the 128-row tile and the row groups; a wide row
            for n, k in ((16, 256), (200, 768), (136, 4096)):
                rows = random_rows(qtype, EXPERTS * n, k, rng)
                self._check(qtype, rows, k, (1, 5, 70, 300), gen, f"{n}x{k}")
            rows = edge_rows(qtype, 512, rng)
            rows = np.concatenate([rows, rows])[: rows.shape[0] // 8 * 8]
            self._check(qtype, rows, 512, (3, 80), gen, "every scale", experts=1)
            if IK:
                rows = quantiser_rows(qtype, EXPERTS * 136, 1024, rng)
                self._check(qtype, rows, 1024, (4, 100), gen, "ik's quantiser")
            worst = ", ".join(f"{n} {v:.1e}" for n, v in self.worst.items())
            print(f"{T.by_id(qtype).name} |y - ref| / sum|terms|: {worst}")

    def test_tables(self):
        """Row sizes are the loader's; rows off a step of 256 values are not the kernels'."""
        for qtype in TYPES:
            t = T.by_id(qtype)
            self.assertIn(qtype, T.GGUF_NATIVE_IDS)
            self.assertNotIn(qtype, T.HOTCOLD_COLD_IDS)
            meta, block, alignment = GGUF_MOE_VEC_IK_TYPES[qtype]
            self.assertEqual(GGUF_MOE_MMQ_TYPES[qtype], (meta, block))
            step = 32 if qtype == MXFP4 else 64
            for k in range(step, 4096 + step, step):
                rb = T.row_size(t, k)
                whole = k % 256 == 0
                self.assertEqual(gguf_moe_vec_whole_rows(rb, qtype), whole)
                if whole:
                    self.assertEqual(rb, meta + k // 256 * block)
                    self.assertEqual(rb % alignment, 0)
        self.assertEqual(KVALUES_MXFP4.astype(int).tolist()[:8], [0, 1, 2, 3, 4, 6, 8, 12])  # fmt: skip

    def _moe(self, qtype, rng, hidden=1024, inter=512, experts=32, narrow=False):
        """A GGUF MoE layer object of random experts, loaded, and ik's weights. ``narrow``:
        NVFP4_KS block scales within a few powers of two in a row, as a quantiser's are."""
        r13 = random_rows(qtype, experts * 2 * inter, hidden, rng)
        r2 = random_rows(qtype, experts * hidden, inter, rng)
        if narrow and qtype == NVFP4_KS:
            for r in (r13, r2):
                b = r[:, 4:].reshape(r.shape[0], -1, 36)
                b[..., :4] = rng.integers(0x50, 0x7F, size=b[..., :4].shape)
                b[0, 0, :4] = 0  # a block of zeros, whatever its codes
                r[:, 4:] = b.reshape(r.shape[0], -1)
        w13 = torch.from_numpy(r13).cuda().view(experts, 2 * inter, -1).contiguous()
        w2 = torch.from_numpy(r2).cuda().view(experts, hidden, -1).contiguous()
        kind = lambda: SimpleNamespace(weight_type=qtype)
        obj = SimpleNamespace(
            w13_qweight=torch.nn.Parameter(w13, requires_grad=False),
            w2_qweight=torch.nn.Parameter(w2, requires_grad=False),
            w13_qweight_type=kind(),
            w2_qweight_type=kind(),
            top_k=MOE_TOP_K,
            materialize_gguf_weights=lambda: None,
        )
        method = layer.GGUFMoEMethod(layer.GGUFConfig())
        method.process_weights_after_loading(obj)
        ref13 = ik_weights(qtype, r13, hidden).view(experts, 2 * inter, hidden)
        ref2 = ik_weights(qtype, r2, inter).view(experts, hidden, inter)
        return obj, ref13, ref2

    def _layer(self, qtype, native, bound):
        """An all-GGUF MoE layer of ``qtype`` rows (a scale of its own a row but for MXFP4) at
        every batch size: on the Marlin MoE kernel (``native``) or on the GGUF rows. The output
        is the exact product's of ik's weights within ``bound`` (nmse), no batch runs the
        per-token loop, no module is loaded after the load (this test alone in its process),
        and a captured call replays on new activations, weights and routes."""
        rng = np.random.default_rng(168)
        gen = torch.Generator(device="cuda").manual_seed(168)
        switch = "none" if not native else "auto" if qtype in TYPES else "all"
        with patch.dict(os.environ, {bridge.SWITCH: switch}):
            obj, ref13, ref2 = self._moe(qtype, rng, narrow=native)
        marlin = getattr(obj, "gguf_native_moe", None)
        self.assertEqual(marlin is not None, native)
        w13, w2 = obj.w13_qweight, obj.w2_qweight
        experts, inter = ref2.shape[0], ref2.shape[2]

        def exact(x, weights, ids):
            out = torch.zeros_like(x, dtype=torch.float64)
            for e in range(experts):
                t, s = (ids == e).nonzero(as_tuple=True)
                if t.numel():
                    h = x[t].double() @ ref13[e].T
                    h = torch.nn.functional.silu(h[:, :inter]) * h[:, inter:]
                    out.index_add_(0, t, (h @ ref2[e].T) * weights[t, s, None].double())
            return out

        def call(x, weights, ids):
            if native:
                return marlin.apply(x, weights, ids)
            return layer.fused_moe_gguf(x, w13, w2, weights, ids, qtype, qtype, "silu")

        def batch(tokens):
            x = torch.randn(tokens, 1024, generator=gen, device="cuda") * 0.5
            ids = routes(tokens, experts, MOE_TOP_K, gen, 0.1 if tokens > 1 else 0)
            weights = torch.rand(tokens, MOE_TOP_K, generator=gen, device="cuda")
            return x.bfloat16(), weights, ids

        def kernel(tokens):
            served = layer.moe_native_kernels(w13, w2, qtype, qtype, tokens * MOE_TOP_K)
            self.assertEqual(served, (True, True))
            fast = layer.moe_fast_kernels(w13, w2, qtype, qtype, *served)
            return layer.select_moe_kernel(
                "auto", tokens, MOE_TOP_K, experts, qtype, qtype, *served, *fast
            )[0]

        used, loads = set(), []
        ops = (gguf_moe_cold_sum, mmq_op, staged_op, wide_op, vec_op, vecm_op)
        ops += (row_scale_op, marlin_op, align_op)
        with ExitStack() as stack:
            stack.enter_context(
                patch.object(layer, "fused_mul_mat_gguf", side_effect=AssertionError)
            )
            for op in ops:
                real = op.load_jit

                def counting(*args, _real=real, **kwargs):
                    loads.append(args[0])
                    return _real(*args, **kwargs)

                stack.enter_context(patch.object(op, "load_jit", counting))
            for tokens in (1, 2, 3, 6, 18, 54, 200, 1024):
                if not native:
                    used.add(kernel(tokens))
                x, weights, ids = batch(tokens)
                y, want = call(x, weights, ids).double(), exact(x, weights, ids)
                nmse = float(((y - want) ** 2).sum() / (want**2).sum())
                self.assertLessEqual(nmse, bound, f"T={tokens}")
        # the route alignment of the GGUF path is loaded at its first use, for every type
        self.assertEqual([n for n in loads if native or "align" not in n], [])
        if not native:
            self.assertTrue({"vec", "vecm", "staged"} <= used, used)
        if native:  # one token with inactive routes, first, in the middle and last
            for off in ([0], [2, 5], [0, 1, 2, 3, 4, 5]):
                x, weights, ids = batch(1)
                ids[0, off] = -1
                y, want = call(x, weights, ids).double(), exact(x, weights, ids)
                error, size = ((y - want) ** 2).sum(), (want**2).sum()
                self.assertLessEqual(
                    float(error), bound * float(size), f"without {off}"
                )
        for tokens in (1, 6, 200):
            x, weights, ids = batch(tokens)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = call(x, weights, ids)
            for _ in range(3):
                for dst, src in zip((x, weights, ids), batch(tokens)):
                    dst.copy_(src)
                out.fill_(float("nan"))
                graph.replay()
                y, want = out.double(), exact(x, weights, ids)
                nmse = float(((y - want) ** 2).sum() / (want**2).sum())
                self.assertLessEqual(nmse, bound, f"replay T={tokens}")
                if not native:  # Marlin's K-split sums are not ordered
                    self.assertTrue(torch.equal(out, call(x, weights, ids)))

    @torch.inference_mode()
    def test_mxfp4_moe_layer(self):
        self._layer(MXFP4, True, 5e-5)

    @torch.inference_mode()
    def test_nvfp4_moe_layer(self):
        self._layer(NVFP4_KS, True, 5e-5)

    @torch.inference_mode()
    def test_f8_ks_moe_layer(self):
        self._layer(F8_E4M3_KS, True, 5e-5)

    @torch.inference_mode()
    def test_f8_b128_moe_layer(self):
        self._layer(F8_E4M3_B128, True, 5e-5)

    @torch.inference_mode()
    def test_nvfp4_moe_layer_on_the_gguf_rows(self):
        self._layer(NVFP4_KS, False, 5e-4)

    @torch.inference_mode()
    def test_mxfp4_moe_layer_on_the_gguf_rows(self):
        self._layer(MXFP4, False, 5e-4)

    @torch.inference_mode()
    def test_row_scale_launches(self):
        """The three places a row scale is applied, against fp64: one rounding each, and no
        value of an inactive route's row reaches the output."""
        gen = torch.Generator(device="cuda").manual_seed(7)
        tokens, n, experts = 40, 512, 8
        rand = lambda *s: torch.randn(*s, generator=gen, device="cuda")
        half_ulp = 2.0**-8 * (1 + 1e-3)  # of a bf16 value, relative
        y, s = rand(tokens, n + 64).bfloat16(), rand(n) * 1e-3
        want = y[:, :n].double() * s.double()
        got = row_scale_op.gguf_row_scale(y, s)
        self.assertEqual(tuple(got.shape), (tokens, n))
        self.assertTrue(torch.equal(got, (y[:, :n].float() * s).bfloat16()))
        self.assertLessEqual(
            float(((got.double() - want) / want).abs().max()), half_ulp
        )
        for top_k in (1, 2, 6, 8):
            ids = routes(tokens, experts, top_k, gen, 0.3)
            off = ids.reshape(-1) < 0
            e = ids.reshape(-1).clamp_min(0).long()
            gu, sgu = rand(tokens * top_k, 2 * n).bfloat16(), rand(experts, 2 * n)
            gu[off] = float("nan")
            g, u = (gu.double() * sgu.double()[e]).chunk(2, dim=1)
            want = (g / (1 + torch.exp(-g)) * u).nan_to_num(0.0)
            want[off] = 0
            got = row_scale_op.gguf_moe_swiglu_row_scale(gu, ids, sgu).double()
            self.assertEqual(int(got[off].count_nonzero()), 0)
            err = (got - want).abs()
            self.assertTrue(bool((err <= half_ulp * want.abs() + 1e-30).all()))
            y, sd = rand(tokens * top_k, n).bfloat16(), rand(experts, n)
            y[off] = float("nan")
            weights = torch.rand(tokens, top_k, generator=gen, device="cuda")
            terms = y.double() * sd.double()[e] * weights.reshape(-1, 1).double()
            terms[off] = 0
            want = terms.view(tokens, top_k, n).sum(1)
            size = terms.abs().view(tokens, top_k, n).sum(1)
            got = row_scale_op.gguf_moe_sum_row_scale(y, ids, weights, sd).double()
            err = (got - want).abs()
            self.assertTrue(bool((err <= half_ulp * want.abs() + 1e-6 * size).all()))
            # one row of scales for every expert
            a = row_scale_op.gguf_moe_swiglu_row_scale(gu, ids, sgu[:1])
            b = row_scale_op.gguf_moe_swiglu_row_scale(
                gu, ids, sgu[:1].repeat(experts, 1)
            )
            self.assertTrue(torch.equal(a, b))
            a = row_scale_op.gguf_moe_sum_row_scale(y, ids, weights, sd[:1])
            b = row_scale_op.gguf_moe_sum_row_scale(
                y, ids, weights, sd[:1].repeat(experts, 1)
            )
            self.assertTrue(torch.equal(a, b))

    @torch.inference_mode()
    def test_dense_layer_routes(self):
        """Up to the type's rows the vector kernel, then the batched one; a width off 256
        dequantises; the bf16 output is the dequantised product's within the activation
        rounding."""
        rng = np.random.default_rng(41)
        gen = torch.Generator(device="cuda").manual_seed(41)
        for qtype in TYPES:
            for n, k in ((2304, 5120), (96, 1408)):
                rows = random_rows(qtype, n, k, rng)
                w = torch.from_numpy(rows).cuda()
                weights = ik_weights(qtype, rows, k)
                self.assertTrue(
                    torch.equal(
                        gguf_dequantize(w, qtype, torch.float32).double(), weights
                    )
                )
                limit = layer.native_vec_max_rows(qtype, n, k)
                for tokens in (1, limit, limit + 1, 300):
                    x = torch.randn(tokens, k, generator=gen, device="cuda").bfloat16()
                    route = layer.native_dense_route(x, w, qtype)
                    if k % 256:
                        self.assertIsNone(route)
                        self.assertFalse(gguf_a8_vec_matmul_serves(x, w, qtype))
                        self.assertFalse(gguf_mmq_matmul_serves(x, w, qtype))
                    else:
                        self.assertEqual(route, "vec" if tokens <= limit else "mmq")
                    y = layer.fused_mul_mat_gguf(x, w, qtype).double()
                    want = x.double() @ weights.T
                    nmse = float(((y - want) ** 2).sum() / (want**2).sum())
                    self.assertLessEqual(nmse, 5e-4, f"{qtype} {n}x{k} T={tokens}")

    def test_switch_none(self):
        """SGLANG_GGUF_NATIVE_TYPES=none keeps both types off the kernels."""
        with envs.SGLANG_GGUF_NATIVE_TYPES.override("none"):
            self.assertFalse(set(TYPES) & layer.native_vec_types())
        self.assertTrue(set(TYPES) <= layer.native_vec_types())


if __name__ == "__main__":
    unittest.main()
