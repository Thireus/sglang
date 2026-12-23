"""The IQ1 types' own single-route vector kernel (several rows of an expert a warp).

* ``gguf_moe_vec_iq1`` against ``gguf_moe_a8_vec``, bit for bit, on random valid rows of
  IQ1_S, IQ1_M, IQ1_S_R4 and IQ1_M_R4: both projections, 1 to 54 tokens, routes with
  repeats, negative ids, none or all active, one expert on every route; 2, 4 and 8 rows a
  warp, 1 to 16 warps a CTA, grids of one CTA to one a job; the experts in two tensors
  (``expert_range``, ``out``); prequantized rows; fp16 and fp32; every codebook entry,
  scale and shift sign of a type occurs. The output buffer starts as NaN: a row the
  kernel must not write stays NaN.
* The vector projection of an all-GGUF MoE layer on all 41 types: these four take the
  IQ1 kernel, the other 37 ``gguf_moe_a8_vec`` with the arguments as given, and every
  type gives the single-route kernel's bits.
* The load up to which it serves a layer.
* The layer with the kernel on and off, 1 to 4 tokens; one CUDA-graph capture replayed on
  new inputs over a poisoned output; the module is built when the layer is loaded.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.moe import gguf_moe_vec_iq1 as op
from sglang.kernels.ops.moe.gguf_moe_vec import (
    gguf_moe_a8_vec,
    gguf_moe_a8_vec_quantize,
)
from sglang.srt.environ import envs
from sglang.srt.layers.quantization import gguf as layer
from sglang.srt.layers.quantization.gguf import GGUFConfig, fused_moe_gguf
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.gguf_kernel_rows import RECIPE_ORDER, kernel_rows
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="nightly", runner_config="1-gpu-large")

HIDDEN, INTER, TOP_K, EXPERTS = 1024, 512, 8, 128
IQ1_S, IQ1_M, IQ1_S_R4, IQ1_M_R4 = 19, 29, 219, 229
TYPES = (IQ1_S, IQ1_M, IQ1_S_R4, IQ1_M_R4)


def _bits(t):
    return t.view(torch.int32 if t.dtype == torch.float32 else torch.int16)


def _routes(tokens, gen, experts=EXPERTS):
    """name -> int32 [tokens, TOP_K]; -1 = not a route."""
    rand = lambda: (
        torch.rand(tokens, experts, generator=gen, device="cuda")
        .argsort(1)[:, :TOP_K]
        .int()
    )
    third = rand()
    third[torch.rand(tokens, TOP_K, generator=gen, device="cuda") < 1 / 3] = -1
    full = lambda e: torch.full((tokens, TOP_K), e, dtype=torch.int32, device="cuda")
    return {
        "all active": rand(),
        "a third inactive": third,
        "none active": full(-1),
        "the last expert on every route": full(experts - 1),
    }


def _projection(name, qtype, ids, gen, dtype=torch.bfloat16, experts=EXPERTS):
    """(input, weight, ids, top_k, rows of an expert, rows of input) of one projection."""
    tokens = ids.shape[0]
    if name == "gate/up":
        k, n, top_k, m, pids = HIDDEN, 2 * INTER, TOP_K, tokens, ids.contiguous()
    else:
        k, n, top_k, m = INTER, HIDDEN, 1, tokens * TOP_K
        pids = ids.reshape(-1, 1).contiguous()
    x = torch.randn(m, k, generator=gen, device="cuda").to(dtype)
    return x, kernel_rows(qtype, (experts, n), k, gen), pids, top_k, n, m


def _batch(tokens, gen, inactive=0.1):
    x = (torch.randn(tokens, HIDDEN, generator=gen, device="cuda") * 0.05).bfloat16()
    ids = _routes(tokens, gen)["all active"]
    ids[torch.rand(tokens, TOP_K, generator=gen, device="cuda") < inactive] = -1
    weights = torch.rand(tokens, TOP_K, generator=gen, device="cuda") + 0.05
    return x, weights, ids.contiguous()


def _run(x, weights, ids, w13, w2, types, on=True):
    with envs.SGLANG_GGUF_MOE_VEC_IQ1.override(on):
        return fused_moe_gguf(x, w13, w2, weights, ids, *types, "silu")


class TestGgufMoeVecIq1(CustomTestCase):
    def _check(self, x, w, ids, top_k, qtype, n, m, msg, ref=None, **build):
        """The kernel into a buffer of NaN against the single-route kernel's rows."""
        if ref is None:
            ref = gguf_moe_a8_vec(x, w, ids, top_k, qtype, n, m)
        out = torch.full((m * top_k, n), float("nan"), dtype=x.dtype, device="cuda")
        got = op.gguf_moe_vec_iq1(x, w, ids, top_k, qtype, n, m, out=out, **build)
        self.assertIs(got, out)
        self.assertTrue(torch.equal(_bits(got), _bits(ref)), f"{msg} {build}")
        return ref

    @torch.inference_mode()
    def test_bits_of_the_single_route_kernel(self):
        for qtype in TYPES:
            gen = torch.Generator(device="cuda").manual_seed(9300 + qtype)
            compared = 0
            for name in ("gate/up", "down"):
                for tokens in (1, 4, 54):
                    for label, ids in _routes(tokens, gen).items():
                        x, w, pids, top_k, n, m = _projection(name, qtype, ids, gen)
                        msg = f"type {qtype} {name} T={tokens} {label}"
                        ref = self._check(x, w, pids, top_k, qtype, n, m, msg)
                        self.assertTrue(bool(ref.isfinite().all()), msg)
                        self.assertEqual(
                            int(ref.count_nonzero()) > ref.numel() // 3,
                            label != "none active",
                            msg,
                        )
                        for build in (
                            {"ctas": 1},
                            {"ctas": 97},
                            {"warps": 1, "ctas": 512},
                            {"warps": 16},
                            {"rows": 2},
                            {"rows": 8 if qtype == IQ1_M_R4 else 4, "warps": 4},
                        ):
                            self._check(
                                x, w, pids, top_k, qtype, n, m, msg, ref, **build
                            )
                            compared += 1
            print(f"iq1 type {qtype}: {compared} builds equal", flush=True)

    @torch.inference_mode()
    def test_other_dtypes_prequantized_rows_and_two_tensors(self):
        for qtype in TYPES:
            gen = torch.Generator(device="cuda").manual_seed(9400 + qtype)
            ids = _routes(4, gen)["a third inactive"]
            for name in ("gate/up", "down"):
                msg = f"type {qtype} {name}"
                if qtype == IQ1_M_R4:
                    for dtype in (torch.float16, torch.float32):
                        x, w, pids, top_k, n, m = _projection(
                            name, qtype, ids, gen, dtype
                        )
                        self._check(x, w, pids, top_k, qtype, n, m, f"{msg} {dtype}")
                x, w, pids, top_k, n, m = _projection(name, qtype, ids, gen)
                ref = gguf_moe_a8_vec(x, w, pids, top_k, qtype, n, m)
                quantized = gguf_moe_a8_vec_quantize(x, qtype)
                self._check(
                    x.new_zeros(x.shape),  # not read
                    w,
                    pids,
                    top_k,
                    qtype,
                    n,
                    m,
                    msg,
                    ref,
                    quantized_input=quantized,
                    prequantized=True,
                )
                # the experts in two tensors: each call writes the rows of its own experts
                # and the zeros of the inactive routes, and nothing else
                out = torch.full_like(ref, float("nan"))
                cut = EXPERTS // 3
                op.gguf_moe_vec_iq1(
                    x, w[:cut].contiguous(), pids, top_k, qtype, n, m,
                    expert_range=(0, cut), out=out,
                )  # fmt: skip
                flat = pids.reshape(-1)
                self.assertTrue(bool(out[flat >= cut].isnan().all()), msg)
                self.assertFalse(bool(out[flat < cut].isnan().any()), msg)
                op.gguf_moe_vec_iq1(
                    x, w[cut:].contiguous(), pids, top_k, qtype, n, m,
                    expert_range=(cut, EXPERTS), out=out,
                )  # fmt: skip
                self.assertTrue(
                    torch.equal(_bits(out), _bits(ref)), f"{msg} two tensors"
                )

    @torch.inference_mode()
    def test_only_the_iq1_types_leave_the_single_route_kernel(self):
        self.assertEqual(len(RECIPE_ORDER), 41)
        took = {}
        experts = 16
        for qtype in RECIPE_ORDER:
            gen = torch.Generator(device="cuda").manual_seed(9500 + qtype)
            ids = _routes(2, gen, experts)["a third inactive"]
            for name in ("gate/up", "down"):
                x, w, pids, top_k, n, m = _projection(
                    name, qtype, ids, gen, experts=experts
                )
                args = (x, w, pids, top_k, qtype, n, m)
                ref = gguf_moe_a8_vec(*args)
                with (
                    patch.object(
                        op, "gguf_moe_a8_vec", wraps=op.gguf_moe_a8_vec
                    ) as single,
                    patch.object(
                        op, "gguf_moe_vec_iq1", wraps=op.gguf_moe_vec_iq1
                    ) as own,
                ):
                    got = layer.ggml_moe_a8_vec(*args)
                self.assertTrue(torch.equal(_bits(got), _bits(ref)), f"{qtype} {name}")
                self.assertEqual(single.call_count + own.call_count, 1)
                call = (single if single.call_count else own).call_args
                self.assertTrue(all(a is b for a, b in zip(call.args, args)))
                self.assertEqual(call.kwargs, {})
                took.setdefault(qtype, set()).add(own.call_count)
        self.assertEqual({t for t, own in took.items() if own == {1}}, set(TYPES))
        self.assertEqual(
            {t for t, own in took.items() if own != {1}}, set(RECIPE_ORDER) - set(TYPES)
        )
        self.assertTrue(all(len(own) == 1 for own in took.values()))
        # experts whose rows are no whole groups, the switch, the earlier launches
        self.assertTrue(op.gguf_moe_vec_iq1_serves(IQ1_S, 1024))
        self.assertFalse(op.gguf_moe_vec_iq1_serves(IQ1_S, 1022))
        with envs.SGLANG_GGUF_MOE_VEC_IQ1.override(False):
            self.assertFalse(op.gguf_moe_vec_iq1_serves(IQ1_S, 1024))
        with envs.SGLANG_GGUF_MOE_KERNEL.override("legacy"):
            self.assertFalse(op.gguf_moe_vec_iq1_serves(IQ1_S, 1024))

    @torch.inference_mode()
    def test_the_layer_and_graph_replays(self):
        for types in (*((t, t) for t in TYPES), (IQ1_M_R4, 8)):
            gen = torch.Generator(device="cuda").manual_seed(9600 + types[0])
            w13 = kernel_rows(types[0], (EXPERTS, 2 * INTER), HIDDEN, gen)
            w2 = kernel_rows(types[1], (EXPERTS, HIDDEN), INTER, gen)
            for tokens in (1, 2, 4):
                for inactive in (0.0, 0.3):
                    batch = _batch(tokens, gen, inactive)
                    want = _run(*batch, w13, w2, types, on=False)
                    self.assertTrue(bool(want.isfinite().all()))
                    self.assertGreater(int(want.count_nonzero()), 0)
                    self.assertTrue(torch.equal(_run(*batch, w13, w2, types), want))
            held = _batch(2, gen)
            _run(*held, w13, w2, types)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = _run(*held, w13, w2, types)
            for step in range(20):
                for old, new in zip(held, _batch(2, gen, (0.0, 0.5, 1.0)[step % 3])):
                    old.copy_(new)
                out.fill_(float("nan"))
                graph.replay()
                want = _run(*held, w13, w2, types, on=False)
                self.assertTrue(torch.equal(out, want), f"{types} replay {step}")

    def test_the_load_it_serves_to(self):
        """Up to the types' MMQ load the vector kernel, never the multi-route one; with
        the switch off the multi-route kernel from half a route per expert on."""

        def kernel(tokens, types, experts=EXPERTS):
            served = {"vec": True, "mmq": True, "vecm": 4, "wide": 64, "staged": 64}
            return layer.select_moe_kernel(
                "auto", tokens, TOP_K, experts, *types, **served
            )[0]

        for qtype in TYPES:
            one = (qtype, qtype)
            # 128 experts, top-8: 8 tokens are half a route per expert, 32 are two
            self.assertEqual({kernel(t, one) for t in (1, 8, 16, 31)}, {"vec"})
            self.assertEqual(kernel(32, one), "staged")
            self.assertEqual(kernel(63, one, 256), "vec")
            in_use = layer.moe_kernels_in_use(
                "auto", TOP_K, EXPERTS, *one, True, True, 4, 64, 64
            )
            self.assertEqual({k for k, _ in in_use}, {"vec", "staged"})
            with envs.SGLANG_GGUF_MOE_VEC_IQ1.override(False):
                self.assertEqual({kernel(t, one) for t in (8, 16, 31)}, {"vecm"})
        # two IQ1 types: as one of them
        self.assertEqual({kernel(t, (IQ1_S, IQ1_M_R4)) for t in (1, 8, 31)}, {"vec"})
        # an IQ1 type and another type, either way round: the multi-route kernel from half
        # a route per expert on, as with the switch off
        for types in ((IQ1_M_R4, 8), (8, IQ1_M_R4), (IQ1_S, 144), (144, IQ1_S)):
            self.assertEqual(kernel(7, types), "vec")
            self.assertEqual({kernel(t, types) for t in (8, 31)}, {"vecm"})
            now = [kernel(t, types) for t in range(1, 80)]
            with envs.SGLANG_GGUF_MOE_VEC_IQ1.override(False):
                self.assertEqual([kernel(t, types) for t in range(1, 80)], now)
        self.assertEqual(kernel(8, (138, 138)), "vecm")

    @torch.inference_mode()
    def test_built_at_load(self):
        gen = torch.Generator(device="cuda").manual_seed(9700)
        w13 = kernel_rows(IQ1_M_R4, (EXPERTS, 2 * INTER), HIDDEN, gen)
        w2 = kernel_rows(IQ1_M_R4, (EXPERTS, HIDDEN), INTER, gen)
        moe = SimpleNamespace(
            w13_qweight=w13,
            w13_qweight_type=SimpleNamespace(weight_type=IQ1_M_R4),
            w2_qweight=w2,
            w2_qweight_type=SimpleNamespace(weight_type=IQ1_M_R4),
            top_k=TOP_K,
        )
        layer.GGUFMoEMethod(GGUFConfig()).process_weights_after_loading(moe)
        with patch.object(op, "load_jit", side_effect=AssertionError("built late")):
            out = _run(*_batch(1, gen, 0.0), w13, w2, (IQ1_M_R4, IQ1_M_R4))
        self.assertGreater(int(out.count_nonzero()), 0)


if __name__ == "__main__":
    unittest.main()
