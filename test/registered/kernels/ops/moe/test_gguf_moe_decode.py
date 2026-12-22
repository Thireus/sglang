"""The vector path of an all-GGUF MoE layer in four launches (gguf_moe_decode).

The reference is the layer under SGLANG_GGUF_MOE_KERNEL=legacy and the ops behind it: the
single-route vector kernel, silu_and_mul, the quantisation launch, the route weights and
moe_sum. None of them shares code with the two launches under test but the types' dot
products.

* ``gguf_moe_swiglu_q8`` against ``silu_and_mul`` and the vector kernel's quantisation, on
  the rows of the active routes: bf16 and fp16, widths on and off a multiple of 512, more
  rows than the kernel's grid, blocks of zeros, of subnormal and of huge values; the rows
  of the inactive routes and the padding are not touched.
* ``gguf_moe_vec_down_sum`` in every launch shape against the projection, the weights and
  the sum on their own.
* The layer on all 41 types, top-6 and top-8, fp16, the expert shapes of two published
  models, routes with inactive entries, one to seven tokens: ``torch.equal``.
* One CUDA-graph capture replayed on new activations, routes and weights each time, every
  buffer the captured call writes filled with NaN before each replay.
* What does not take them, and the modules built at load.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.moe import gguf_moe_decode as op
from sglang.kernels.ops.moe.gguf_moe_cold_sum import gguf_moe_cold_sum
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

register_cuda_ci(est_time=180, stage="nightly", runner_config="1-gpu-large")

SMALL = (1024, 512, 128)  # hidden, rows of gate, experts
IQ4_KS, IQ3_K, IQ2_KT, IQ1_M_R4, IQ1_S = 144, 138, 153, 229, 19
Q8_0, Q4_K, IQ4_XS, IQ3_KS = 8, 12, 23, 156
POISON = 0x5A5A5A5A


def _experts(types, shape, gen):
    hidden, inter, experts = shape
    w13 = kernel_rows(types[0], (experts, 2 * inter), hidden, gen)
    w2 = kernel_rows(types[1], (experts, hidden), inter, gen)
    return w13, w2


def _batch(tokens, top_k, shape, gen, inactive=0.1, dtype=torch.bfloat16):
    hidden, _, experts = shape
    x = (torch.randn(tokens, hidden, generator=gen, device="cuda") * 0.05).to(dtype)
    ids = (
        torch.rand(tokens, experts, generator=gen, device="cuda")
        .argsort(1)[:, :top_k]
        .int()
    )
    ids[torch.rand(tokens, top_k, generator=gen, device="cuda") < inactive] = -1
    weights = torch.rand(tokens, top_k, generator=gen, device="cuda") + 0.05
    return x, weights, ids.contiguous()


def _run(mode, x, weights, ids, w13, w2, types, activation="silu"):
    with envs.SGLANG_GGUF_MOE_KERNEL.override(mode):
        return fused_moe_gguf(x, w13, w2, weights, ids, *types, activation)


def _counted():
    return patch.object(layer, "gguf_moe_vec_down_sum", wraps=op.gguf_moe_vec_down_sum)


class TestGgufMoeDecode(CustomTestCase):
    @torch.inference_mode()
    def test_silu_with_the_quantisation(self):
        gen = torch.Generator(device="cuda").manual_seed(8100)
        for dtype in (torch.bfloat16, torch.float16):
            for columns in (32, 512, 1536, 2304, 8224):
                for rows in (1, 8, 4100 if columns == 512 else 56):
                    msg = f"{dtype} columns={columns} rows={rows}"
                    x = torch.randn(rows, 2 * columns, generator=gen, device="cuda")
                    x *= torch.rand(rows, 1, generator=gen, device="cuda") * 3
                    x[0, columns : columns + 32] = 0.0
                    if rows > 1:
                        tiny, huge = (
                            (1e-7, 1e4) if dtype == torch.float16 else (1e-38, 1e30)
                        )
                        x[1, columns : columns + 32] *= tiny
                        x[2, columns : columns + 32] *= huge
                    x = x.to(dtype)
                    ids = torch.zeros(rows, dtype=torch.int32, device="cuda")
                    if rows > 1:
                        off = torch.rand(rows, generator=gen, device="cuda") < 0.3
                        off[:3] = False
                        ids[off] = -1
                    want = gguf_moe_a8_vec_quantize(silu_and_mul(x), IQ3_KS)
                    real_empty = torch.empty

                    def poisoned(*args, **kwargs):
                        return real_empty(*args, **kwargs).fill_(POISON)

                    with patch.object(op.torch, "empty", poisoned):
                        got = op.gguf_moe_swiglu_q8(x, ids)
                    words = columns // 32 * 9
                    self.assertEqual(got.shape, want.shape, msg)
                    on = ids >= 0
                    self.assertTrue(
                        torch.equal(got[on][:, :words], want[on][:, :words]), msg
                    )
                    self.assertTrue(bool((got[~on] == POISON).all()), msg)
                    self.assertTrue(bool((got[:, words:] == POISON).all()), msg)

    @torch.inference_mode()
    def test_down_with_the_sum_in_every_launch_shape(self):
        hidden, inter, experts = SMALL
        for qtype in (IQ4_KS, Q8_0, IQ1_M_R4, IQ1_S):
            gen = torch.Generator(device="cuda").manual_seed(8200 + qtype)
            w2 = kernel_rows(qtype, (experts, hidden), inter, gen)
            for tokens, inactive in ((1, 0.0), (3, 0.3), (20, 0.1), (2, 1.0)):
                _, weights, ids = _batch(tokens, 8, SMALL, gen, inactive)
                routes = tokens * 8
                a = torch.randn(routes, inter, generator=gen, device="cuda").bfloat16()
                y = gguf_moe_a8_vec(a, w2, ids, 1, qtype, hidden, routes)
                want = gguf_moe_cold_sum(y, ids, weights, dense=True)
                quantized = gguf_moe_a8_vec_quantize(a, qtype)
                quantized[ids.view(-1) < 0] = -1  # NaN scales: must not be read
                for rows in op.GGUF_MOE_VEC_DOWN_SUM_ROWS:
                    for ctas in (0, 1, 97):
                        got = op.gguf_moe_vec_down_sum(
                            quantized, w2, ids, weights, qtype, inter, a.dtype,
                            rows=rows, ctas=ctas,
                        )  # fmt: skip
                        self.assertTrue(
                            torch.equal(got, want),
                            f"type {qtype} T={tokens} rows={rows} ctas={ctas}",
                        )

    def _compare(self, batch, w13, w2, types, msg, some=True):
        want = _run("legacy", *batch, w13, w2, types)
        self.assertTrue(bool(want.isfinite().all()), msg)
        self.assertEqual(bool(want.count_nonzero()), some, msg)
        with _counted() as called:
            got = _run("vec", *batch, w13, w2, types)
        self.assertEqual(called.call_count, 1, msg)
        self.assertTrue(torch.equal(got, want), msg)

    @torch.inference_mode()
    def test_the_layer_on_every_type(self):
        self.assertEqual(set(RECIPE_ORDER), set(op.GGUF_MOE_VEC_DOWN_SUM_TYPES))
        for qtype in RECIPE_ORDER:
            gen = torch.Generator(device="cuda").manual_seed(8600 + qtype)
            types = (qtype, qtype)
            w13, w2 = _experts(types, SMALL, gen)
            for tokens in (1, 3):
                for inactive in (0.0, 0.3, 1.0):
                    batch = _batch(tokens, 8, SMALL, gen, inactive)
                    msg = f"type {qtype} T={tokens} off={inactive}"
                    self._compare(batch, w13, w2, types, msg, inactive < 1.0)

    @torch.inference_mode()
    def test_the_layer_on_published_shapes_and_mixed_types(self):
        qwen, deepseek = (4096, 1536, 48), (7168, 2048, 24)
        for types, shape, top_k, dtype in (
            ((IQ4_KS, IQ4_KS), qwen, 8, torch.bfloat16),
            ((IQ3_K, IQ3_K), deepseek, 8, torch.bfloat16),
            ((IQ2_KT, Q8_0), SMALL, 8, torch.bfloat16),
            ((Q4_K, IQ4_XS), SMALL, 8, torch.bfloat16),
            ((IQ4_KS, IQ4_KS), SMALL, 6, torch.bfloat16),
            ((IQ3_KS, IQ3_KS), SMALL, 8, torch.float16),
        ):
            gen = torch.Generator(device="cuda").manual_seed(8700 + sum(types))
            w13, w2 = _experts(types, shape, gen)
            for tokens in (1, 4, 7):
                batch = _batch(tokens, top_k, shape, gen, 0.2, dtype)
                msg = f"{types} {shape} top-{top_k} {dtype} T={tokens}"
                self._compare(batch, w13, w2, types, msg)

    @torch.inference_mode()
    def test_graph_replay_on_new_inputs_over_poisoned_buffers(self):
        for types in ((IQ3_K, IQ3_K), (IQ1_M_R4, IQ1_M_R4)):
            gen = torch.Generator(device="cuda").manual_seed(8900)
            w13, w2 = _experts(types, SMALL, gen)
            held = _batch(2, 8, SMALL, gen)
            _run("auto", *held, w13, w2, types)
            torch.cuda.synchronize()
            written = []  # every buffer the captured call allocates
            real_empty, real_new = torch.empty, torch.Tensor.new_empty

            def keep(real):
                def call(*args, **kwargs):
                    written.append(real(*args, **kwargs))
                    return written[-1]

                return call

            graph = torch.cuda.CUDAGraph()
            with (
                patch.object(torch, "empty", keep(real_empty)),
                patch.object(torch.Tensor, "new_empty", keep(real_new)),
                torch.cuda.graph(graph),
            ):
                out = _run("auto", *held, w13, w2, types)
            # Q8_1 rows in, gate/up, Q8_1 rows of the SiLU, output
            self.assertEqual(len(written), 4)
            self.assertIs(out, written[-1])
            for step in range(60):
                new = _batch(2, 8, SMALL, gen, (0.0, 0.5, 1.0, 0.1)[step % 4])
                for old, value in zip(held, new):
                    old.copy_(value)
                for t in written:
                    t.view(torch.uint8).fill_(0xFF)  # NaN in bf16 and in a Q8_1 scale
                graph.replay()
                want = _run("legacy", *held, w13, w2, types)
                self.assertTrue(torch.equal(out, want), f"{types} replay {step}")

    @torch.inference_mode()
    def test_who_takes_them_and_the_build_at_load(self):
        types = (Q8_0, Q8_0)
        gen = torch.Generator(device="cuda").manual_seed(9000)
        w13, w2 = _experts(types, SMALL, gen)

        def calls(mode, batch, *args):
            with _counted() as called:
                _run(mode, *batch, w13, w2, types, *args)
            return called.call_count

        batch = _batch(1, 8, SMALL, gen, 0.0)
        self.assertEqual(calls("auto", batch), 1)
        self.assertEqual(calls("legacy", batch), 0)
        self.assertEqual(calls("auto", batch, "gelu"), 0)
        self.assertEqual(calls("auto", _batch(1, 4, SMALL, gen, 0.0)), 0)
        # from half a route per expert on: the multi-route kernel
        self.assertEqual(calls("auto", _batch(7, 8, SMALL, gen)), 1)
        self.assertEqual(calls("auto", _batch(8, 8, SMALL, gen)), 0)
        serve = lambda *args: op.gguf_moe_decode_serves(torch.bfloat16, *args)
        self.assertTrue(serve(Q8_0, 8, 1024, 1024))
        self.assertFalse(serve(Q8_0, 4, 1024, 1024))
        self.assertFalse(serve(Q8_0, 8, 1056, 1024))
        self.assertFalse(serve(Q8_0, 8, 1024, 1025))
        self.assertFalse(serve(9999, 8, 1024, 1024))

        moe = SimpleNamespace(
            w13_qweight=w13,
            w13_qweight_type=SimpleNamespace(weight_type=types[0]),
            w2_qweight=w2,
            w2_qweight_type=SimpleNamespace(weight_type=types[1]),
            top_k=8,
        )
        layer.GGUFMoEMethod(GGUFConfig()).process_weights_after_loading(moe)
        with patch.object(op, "load_jit", side_effect=AssertionError("built late")):
            out = _run("auto", *batch, w13, w2, types)
        self.assertTrue(bool(out.count_nonzero()))


if __name__ == "__main__":
    unittest.main()
