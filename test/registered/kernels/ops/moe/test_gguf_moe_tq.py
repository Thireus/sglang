"""ik_llama.cpp's Gyro trellis types (TQK6 162, TQK7 163, TQ2_T 164, TQP5 165, TQP6 166, TQP7 167)
on the GGUF matmul kernels.

The kernels take ik_llama.cpp's GPU arithmetic: the codebook as int8 values with one scale for the
whole table, where the dequantiser reads ik's halves. So:

* the int8 table is ik's (its sha256), and the dequantiser's halves over the scale, rounded;
* every state of the trellis, at every kind of step (a window that wraps around the block's
  stream, one that does not), in both halves of a step of 256 values: a product with one non-zero
  activation is one value of the row, compared bit for bit with the value computed from the
  dequantiser's halves (test_gguf_dequantize_tq.py holds those to ik's CPU dequantiser), on the
  dense and the MoE vector kernels and on the tensor-core kernel;
* on random rows a product differs from the one of the dequantised weights by the int8 table's
  rounding, 0.85 % of the codebook's standard deviation, and by nothing else;
* an all-GGUF MoE layer runs these types on the vector, multi-route, wide-block and staged
  kernels with the bits of the kernel each stands for, builds them at load, and a captured graph
  follows new activations and routes.

The float products, the dense and MoE dispatch, merged layers and the host checks run on these
types in test_gguf_moe_ik_native.py; the bits of the multi-route, wide-block and staged kernels on
every route pattern in test_gguf_moe_vec_multi_types.py and test_gguf_moe_staged_types.py.
"""

import hashlib
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sglang.kernels.ops.moe.gguf_moe_mmq import gguf_mmq_matmul
from sglang.kernels.ops.moe.gguf_moe_vec import gguf_moe_a8_vec, gguf_vec_rows_matmul
from sglang.kernels.ops.quantization.gguf_dequantize import gguf_dequantize
from sglang.srt.environ import envs
from sglang.srt.layers.quantization import gguf as layer
from sglang.srt.layers.quantization.gguf import GGUFConfig, fused_moe_gguf
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels import ggml_quant_reference_tq as tq
from sglang.test.kernels.gguf_kernel_rows import kernel_rows
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=180, stage="nightly", runner_config="1-gpu-large")

HIDDEN, INTER, EXPERTS, TOP_K = 1024, 512, 32, 8


def _batch(tokens, gen, inactive=0.1):
    x = (torch.randn(tokens, HIDDEN, generator=gen, device="cuda") * 0.05).bfloat16()
    ids = torch.rand(tokens, EXPERTS, generator=gen, device="cuda").argsort(1)
    ids = ids[:, :TOP_K].int()
    if tokens > 1:
        ids[torch.rand(tokens, TOP_K, generator=gen, device="cuda") < inactive] = -1
    weights = torch.rand(tokens, TOP_K, generator=gen, device="cuda") + 0.05
    return x, weights, ids.contiguous()


def _experts(qtype, gen):
    w13 = kernel_rows(qtype, (EXPERTS, 2 * INTER), HIDDEN, gen)
    return w13, kernel_rows(qtype, (EXPERTS, HIDDEN), INTER, gen)


class TestBuildsAtLoad(CustomTestCase):
    """The first class of the file: no test has loaded a module of these types yet, so the
    modules counted at load are the ones a server builds there."""

    @torch.inference_mode()
    def test_no_module_is_loaded_by_a_forward(self):
        from sglang.kernels.ops.moe import (
            gguf_moe_cold_sum,
            gguf_moe_mmq,
            gguf_moe_mmq_staged,
            gguf_moe_mmq_wide,
            gguf_moe_vec,
            gguf_moe_vec_multi,
        )

        ops = (gguf_moe_cold_sum, gguf_moe_mmq, gguf_moe_mmq_staged)
        ops += (gguf_moe_mmq_wide, gguf_moe_vec, gguf_moe_vec_multi)
        method = layer.GGUFMoEMethod(GGUFConfig())
        for qtype in tq.TQ_TYPE_IDS:
            gen = torch.Generator(device="cuda").manual_seed(900 + qtype)
            w13, w2 = _experts(qtype, gen)
            kind = SimpleNamespace(weight_type=qtype)
            moe = SimpleNamespace(
                w13_qweight=w13,
                w13_qweight_type=kind,
                w2_qweight=w2,
                w2_qweight_type=kind,
                top_k=TOP_K,
                materialize_gguf_weights=lambda: None,
            )
            loads = []
            with ExitStack() as stack:
                for op in ops:
                    real = op.load_jit

                    def counting(*args, _real=real, **kwargs):
                        loads.append(args[0])
                        return _real(*args, **kwargs)

                    stack.enter_context(patch.object(op, "load_jit", counting))
                method.process_weights_after_loading(moe)
                at_load = sorted(loads)
                loads.clear()
                for tokens in (1, 2, 3, 4, 8, 12, 16, 40, 300):
                    x, weights, ids = _batch(tokens, gen)
                    fused_moe_gguf(x, w13, w2, weights, ids, qtype, qtype, "silu")
            # the single-route, multi-route, 16-route and staged kernels at least
            self.assertGreaterEqual(len(at_load), 4, f"type {qtype}: {at_load}")
            self.assertEqual(loads, [], f"type {qtype}: modules loaded in service")


class TestCodebook(CustomTestCase):
    def test_the_int8_codebook_is_ik_s(self):
        values = tq.codebook_i8()
        self.assertEqual(
            hashlib.sha256(values.tobytes()).hexdigest(), tq.CODEBOOK_I8_SHA256
        )
        halves = tq.codebook().view("<f2").astype(np.float64)
        scaled = halves / np.float64(tq.CODEBOOK_I8_SCALE)
        self.assertTrue(np.array_equal(np.rint(scaled), values))
        error = values * np.float64(tq.CODEBOOK_I8_SCALE) - halves
        self.assertLess(np.sqrt((error**2).mean()) / halves.std(), 0.0086)


class TestEveryState(CustomTestCase):
    @torch.inference_mode()
    def test_the_values_of_every_state(self):
        """An activation row with one 1 multiplies one value of each weight row: 127 steps of
        1/127, the scale rounded to a half."""
        eye = torch.eye(256, device="cuda")
        act = float((torch.ones(1) / torch.tensor(127.0)).half())
        scale = tq.CODEBOOK_I8_SCALE
        for qtype in tq.TQ_TYPE_IDS:
            blocks = tq.constructed_rows(qtype)
            blocks = blocks[: len(blocks) // 2 * 2]
            d = np.ascontiguousarray(blocks[:, :2]).view("<f2").astype(np.float32)
            one = blocks.copy()
            one[:, :2] = np.frombuffer(np.float16(1).tobytes(), np.uint8)
            halves = gguf_dequantize(torch.from_numpy(one).cuda(), qtype, torch.float32)
            ints = 127 * np.rint(halves.cpu().numpy() / np.float64(scale))
            ints = ints.astype(np.float32)
            # the kernels' products, each rounded to fp32 in the order they are taken
            vector = d * np.float32(np.float32(act) * scale) * ints
            tensor_core = ints * (d * scale) * np.float32(act)
            for first in (0, 1):  # each block in both halves of a step
                step = np.roll(blocks, first, axis=0).reshape(len(blocks) // 2, -1)
                w = torch.from_numpy(np.ascontiguousarray(step)).cuda()
                want = lambda v: torch.from_numpy(
                    np.roll(v, first, axis=0).reshape(-1, 256).T.copy()
                ).cuda()
                ids = torch.zeros((256, 1), dtype=torch.int32, device="cuda")
                for name, got, ref in (
                    ("tensor-core", gguf_mmq_matmul(eye, w, qtype), tensor_core),
                    ("dense vector", gguf_vec_rows_matmul(eye, w, qtype), vector),
                    (
                        "MoE vector",
                        gguf_moe_a8_vec(eye, w[None], ids, 1, qtype, len(w), 256),
                        vector,
                    ),
                ):
                    differ = int((got != want(ref)).sum())
                    self.assertEqual(differ, 0, f"type {qtype} {name} first={first}")
            print(f"type {qtype}: {blocks.shape[0]} blocks, every value equal")

    @torch.inference_mode()
    def test_the_int8_codebook_s_error_in_a_product(self):
        for qtype in tq.TQ_TYPE_IDS:
            gen = torch.Generator(device="cuda").manual_seed(qtype)
            w = kernel_rows(qtype, (512,), 4096, gen)
            exact = gguf_dequantize(w, qtype, torch.float32).double()
            weights = tq.gyro_int8_weights(w, qtype)
            x = torch.randn(256, 4096, generator=gen, device="cuda")
            ref = x.double() @ exact.T
            rms = lambda v: float(v.pow(2).mean().sqrt())
            table = rms(x.double() @ weights.T - ref) / rms(ref)
            self.assertLess(table, 0.010, qtype)
            for name, y in (
                ("tensor-core", gguf_mmq_matmul(x, w, qtype)),
                ("vector", gguf_vec_rows_matmul(x[:16], w, qtype)),
            ):
                # the table's error and the 8-bit activations' (about 1 %) are independent
                error = rms(y.double() - ref[: len(y)]) / rms(ref[: len(y)])
                self.assertLess(error, 0.018, f"type {qtype} {name}")


class TestMoeLayer(CustomTestCase):
    def _run(self, mode, batch, w13, w2, qtype, **switches):
        x, weights, ids = batch
        with ExitStack() as stack:
            stack.enter_context(envs.SGLANG_GGUF_MOE_KERNEL.override(mode))
            for name, value in switches.items():
                stack.enter_context(getattr(envs, name).override(value))
            return fused_moe_gguf(x, w13, w2, weights, ids, qtype, qtype, "silu")

    @torch.inference_mode()
    def test_every_kernel_of_the_layer(self):
        for qtype in tq.TQ_TYPE_IDS:
            gen = torch.Generator(device="cuda").manual_seed(700 + qtype)
            w13, w2 = _experts(qtype, gen)
            for tokens in (1, 3, 16, 65, 512):
                batch = _batch(tokens, gen)
                run = lambda mode, **kv: self._run(mode, batch, w13, w2, qtype, **kv)
                vec, mmq = run("vec"), run("mmq")
                msg = f"type {qtype} T={tokens}"
                self.assertGreater(float(vec.float().abs().max()), 0.0, msg)
                self.assertTrue(torch.equal(run("vecm"), vec), msg)
                self.assertTrue(torch.equal(run("wide"), mmq), msg)
                for block in (32, 64):
                    got = run("staged", SGLANG_GGUF_MOE_MMQ_STAGED=block)
                    self.assertTrue(torch.equal(got, mmq), f"{msg} staged {block}")
                near = (vec.float() - mmq.float()).abs().max()
                self.assertLess(float(near), 0.02 * float(mmq.float().abs().max()), msg)

    @torch.inference_mode()
    def test_graph_replay_on_new_inputs(self):
        for qtype in (162, 164, 167):
            gen = torch.Generator(device="cuda").manual_seed(800 + qtype)
            w13, w2 = _experts(qtype, gen)
            for tokens, modes in ((1, ("vec",)), (40, ("vec", "vecm", "staged"))):
                for mode in modes:
                    batch = _batch(tokens, gen)
                    call = lambda: self._run(mode, batch, w13, w2, qtype)
                    call()
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        out = call()
                    for inactive in (0.0, 0.5, 0.1):
                        for kept, new in zip(batch, _batch(tokens, gen, inactive)):
                            kept.copy_(new)
                        out.fill_(float("nan"))
                        graph.replay()
                        self.assertTrue(
                            torch.equal(out, call()), f"type {qtype} {mode} T={tokens}"
                        )


if __name__ == "__main__":
    unittest.main()
