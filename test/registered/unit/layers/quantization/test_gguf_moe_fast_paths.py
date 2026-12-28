"""An all-GGUF MoE layer's kernels by batch (SGLANG_GGUF_MOE_KERNEL): the choice, and the
bits of every fast kernel against the kernel whose arithmetic it keeps.

* ``select_moe_kernel``: the vector kernel below one route per expert and for a batch of
  one token, the multi-route vector kernel from there to the types' MMQ load, the staged
  MMQ kernel from that load on (the wide-block kernel, then the 16-route kernel, where the
  one before does not serve the layer), its run form from 64 routes per expert on; the
  earlier choice under "legacy"; an error for a
  kernel named by the switch that does not serve the layer; and ``moe_kernels_in_use``,
  which a layer builds at load.
* ``fused_moe_gguf`` on IQ4_KS, IQ3_K, IQ2_KT, IQ1_M_R4, Q4_K and IQ4_XS experts, top-6 and
  top-8, 1 to 512 tokens, routes with inactive entries: the multi-route vector kernel
  against the vector kernel, the wide-block and the staged kernel (32 and 64 routes per
  CTA; 2, 3 and 4 blocks of 64 per CTA) against the 16-route kernel, ``torch.equal``.
* The one-launch route weights and sum: the earlier launches ("legacy": the vector kernel
  up to 64 tokens, the 16-route kernel above, weights and sum in two launches) against
  the same kernel with the one launch.
* "auto" gives the bits of the kernel ``select_moe_kernel`` names.
* One CUDA-graph capture per path, replayed on new routes and activations.
* A layer builds at load every module its forwards call, the activation and the route
  alignment among them: no module load in service; a layer without ``top_k`` says that
  it does not.
"""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.jit.utils import cache_once
from sglang.kernels.ops.activation import activation
from sglang.kernels.ops.moe import (
    gguf_moe_cold_sum,
    gguf_moe_mmq,
    gguf_moe_mmq_staged,
    gguf_moe_mmq_wide,
    gguf_moe_vec,
    gguf_moe_vec_multi,
    moe_align,
)
from sglang.srt.environ import envs
from sglang.srt.layers.quantization import gguf as layer
from sglang.srt.layers.quantization.gguf import GGUFConfig, fused_moe_gguf
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.gguf_kernel_rows import kernel_rows
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=300, stage="nightly", runner_config="1-gpu-large")

HIDDEN, INTER, EXPERTS = 1024, 512, 32
IQ4_KS, IQ3_K, IQ2_KT, IQ1_M_R4, Q4_K, IQ4_XS, Q8_0 = 144, 138, 153, 229, 12, 23, 8
IQ2_XS, IQ2_S, IQ4_KT = 17, 22, 155
TYPES = (IQ4_KS, IQ3_K, IQ2_KT, IQ1_M_R4, Q4_K, IQ4_XS)
TOKENS = (1, 3, 16, 64, 65, 512)
BATCHED = ("mmq", "wide", "staged", "run")
# the module cache of every op a layer's forward calls
MODULE_CACHES = (
    (activation, "activation_module"),
    (gguf_moe_cold_sum, "_jit_gguf_moe_cold_sum_module"),
    (gguf_moe_mmq, "_jit_gguf_moe_mmq_module"),
    (gguf_moe_mmq_staged, "_load_gguf_moe_mmq_staged_module"),
    (gguf_moe_mmq_staged, "_load_gguf_moe_mmq_staged_run_module"),
    (gguf_moe_mmq_wide, "_jit_gguf_moe_mmq_wide_module"),
    (gguf_moe_vec, "_jit_gguf_moe_vec_module"),
    (gguf_moe_vec_multi, "_load_gguf_moe_vec_multi_module"),
    (moe_align, "_jit_moe_align_module"),
)


def _experts(qtype, gen):
    w13 = kernel_rows(qtype, (EXPERTS, 2 * INTER), HIDDEN, gen)
    w2 = kernel_rows(qtype, (EXPERTS, HIDDEN), INTER, gen)
    return w13, w2


def _batch(tokens, top_k, gen, inactive=0.1):
    x = (torch.randn(tokens, HIDDEN, generator=gen, device="cuda") * 0.05).bfloat16()
    ids = (
        torch.rand(tokens, EXPERTS, generator=gen, device="cuda")
        .argsort(1)[:, :top_k]
        .int()
    )
    if tokens > 1:
        ids[torch.rand(tokens, top_k, generator=gen, device="cuda") < inactive] = -1
    weights = torch.rand(tokens, top_k, generator=gen, device="cuda") + 0.05
    return x, weights, ids.contiguous()


def _run(mode, x, w13, w2, weights, ids, qtype, **switches):
    """fused_moe_gguf with the kernel switch at ``mode`` (and other switches as given)."""
    with ExitStack() as stack:
        stack.enter_context(envs.SGLANG_GGUF_MOE_KERNEL.override(mode))
        for name, value in switches.items():
            stack.enter_context(getattr(envs, name).override(value))
        return fused_moe_gguf(x, w13, w2, weights, ids, qtype, qtype, "silu")


def _choice(tokens, top_k, w13, w2, qtype, mode="auto"):
    served = layer.moe_native_kernels(w13, w2, qtype, qtype, tokens * top_k)
    return layer.select_moe_kernel(
        mode,
        tokens,
        top_k,
        EXPERTS,
        qtype,
        qtype,
        *served,
        *layer.moe_fast_kernels(w13, w2, qtype, qtype, *served),
    )


def _moe_layer(w13, w2, qtype, **attrs):
    return SimpleNamespace(
        w13_qweight=w13,
        w13_qweight_type=SimpleNamespace(weight_type=qtype),
        w2_qweight=w2,
        w2_qweight_type=SimpleNamespace(weight_type=qtype),
        materialize_gguf_weights=lambda: None,
        **attrs,
    )


class _ModuleLoads:
    """The names of the JIT modules loaded inside the block, in ``names``. The ops start
    with empty module caches there, whatever ran before in the process."""

    def __enter__(self):
        self.names = []
        self._stack = ExitStack()
        for op, cache in MODULE_CACHES:

            def counting(*args, _real=op.load_jit, **kwargs):
                self.names.append(args[0])
                return _real(*args, **kwargs)

            self._stack.enter_context(patch.object(op, "load_jit", counting))
            fresh = cache_once(getattr(op, cache).__wrapped__)
            self._stack.enter_context(patch.object(op, cache, fresh))
            if hasattr(layer, cache):
                self._stack.enter_context(patch.object(layer, cache, fresh))
        return self

    def __exit__(self, *exc):
        return self._stack.__exit__(*exc)


class TestSelectMoeKernel(CustomTestCase):
    def _select(self, tokens, top_k=8, experts=256, types=(IQ3_K, IQ3_K), **kw):
        kw = {"vec": True, "mmq": True, "vecm": 4, "wide": 64, "staged": 64, **kw}
        mode = kw.pop("mode", "auto")
        return layer.select_moe_kernel(mode, tokens, top_k, experts, *types, **kw)

    def test_auto_follows_the_load(self):
        # 256 experts, top-8: 16 tokens are half a route per expert, 64 are two
        self.assertEqual(self._select(1), ("vec", 0))
        self.assertEqual(self._select(15), ("vec", 0))
        self.assertEqual(self._select(16), ("vecm", 4))
        self.assertEqual(self._select(63), ("vecm", 4))
        self.assertEqual(self._select(64), ("staged", 64))
        self.assertEqual(self._select(8192), ("staged", 64))
        # the same loads at half the experts: half the token counts
        self.assertEqual(self._select(8, experts=128), ("vecm", 4))
        self.assertEqual(self._select(32, experts=128), ("staged", 64))
        # a type that crosses earlier (IQ4_XS: 1 route per expert), one that crosses
        # later (IQ4_KS: 4), and the larger value of a layer of two types
        self.assertEqual(self._select(32, types=(IQ4_XS, IQ4_XS)), ("staged", 64))
        self.assertEqual(self._select(32, types=(IQ4_XS, IQ3_K)), ("vecm", 4))
        self.assertEqual(self._select(64, types=(IQ4_KS, IQ4_KS)), ("vecm", 4))
        self.assertEqual(self._select(128, types=(IQ4_KS, IQ4_KS)), ("staged", 64))
        # IQ4_KT: 2.4
        self.assertEqual(self._select(76, types=(IQ4_KT, IQ4_KT)), ("vecm", 4))
        self.assertEqual(self._select(77, types=(IQ4_KT, IQ4_KT)), ("staged", 64))
        self.assertEqual(self._select(16, types=(IQ2_XS, IQ2_XS)), ("staged", 64))
        self.assertEqual(self._select(15, types=(IQ2_XS, IQ2_XS)), ("vec", 0))
        self.assertEqual(layer.moe_mmq_min_load(IQ4_XS, IQ3_K), 2.0)
        self.assertEqual(layer.moe_mmq_min_load(Q8_0, IQ4_XS), 4.0)
        # one token: its routes go to different experts, whatever the load
        self.assertEqual(self._select(1, top_k=8, experts=8), ("vec", 0))
        self.assertEqual(self._select(2, top_k=8, experts=8), ("staged", 64))

    def test_auto_takes_the_run_form_from_64_routes_per_expert(self):
        # 256 experts, top-8: 2048 tokens are 64 routes per expert
        self.assertEqual(self._select(2047, run=3), ("staged", 64))
        self.assertEqual(self._select(2048, run=3), ("run", 64))
        self.assertEqual(self._select(8192, run=4), ("run", 64))
        self.assertEqual(self._select(1024, experts=128, run=3), ("run", 64))
        self.assertEqual(self._select(1023, experts=128, run=3), ("staged", 64))
        # IQ2_S keeps its own staged kernel up to 128 routes per expert, and a layer
        # of two types takes the larger value
        iq2_s = {"types": (IQ2_S, IQ2_S), "run": 3}
        self.assertEqual(self._select(4095, **iq2_s), ("staged", 64))
        self.assertEqual(self._select(4096, **iq2_s), ("run", 64))
        self.assertEqual(
            self._select(2048, types=(IQ2_S, IQ3_K), run=3), ("staged", 64)
        )
        self.assertEqual(layer.moe_run_min_load(IQ3_K, IQ3_K), 64.0)
        self.assertEqual(layer.moe_run_min_load(IQ3_K, IQ2_S), 128.0)
        # off by the switch, or no staged kernel for the layer: as before
        self.assertEqual(self._select(8192, run=0), ("staged", 64))
        self.assertEqual(self._select(8192, staged=0, run=0), ("wide", 64))

    def test_auto_falls_back_kernel_by_kernel(self):
        self.assertEqual(self._select(64, staged=0), ("wide", 64))
        self.assertEqual(self._select(64, staged=0, wide=0), ("mmq", 16))
        self.assertEqual(self._select(64, staged=32), ("staged", 32))
        # no batched kernel for the types: the vector kernels at every size
        no_mmq = {"mmq": False, "wide": 0, "staged": 0}
        self.assertEqual(self._select(8192, **no_mmq), ("vecm", 4))
        self.assertEqual(self._select(8192, vecm=0, **no_mmq), ("vec", 0))
        self.assertEqual(self._select(32, vecm=0), ("vec", 0))
        # nothing serves the types: the caller's per-expert loop
        nothing = {"vec": False, "vecm": 0, **no_mmq}
        self.assertEqual(self._select(8, **nothing), ("", 0))

    def test_legacy_is_the_earlier_choice(self):
        for tokens, want in ((1, "vec"), (64, "vec"), (65, "mmq"), (8192, "mmq")):
            kernel, block = self._select(tokens, mode="legacy")
            self.assertEqual((kernel, block), (want, 16 if want == "mmq" else 0))
        self.assertEqual(self._select(65, mode="legacy", mmq=False), ("vec", 0))
        self.assertEqual(self._select(65, mode="legacy", vec=False, mmq=False), ("", 0))

    def test_a_named_kernel_serves_every_size_or_raises(self):
        for mode, want in (
            ("vec", ("vec", 0)),
            ("vecm", ("vecm", 4)),
            ("mmq", ("mmq", 16)),
            ("wide", ("wide", 64)),
            ("staged", ("staged", 64)),
            ("run", ("run", 64)),
        ):
            for tokens in (1, 64, 8192):
                self.assertEqual(self._select(tokens, mode=mode, run=3), want)
        for mode, missing in (
            ("vec", {"vec": False}),
            ("vecm", {"vecm": 0}),
            ("mmq", {"mmq": False}),
            ("wide", {"wide": 0}),
            ("staged", {"staged": 0}),
            ("run", {"run": 0}),
        ):
            with self.assertRaises(RuntimeError, msg=mode):
                self._select(64, mode=mode, **{"run": 3, **missing})
        with envs.SGLANG_GGUF_MOE_KERNEL.override("fastest"):
            with self.assertRaises(ValueError):
                layer.moe_kernel_mode()

    def test_kernels_in_use_are_the_answers_of_every_size(self):
        def in_use(mode="auto", top_k=8, experts=256, types=(IQ3_K, IQ3_K), **kw):
            kw = {"vec": True, "mmq": True, "vecm": 4, "wide": 64, "staged": 64, **kw}
            return layer.moe_kernels_in_use(mode, top_k, experts, *types, **kw)

        want = {("vec", 0), ("vecm", 4), ("staged", 64)}
        self.assertEqual(in_use(), want)
        self.assertEqual(in_use(experts=384, top_k=6), want)
        # IQ2_XS crosses at half a route per expert: no batch for the multi-route kernel
        self.assertEqual(in_use(types=(IQ2_XS, IQ2_XS)), {("vec", 0), ("staged", 64)})
        self.assertEqual(in_use(staged=0), {("vec", 0), ("vecm", 4), ("wide", 64)})
        self.assertEqual(in_use("legacy"), {("vec", 0), ("mmq", 16)})
        self.assertEqual(in_use("staged"), {("staged", 64)})
        # what a brute-force walk over the batch sizes finds
        for qtype in (IQ3_K, Q8_0, IQ1_M_R4, IQ4_KT):
            types = (qtype, qtype)
            for experts, top_k in ((256, 8), (128, 8), (384, 6), (60, 4), (8, 2)):
                walk = {
                    self._select(t, top_k=top_k, experts=experts, types=types)
                    for t in range(1, 4 * experts)
                }
                self.assertEqual(
                    in_use(top_k=top_k, experts=experts, types=types), walk
                )
                # with the run form: up to 64 routes per expert and past them
                walk = {
                    self._select(t, top_k=top_k, experts=experts, types=types, run=3)
                    for t in range(1, 33 * experts)
                }
                self.assertIn(("run", 64), walk)
                self.assertEqual(
                    in_use(top_k=top_k, experts=experts, types=types, run=3), walk
                )
        self.assertEqual(in_use("run", run=3), {("run", 64)})


class TestGgufMoeFastPaths(CustomTestCase):
    @torch.inference_mode()
    def test_every_kernel_keeps_its_reference_bits(self):
        for qtype in TYPES:
            gen = torch.Generator(device="cuda").manual_seed(7100 + qtype)
            w13, w2 = _experts(qtype, gen)
            compared = 0
            for top_k in (6, 8):
                for tokens in TOKENS:
                    x, weights, ids = _batch(tokens, top_k, gen)
                    msg = f"type {qtype} top-{top_k} T={tokens}"
                    run = lambda mode, **kv: _run(
                        mode, x, w13, w2, weights, ids, qtype, **kv
                    )
                    vec, mmq = run("vec"), run("mmq")
                    self.assertTrue(bool(vec.isfinite().all()), msg)
                    self.assertGreater(float(vec.float().abs().max()), 0.0, msg)
                    self.assertTrue(torch.equal(run("vecm"), vec), f"{msg} vecm")
                    for routes in (2, 8):
                        got = run("vecm", SGLANG_GGUF_MOE_VECM_ROUTES=routes)
                        self.assertTrue(torch.equal(got, vec), f"{msg} vecm {routes}")
                    self.assertTrue(torch.equal(run("wide"), mmq), f"{msg} wide")
                    for block in (32, 64):
                        got = run("staged", SGLANG_GGUF_MOE_MMQ_STAGED=block)
                        self.assertTrue(torch.equal(got, mmq), f"{msg} staged {block}")
                    for blocks in (2, 3, 4):
                        got = run("run", SGLANG_GGUF_MOE_MMQ_STAGED_RUN=blocks)
                        self.assertTrue(torch.equal(got, mmq), f"{msg} run {blocks}")
                    # the earlier launches: the same kernel, weights and sum in two
                    legacy = run("legacy")
                    same = vec if tokens <= layer.MOE_MMQ_MIN_TOKENS else mmq
                    self.assertTrue(torch.equal(legacy, same), f"{msg} one-launch sum")
                    kernel, _ = _choice(tokens, top_k, w13, w2, qtype)
                    self.assertIn(kernel, ("vec", "vecm", *BATCHED), msg)
                    want = mmq if kernel in BATCHED else vec
                    self.assertTrue(torch.equal(run("auto"), want), f"{msg} auto")
                    compared += 1
            print(f"layer type {qtype}: {compared} batches equal", flush=True)

    @torch.inference_mode()
    def test_graph_replay_on_new_routes(self):
        qtype, top_k = IQ3_K, 8
        gen = torch.Generator(device="cuda").manual_seed(7200)
        w13, w2 = _experts(qtype, gen)
        # (300 tokens on 32 experts: 75 routes per expert, two blocks of the run form)
        for mode, reference, tokens in (
            ("vecm", "vec", 64),
            ("staged", "mmq", 64),
            ("auto", "mmq", 64),
            ("run", "mmq", 300),
            ("auto", "mmq", 300),
        ):
            x, weights, ids = _batch(tokens, top_k, gen)
            call = lambda m: _run(m, x, w13, w2, weights, ids, qtype)
            call(mode)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = call(mode)
            for inactive in (0.0, 0.5, 1.0, 0.1):
                new_x, new_weights, new_ids = _batch(tokens, top_k, gen, inactive)
                x.copy_(new_x)
                weights.copy_(new_weights)
                ids.copy_(new_ids)
                graph.replay()
                self.assertTrue(
                    torch.equal(out, call(reference)), f"{mode} inactive={inactive}"
                )

    @torch.inference_mode()
    def test_the_layer_builds_its_modules_at_load(self):
        top_k = 8
        method = layer.GGUFMoEMethod(GGUFConfig())
        for qtype in (IQ3_K, Q4_K):
            gen = torch.Generator(device="cuda").manual_seed(7300 + qtype)
            w13, w2 = _experts(qtype, gen)
            with _ModuleLoads() as loads:
                method.process_weights_after_loading(
                    _moe_layer(w13, w2, qtype, top_k=top_k)
                )
                at_load = len(loads.names)
                kernels = set()
                # 32 experts, top-8: one token, one and two routes per expert, a prefill
                # of 2400 routes (more than the one-CTA alignment takes)
                for tokens in (1, 4, 8, 300):
                    x, weights, ids = _batch(tokens, top_k, gen)
                    kernels.add(_choice(tokens, top_k, w13, w2, qtype)[0])
                    fused_moe_gguf(x, w13, w2, weights, ids, qtype, qtype, "silu")
            self.assertEqual(kernels, {"vec", "vecm", "staged", "run"}, qtype)
            self.assertGreater(at_load, 0)
            self.assertEqual(
                loads.names[at_load:], [], f"type {qtype}: modules loaded in service"
            )
            del w13, w2

    @torch.inference_mode()
    def test_the_modules_of_a_batch_past_the_mmq_bound_are_built_at_load(self):
        """IQ2_XS takes the MMQ kernel from the load the multi-route kernel starts at: only
        a batch of more routes than the MMQ launcher holds runs the multi-route kernel."""
        qtype, top_k, tokens = IQ2_XS, 8, 40
        gen = torch.Generator(device="cuda").manual_seed(7500)
        w13, w2 = _experts(qtype, gen)
        x, weights, ids = _batch(tokens, top_k, gen)
        method = layer.GGUFMoEMethod(GGUFConfig())
        run = lambda: fused_moe_gguf(x, w13, w2, weights, ids, qtype, qtype, "silu")
        with _ModuleLoads() as loads:
            method.process_weights_after_loading(
                _moe_layer(w13, w2, qtype, top_k=top_k)
            )
            at_load = len(loads.names)
            self.assertEqual(_choice(tokens, top_k, w13, w2, qtype)[0], "staged")
            run()
            # the same batch where the bound is below its routes
            bound = tokens * top_k * w13.shape[1] - 1
            with patch.object(layer, "_CLASSIC_MMQ_MAX_INDEX", bound):
                self.assertEqual(_choice(tokens, top_k, w13, w2, qtype)[0], "vecm")
                got = run()
        self.assertEqual(loads.names[at_load:], [], "modules loaded in service")
        want = _run("vec", x, w13, w2, weights, ids, qtype)
        self.assertTrue(torch.equal(got, want))

    def test_a_layer_without_top_k_says_what_it_does_not_build(self):
        gen = torch.Generator(device="cuda").manual_seed(7400)
        w13, w2 = _experts(IQ3_K, gen)
        method = layer.GGUFMoEMethod(GGUFConfig())
        moe = _moe_layer(w13, w2, IQ3_K)
        with self.assertLogs(layer.logger, "WARNING") as logs:
            method.process_weights_after_loading(moe)
        self.assertIn("no top_k", logs.output[0])
        # nothing is left out for the earlier launches: no warning
        with envs.SGLANG_GGUF_MOE_KERNEL.override("legacy"):
            with self.assertNoLogs(layer.logger, "WARNING"):
                method.process_weights_after_loading(moe)


if __name__ == "__main__":
    unittest.main()
