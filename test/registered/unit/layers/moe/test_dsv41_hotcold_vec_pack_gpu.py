"""A one-type layer's cold call on the vector kernel's own path, in the decode pack's shape, on the GPU.

Below the multi-route kernel's first batch size (one and two tokens for a type that
kernel serves) and at every decode batch of a type it does not serve, ``cold_moe``
runs the vector kernel. ``select_decode_vec_pack`` gives that call the shape the
multi-route path has: neither projection's output is zero-filled first, the SwiGLU's
launch also writes the Q8_1 rows of the cold routes, and the down projection reads
them instead of quantising its input. At DeepSeek-V4.1-Flash's widths (hidden 5120,
moe_intermediate 2304), top-k 6, for IQ2_S (the vector kernel of ggml's own types)
and IQ4_KS (the one of the ik types, which takes every decode batch):

* the output, plain and folded into a hot output, and every element of the down
  projection's rows are those of the launches before
  (SGLANG_HOTCOLD_DECODE_VEC_PACK=0), bit for bit, also with no cold route and with
  every route cold;
* with every buffer of the call filled with NaN before it runs, the same bits: the
  call reads nothing it did not write;
* the calls it makes: one SwiGLU with the Q8_1 rows and a down projection on them,
  where the switch at 0 keeps the earlier ones and a batch on the multi-route kernel
  is not concerned;
* one CUDA graph a decode batch size a server captures (1, 2, 4, 8, 9), replayed on
  new routes, gives the eager output and the one of the launches before.
"""

import contextlib
import math
import unittest
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe import hotcold as moe_hc
from sglang.srt.layers.quantization import hotcold as hc
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="nightly", runner_config="1-gpu-large")

HIDDEN, INTER, TOP_K = 5120, 2304, 6
LIMIT = 10.0
NUM_COLD = 20
IQ2_S, IQ4_KS = 22, 144
# ggml type -> (row header bytes, bytes a block of 256 values, offsets of a block's half scales)
LAYOUT = {IQ2_S: (0, 82, (0,)), IQ4_KS: (4, 136, ())}
# the token counts at which a one-type layer of the type runs the vector kernel
VEC_TOKENS = {IQ2_S: (1, 2), IQ4_KS: (1, 2, 6, 54)}
# 0xFF bytes: NaN in every float type, -1 in every integer type
POISON = 0xFF
SEAMS = (
    "_vec_project",
    "_vec_project_q8",
    "_vecm_project",
    "_vecm_project_q8",
    "_swiglu_q8",
    "_clamped_swiglu",
    "_dense_sum_fold",
)


def packed_rows(qtype, shape, k, gen):
    """Random valid rows, every expert its own bytes: random bytes with a finite scale
    in each scale field (the row's float header, or each block's half)."""
    meta, block, halves = LAYOUT[qtype]
    blocks = k // 256
    rb = meta + blocks * block
    packed = torch.randint(
        0, 256, (*shape, rb), dtype=torch.uint8, device="cuda", generator=gen
    )
    flat = packed.view(-1, rb)
    n = flat.shape[0]

    def scales(count, lo, hi):
        u = torch.rand(count, generator=gen, device="cuda")
        return torch.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))

    if meta == 4:
        flat[:, 0:4] = scales(n, 1e-5, 1e-4).float().view(torch.uint8).view(n, 4)
    body = flat[:, meta:].view(n, blocks, block)
    for at in halves:
        half = scales(n * blocks, 1e-4, 1e-3).half().view(torch.uint8)
        body[..., at : at + 2] = half.view(n, blocks, 2)
    return packed


@contextlib.contextmanager
def poisoned_buffers():
    """Every GPU buffer torch.empty or Tensor.new_empty makes while the context is open
    comes filled with POISON: a result that read memory its call did not write changes."""
    real_empty, real_new_empty = torch.empty, torch.Tensor.new_empty

    def fill(t):
        if t.is_cuda and t.numel() > 0 and t.is_contiguous():
            t.view(-1).view(torch.uint8).fill_(POISON)
        return t

    def empty(*args, **kwargs):
        return fill(real_empty(*args, **kwargs))

    def new_empty(self, *args, **kwargs):
        return fill(real_new_empty(self, *args, **kwargs))

    with (
        patch.object(torch, "empty", empty),
        patch.object(torch.Tensor, "new_empty", new_empty),
    ):
        yield


@contextlib.contextmanager
def recorded_calls(store):
    """The cold call's projections, activations and folded sum, as (seam, whether the
    caller handed its own output buffer)."""
    with contextlib.ExitStack() as stack:
        for name in SEAMS:

            def wrap(*args, _name=name, _real=getattr(hc, name), **kwargs):
                store.append((_name, "out" in kwargs))
                return _real(*args, **kwargs)

            stack.enter_context(patch.object(hc, name, wrap))
        yield


class TestVecPackGPU(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.gen = torch.Generator(device="cuda").manual_seed(1222)
        cls.layers = {}

    def _layer(self, qtype):
        if qtype not in self.layers:
            layer = hc.ColdGGUFExperts(
                num_cold=NUM_COLD,
                hidden_size=HIDDEN,
                intermediate_size=INTER,
                w13_type=qtype,
                w2_type=qtype,
                swiglu_limit=LIMIT,
                layer_id=0,
            ).cuda()
            layer.w13_qweight.data.copy_(
                packed_rows(qtype, (NUM_COLD, 2 * INTER), HIDDEN, self.gen)
            )
            layer.w2_qweight.data.copy_(
                packed_rows(qtype, (NUM_COLD, HIDDEN), INTER, self.gen)
            )
            layer.check_kernels()
            self.layers[qtype] = layer
        return self.layers[qtype]

    def _inputs(self, tokens, cold="some"):
        """Routes over 3 x NUM_COLD logical experts, the first NUM_COLD cold (slot =
        expert); ``cold``: "some" of the routes, "none" or "all"."""
        x = (
            torch.randn(tokens, HIDDEN, generator=self.gen, device="cuda") * 0.5
        ).bfloat16()
        logits = torch.randn(tokens, 3 * NUM_COLD, generator=self.gen, device="cuda")
        if cold == "none":
            logits[:, :NUM_COLD] = -1e9
        elif cold == "all":
            logits[:, NUM_COLD:] = -1e9
        topk = logits.topk(TOP_K, dim=1).indices.to(torch.int32).contiguous()
        w = (
            torch.rand(tokens, TOP_K, generator=self.gen, device="cuda") + 0.05
        ).bfloat16()
        base = (
            torch.randn(tokens, HIDDEN, generator=self.gen, device="cuda") * 0.1
        ).bfloat16()
        e = torch.arange(3 * NUM_COLD, device="cuda", dtype=torch.int32)
        neg = torch.tensor([-1], device="cuda", dtype=torch.int32)
        remap_cold = torch.cat([neg, torch.where(e < NUM_COLD, e, -1)])
        remap_hot = torch.cat([neg, torch.where(e >= NUM_COLD, e - NUM_COLD, -1)])
        return x, topk, w, base, (remap_hot.contiguous(), remap_cold.contiguous())

    def _cold(self, layer, x, topk, w, remaps, fold_into):
        """HotColdFusedMoE.forward's cold half: the split kernel, with its decode
        grouping when the layer asks for it."""
        remap_hot, remap_cold = remaps
        block = layer.decode_align_block(x.shape[0])
        if block:
            _, ids, s, e, p = moe_hc._split_align_kernel(
                topk, remap_hot, remap_cold, layer.num_cold, block
            )
            return layer(x, w, ids, fold_into=fold_into, aligned=(block, s, e, p))
        _, ids = moe_hc._split_kernel(topk, remap_hot, remap_cold)
        return layer(x, w, ids, fold_into=fold_into)

    def _rows(self, layer, x, ids, w):
        """Every route's row of the down projection, before the route weights."""
        return hc.cold_moe(
            x,
            layer.w13_qweight,
            layer.w2_qweight,
            w,
            ids,
            layer.w13_type,
            layer.w2_type,
            LIMIT,
            rows_only=True,
        )

    @torch.inference_mode()
    def test_bits_of_the_launches_before(self):
        for qtype, tokens_list in VEC_TOKENS.items():
            layer = self._layer(qtype)
            for tokens in tokens_list:
                self.assertEqual(hc.select_cold_kernel(tokens, qtype, qtype), "vec")
                self.assertTrue(hc.select_decode_vec_pack(tokens, TOP_K))
                for cold in ("some", "none", "all"):
                    x, topk, w, base, remaps = self._inputs(tokens, cold)
                    _, ids = moe_hc._split_kernel(topk, *remaps)
                    label = f"type {qtype} T={tokens} cold routes: {cold}"
                    with envs.SGLANG_HOTCOLD_DECODE_VEC_PACK.override(False):
                        want = self._cold(layer, x, topk, w, remaps, None)
                        want_fold = self._cold(layer, x, topk, w, remaps, base.clone())
                        want_rows = self._rows(layer, x, ids, w)
                    self.assertTrue(
                        torch.equal(want_fold, base.clone().add_(want)), label
                    )
                    got = self._cold(layer, x, topk, w, remaps, None)
                    self.assertTrue(torch.equal(got, want), f"{label}: output")
                    folded = self._cold(layer, x, topk, w, remaps, base.clone())
                    self.assertTrue(torch.equal(folded, want_fold), f"{label}: fold")
                    # the kernel writes every element: zero for a route that is not cold
                    rows = self._rows(layer, x, ids, w)
                    self.assertTrue(torch.equal(rows, want_rows), f"{label}: rows")
                    self.assertTrue(bool((rows[ids.view(-1) < 0] == 0).all()), label)
                    # the same call on buffers that come filled with NaN
                    with poisoned_buffers():
                        dirty = self._cold(layer, x, topk, w, remaps, base.clone())
                        dirty_rows = self._rows(layer, x, ids, w)
                    self.assertTrue(torch.equal(dirty, want_fold), f"{label}: poison")
                    self.assertTrue(
                        torch.equal(dirty_rows, want_rows), f"{label}: poisoned rows"
                    )
                    if cold == "none":
                        self.assertTrue(torch.equal(folded, base), label)
                    else:
                        self.assertGreater(int((ids >= 0).sum()), 0, label)
                print(f"vec pack type {qtype} T={tokens}: equal")

    @torch.inference_mode()
    def test_the_calls_it_makes(self):
        packed = [
            ("_vec_project", True),
            ("_swiglu_q8", False),
            ("_vec_project_q8", False),
            ("_dense_sum_fold", False),
        ]
        before = [
            ("_vec_project", False),
            ("_clamped_swiglu", False),
            ("_vec_project", False),
            ("_dense_sum_fold", False),
        ]

        def run(layer, tokens, **switches):
            x, topk, w, base, remaps = self._inputs(tokens)
            calls = []
            with contextlib.ExitStack() as stack:
                for name, value in switches.items():
                    stack.enter_context(getattr(envs, name).override(value))
                stack.enter_context(recorded_calls(calls))
                self._cold(layer, x, topk, w, remaps, base.clone())
            return calls

        for qtype, tokens_list in VEC_TOKENS.items():
            layer = self._layer(qtype)
            for tokens in tokens_list:
                self.assertEqual(run(layer, tokens), packed, f"{qtype} T={tokens}")
                self.assertEqual(
                    run(layer, tokens, SGLANG_HOTCOLD_DECODE_VEC_PACK=False),
                    before,
                    f"{qtype} T={tokens}",
                )
        # the SwiGLU's own switch at 0: its two launches, the buffers still unfilled
        self.assertEqual(
            run(self._layer(IQ2_S), 1, SGLANG_HOTCOLD_DECODE_SWIGLU_Q8=False),
            [
                ("_vec_project", True),
                ("_clamped_swiglu", False),
                ("_vec_project", True),
                ("_dense_sum_fold", False),
            ],
        )
        # a batch on the multi-route kernel: the same calls whatever the switch says
        multi = run(self._layer(IQ2_S), 3)
        self.assertEqual(
            [name for name, _ in multi],
            ["_vecm_project", "_swiglu_q8", "_vecm_project_q8", "_dense_sum_fold"],
        )
        self.assertEqual(
            run(self._layer(IQ2_S), 3, SGLANG_HOTCOLD_DECODE_VEC_PACK=False), multi
        )

    @torch.inference_mode()
    def test_graph_replay_at_the_decode_buckets(self):
        """Graph capture and replay at the decode batch sizes a server captures, folded
        into the hot output: the vector kernel's packed call at 1 and 2 tokens (IQ2_S)
        and at every size (IQ4_KS), the multi-route kernel from 3 (IQ2_S)."""
        for qtype in (IQ2_S, IQ4_KS):
            layer = self._layer(qtype)
            for tokens in (1, 2, 4, 8, 9):
                x, topk, w, base, remaps = self._inputs(tokens)
                out_buf = base.clone()
                self._cold(layer, x, topk, w, remaps, out_buf.clone())
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = self._cold(layer, x, topk, w, remaps, out_buf)
                for cold in ("some", "none", "all"):
                    x2, topk2, w2, base2, _ = self._inputs(tokens, cold)
                    x.copy_(x2)
                    topk.copy_(topk2)
                    w.copy_(w2)
                    out_buf.copy_(base2)
                    graph.replay()
                    label = f"type {qtype} T={tokens} cold routes: {cold}"
                    eager = self._cold(layer, x, topk, w, remaps, base2.clone())
                    self.assertTrue(torch.equal(out, eager), f"{label}: replay")
                    with envs.SGLANG_HOTCOLD_DECODE_VEC_PACK.override(False):
                        want = self._cold(layer, x, topk, w, remaps, base2.clone())
                    self.assertTrue(torch.equal(out, want), f"{label}: before")
                del graph

    def test_the_module_is_built_at_load_for_a_type_without_the_multi_route_kernel(
        self,
    ):
        """check_kernels builds the SwiGLU with Q8_1 for a type the multi-route kernel
        does not serve: its first packed call compiles nothing."""
        from sglang.kernels.ops.moe import gguf_moe_cold_swiglu as swiglu_op

        self.assertFalse(hc.cold_path_serves("vecm", IQ4_KS, IQ4_KS))
        built = []
        real = swiglu_op._jit_gguf_moe_cold_swiglu_q8_module

        def record(dtype):
            built.append(dtype)
            return real(dtype)

        layer = self._layer(IQ4_KS)
        with patch.object(swiglu_op, "_jit_gguf_moe_cold_swiglu_q8_module", record):
            layer.check_kernels()
            self.assertEqual(built, [torch.bfloat16])
            built.clear()
            with envs.SGLANG_HOTCOLD_DECODE_VEC_PACK.override(False):
                layer.check_kernels()
            self.assertEqual(built, [])


if __name__ == "__main__":
    unittest.main()
