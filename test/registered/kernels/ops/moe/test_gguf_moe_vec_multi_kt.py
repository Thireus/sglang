"""The multi-route GGUF MoE vector kernel of the trellis types (IQ2_KT, IQ1_KT, IQ3_KT,
IQ4_KT), against the single-route vector kernel and the kernel template, bit for bit.

The trellis types have a multi-route kernel of their own (``moe_vec_multi_kt.cuh``): a
thread makes the 32 values of its weight sub-block once and multiplies them with the
activations of every route of the block. A route's row must be the row
``gguf_moe_a8_vec`` writes for it, which is also the row of the kernel template
(``generic=True``). On random valid rows, at shapes of a few blocks a row (a thread
then walks several blocks, and the last CTA of a launch has rows past the matrix):

* the four types on both projections (gate/up reads a token row per route, down a row
  per route): routes with repeats, negative ids, none or all active, one expert on
  every route, blocks with a hole, several lane counts;
* every route count of a block, 1 to 8, one count a call;
* the four types at the DeepSeek-V4.1 expert shapes (20 and 9 blocks a row);
* blocks of 2, 4 and 8 routes, with and without the code built per route count, and
  fp16 and fp32 inputs, on one type (the body is the same for the four), against the
  vector kernel;
* the experts in two weight tensors (``expert_range``), the second call writing into
  the first one's output; the down projection fed with the Q8_1 blocks of
  ``gguf_moe_cold_swiglu_q8``; one CUDA-graph capture replayed on new routes;
* one launch for three weight tensors (IQ3_KS, IQ2_KT, IQ1_KT) against the
  single-route kernel on each tensor.
"""

import unittest

import numpy as np
import torch

from sglang.kernels.ops.moe.gguf_moe_cold_swiglu import gguf_moe_cold_swiglu_q8
from sglang.kernels.ops.moe.gguf_moe_vec import gguf_moe_a8_vec
from sglang.kernels.ops.moe.gguf_moe_vec_fused import gguf_moe_vec_multi_fused
from sglang.kernels.ops.moe.gguf_moe_vec_multi import (
    GGUF_MOE_VEC_MULTI_KT_MAX_ROUTES,
    GGUF_MOE_VEC_MULTI_OWN_TYPES,
    GGUF_MOE_VEC_MULTI_ROUTES,
    gguf_moe_vec_multi,
)
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.ggml_quant_reference import TYPES, random_rows
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=240, stage="nightly", runner_config="1-gpu-large")

TOP_K, EXPERTS = 6, 12
IQ2_KT, IQ3_KT, IQ4_KT, IQ3_KS, IQ1_KT = 153, 154, 155, 156, 158
KT_TYPES = (IQ2_KT, IQ1_KT, IQ3_KT, IQ4_KT)
# the type that runs every build of the kernel (routes, per-count code, dtype)
MATRIX_TYPE = IQ1_KT
SWIGLU_LIMIT = 10.0
# (name, K, N, top_k of the op): 5 and 9 blocks a row; 44 rows end inside a CTA of 8
PROJECTIONS = (("w13", 1280, 88, TOP_K), ("w2", 2304, 44, 1))


def _weights(qtype, rows, k, rng, experts=EXPERTS):
    """Valid packed experts uint8 [experts, rows, row_bytes] on the GPU."""
    packed = random_rows(qtype, experts * rows, k, rng)
    return torch.from_numpy(packed).view(experts, rows, -1).cuda()


def _route_cases(tokens, gen, experts=EXPERTS):
    """name -> int32 [tokens, TOP_K]; -1 = not a route of this tier."""
    rand = lambda: (
        torch.rand(tokens, experts, generator=gen, device="cuda")
        .argsort(1)[:, :TOP_K]
        .int()
    )
    drop = lambda p: torch.rand(tokens, TOP_K, generator=gen, device="cuda") < p
    mostly_off, third = rand(), rand()
    mostly_off[drop(0.87)] = -1
    third[drop(1 / 3)] = -1
    full = lambda e: torch.full((tokens, TOP_K), e, dtype=torch.int32, device="cuda")
    return {
        "87 % inactive": mostly_off,
        "a third inactive": third,
        "none active": full(-1),
        "all active": rand(),
        "one expert on every route": full(experts // 2),
        "the last expert on every route": full(experts - 1),
    }


def _inputs(proj_top_k, ids, k, gen, dtype=torch.bfloat16):
    tokens = ids.shape[0]
    if proj_top_k == TOP_K:
        x = torch.randn(tokens, k, generator=gen, device="cuda").to(dtype)
        return x, ids.contiguous(), tokens
    x = torch.randn(tokens * TOP_K, k, generator=gen, device="cuda").to(dtype)
    return x, ids.reshape(-1, 1).contiguous(), tokens * TOP_K


def _with_holes(sorted_ids, routes):
    """The same blocks with their columns reversed: the padding of a block that is not
    full comes before its routes. (The ids past the last whole block are no block.)"""
    whole = sorted_ids.numel() // routes * routes
    holed = sorted_ids.clone()
    holed[:whole] = sorted_ids[:whole].view(-1, routes).flip(1).reshape(-1)
    return holed


class TestGgufMoeVecMultiKt(CustomTestCase):
    def _compare(self, qtype, w, x, pids, n, top_k, rows, msg, template=True, **build):
        """Every route row of the trellis kernel against the vector kernel's and
        (``template``) the kernel template's."""
        ref = gguf_moe_a8_vec(x, w, pids, top_k, qtype, n, rows)
        self.assertEqual(int(ref[pids.reshape(-1) < 0].count_nonzero()), 0, msg)
        routes = build.pop("routes", 4)
        sorted_ids, expert_ids, ntp = moe_align_block_size(
            pids, routes, w.shape[0], pad_expert_ids=True
        )
        for label, sids in (
            ("", sorted_ids),
            (" blocks with a hole", _with_holes(sorted_ids, routes)),
        ):
            for lanes in (1, 16, 4096):
                args = (x, w, sids, expert_ids, ntp, qtype, n, top_k, rows, routes)
                own = gguf_moe_vec_multi(*args, lanes=lanes, generic=False, **build)
                where = f"{msg}{label} routes={routes} lanes={lanes} {build}"
                self.assertTrue(
                    torch.equal(own, ref),
                    f"{where}: max|d|={float((own.float() - ref.float()).abs().max()):.3e}",
                )
                if template and lanes == 16:
                    other = gguf_moe_vec_multi(
                        *args, lanes=lanes, generic=True, **build
                    )
                    self.assertTrue(torch.equal(own, other), f"{where}: template")
        return ref

    def _projections(self, qtype, rng):
        for proj, k, n, top_k in PROJECTIONS:
            yield proj, _weights(qtype, n, k, rng), k, n, top_k

    def test_the_types_with_a_kernel_of_their_own(self):
        self.assertEqual(set(KT_TYPES) | {22}, set(GGUF_MOE_VEC_MULTI_OWN_TYPES))
        # the block sizes the kernel is the default for; the test builds it at 8 too
        self.assertEqual(GGUF_MOE_VEC_MULTI_KT_MAX_ROUTES, 4)

    @torch.inference_mode()
    def test_every_type_equals_the_vector_kernel(self):
        gen = torch.Generator(device="cuda").manual_seed(4101)
        rng = np.random.default_rng(4101)
        for qtype in KT_TYPES:
            name = TYPES[qtype].name
            for proj, w, k, n, top_k in self._projections(qtype, rng):
                for tokens in (1, 6, 54):
                    for label, ids in _route_cases(tokens, gen).items():
                        x, pids, rows = _inputs(top_k, ids, k, gen)
                        ref = self._compare(
                            qtype,
                            w,
                            x,
                            pids,
                            n,
                            top_k,
                            rows,
                            f"{name} {proj} T={tokens} {label}",
                        )
                        if label == "all active":
                            self.assertTrue(bool(ref.isfinite().all()))
                            self.assertGreater(
                                int(ref.count_nonzero()), ref.numel() // 2
                            )
                del w

    @torch.inference_mode()
    def test_every_route_count_of_a_block(self):
        """Every expert on exactly ``count`` routes: each block of 8 holds that many."""
        gen = torch.Generator(device="cuda").manual_seed(4102)
        rng = np.random.default_rng(4102)
        proj, k, n, top_k = PROJECTIONS[1]
        for qtype in KT_TYPES:
            w = _weights(qtype, n, k, rng)
            for count in range(1, 9):
                order = torch.randperm(EXPERTS * count, generator=gen, device="cuda")
                pids = (order % EXPERTS).int().view(-1, 1).contiguous()
                rows = pids.shape[0]
                x = torch.randn(rows, k, generator=gen, device="cuda").bfloat16()
                msg = f"{TYPES[qtype].name} {count} routes an expert"
                self._compare(qtype, w, x, pids, n, top_k, rows, msg, routes=8)
            del w

    @torch.inference_mode()
    def test_the_deepseek_v4_shapes(self):
        """Rows of 20 blocks (gate/up) and 9 blocks (down) of 4608 and 5120 rows."""
        gen = torch.Generator(device="cuda").manual_seed(4109)
        rng = np.random.default_rng(4109)
        hidden, inter, tokens = 5120, 2304, 54
        for qtype in KT_TYPES:
            name = TYPES[qtype].name
            for proj, k, n, top_k in (
                ("w13", hidden, 2 * inter, TOP_K),
                ("w2", inter, hidden, 1),
            ):
                w = _weights(qtype, n, k, rng)
                ids = _route_cases(tokens, gen)["a third inactive"]
                x, pids, rows = _inputs(top_k, ids, k, gen)
                self._compare(
                    qtype, w, x, pids, n, top_k, rows, f"{name} {proj} full shape"
                )
                del w

    @torch.inference_mode()
    def test_every_build_of_the_kernel(self):
        """Blocks of 2, 4 and 8 routes, with and without the per-count code; fp16, fp32."""
        gen = torch.Generator(device="cuda").manual_seed(4103)
        rng = np.random.default_rng(4103)
        name = TYPES[MATRIX_TYPE].name
        builds = [
            dict(routes=routes, prefix=prefix)
            for routes in GGUF_MOE_VEC_MULTI_ROUTES
            for prefix in (True, False)
            if (routes, prefix) != (4, True)  # the default build: the test above
        ]
        for proj, w, k, n, top_k in self._projections(MATRIX_TYPE, rng):
            for tokens in (6, 54):
                for label, ids in _route_cases(tokens, gen).items():
                    for build in builds:
                        x, pids, rows = _inputs(top_k, ids, k, gen)
                        self._compare(
                            MATRIX_TYPE,
                            w,
                            x,
                            pids,
                            n,
                            top_k,
                            rows,
                            f"{name} {proj} T={tokens} {label}",
                            template=False,
                            **build,
                        )
                    for dtype in (torch.float16, torch.float32):
                        x, pids, rows = _inputs(top_k, ids, k, gen, dtype)
                        self._compare(
                            MATRIX_TYPE,
                            w,
                            x,
                            pids,
                            n,
                            top_k,
                            rows,
                            f"{name} {proj} T={tokens} {label} {dtype}",
                            template=False,
                        )
            del w

    @torch.inference_mode()
    def test_expert_range(self):
        """The experts in two weight tensors, one call per tensor on one routing."""
        gen = torch.Generator(device="cuda").manual_seed(4105)
        rng = np.random.default_rng(4105)
        lo = 5
        for first, second in ((IQ2_KT, IQ1_KT), (IQ3_KS, IQ2_KT), (IQ4_KT, IQ3_KT)):
            pair = f"{TYPES[first].name}+{TYPES[second].name}"
            for proj, k, n, top_k in PROJECTIONS:
                wa = _weights(first, n, k, rng, lo)
                wb = _weights(second, n, k, rng, EXPERTS - lo)
                for tokens in (6, 54):
                    for label, ids in _route_cases(tokens, gen).items():
                        msg = f"{pair} {proj} T={tokens} {label}"
                        x, pids, rows = _inputs(top_k, ids, k, gen)
                        # each tensor's routes on the vector kernel, the others at -1
                        ids_a = torch.where(pids < lo, pids, -1).contiguous()
                        ids_b = torch.where(pids >= lo, pids - lo, -1).contiguous()
                        ref_a = gguf_moe_a8_vec(x, wa, ids_a, top_k, first, n, rows)
                        ref_b = gguf_moe_a8_vec(x, wb, ids_b, top_k, second, n, rows)
                        ref = torch.where((ids_b.view(-1, 1) >= 0), ref_b, ref_a)
                        aligned = moe_align_block_size(
                            pids, 4, EXPERTS, pad_expert_ids=True
                        )
                        shape = (n, top_k, rows, 4)
                        out = gguf_moe_vec_multi(
                            x, wa, *aligned, first, *shape, expert_range=(0, lo)
                        )
                        # the rows of the second tensor's routes are still zero
                        self.assertTrue(torch.equal(out, ref_a), msg)
                        got = gguf_moe_vec_multi(
                            x,
                            wb,
                            *aligned,
                            second,
                            *shape,
                            expert_range=(lo, EXPERTS),
                            out=out,
                        )
                        self.assertIs(got, out)
                        self.assertTrue(torch.equal(out, ref), msg)
                del wa, wb

    @torch.inference_mode()
    def test_quantised_input(self):
        """The down projection on the Q8_1 blocks of the fused SwiGLU kernel."""
        gen = torch.Generator(device="cuda").manual_seed(4106)
        rng = np.random.default_rng(4106)
        inter, hidden = 2304, 88
        for qtype in (IQ2_KT, IQ1_KT):
            w2 = _weights(qtype, hidden, inter, rng)
            for tokens in (6, 54):
                for label, ids in _route_cases(tokens, gen).items():
                    msg = f"{TYPES[qtype].name} T={tokens} {label}"
                    rows = tokens * TOP_K
                    h = (
                        torch.randn(rows, 2 * inter, generator=gen, device="cuda") * 4.0
                    ).bfloat16()
                    pids = ids.reshape(-1, 1).contiguous()
                    a, quantized = gguf_moe_cold_swiglu_q8(
                        h, pids.view(-1), SWIGLU_LIMIT
                    )
                    active = pids.view(-1) >= 0
                    a[~active] = 0  # undefined rows: the reference reads none of them
                    ref = gguf_moe_a8_vec(a, w2, pids, 1, qtype, hidden, rows)
                    aligned = moe_align_block_size(
                        pids, 4, EXPERTS, pad_expert_ids=True
                    )
                    args = (a, w2, *aligned, qtype, hidden, 1, rows, 4)
                    self.assertTrue(torch.equal(gguf_moe_vec_multi(*args), ref), msg)
                    got = gguf_moe_vec_multi(*args, quantized_input=quantized)
                    self.assertTrue(torch.equal(got, ref), f"{msg}: quantised input")
            del w2

    @torch.inference_mode()
    def test_graph_replay_on_new_routes(self):
        gen = torch.Generator(device="cuda").manual_seed(4107)
        rng = np.random.default_rng(4107)
        qtype = MATRIX_TYPE
        proj, k, n, top_k = PROJECTIONS[0]
        w = _weights(qtype, n, k, rng)
        tokens = 54
        cases = list(_route_cases(tokens, gen).values())
        x = torch.randn(tokens, k, generator=gen, device="cuda").bfloat16()
        ids = cases[0].clone()

        def multi():
            aligned = moe_align_block_size(ids, 4, EXPERTS, pad_expert_ids=True)
            return gguf_moe_vec_multi(x, w, *aligned, qtype, n, TOP_K, tokens, 4)

        multi()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = multi()
        for new_ids in cases:  # from 87 % inactive to every route active
            x.copy_(torch.randn(tokens, k, generator=gen, device="cuda").bfloat16())
            ids.copy_(new_ids)
            graph.replay()
            ref = gguf_moe_a8_vec(x, w, ids, TOP_K, qtype, n, tokens)
            self.assertTrue(torch.equal(out, ref))

    @torch.inference_mode()
    def test_one_launch_for_three_tensors(self):
        """IQ3_KS, IQ2_KT and IQ1_KT tensors in one launch: every route's row is the
        single-route kernel's on its tensor; the rows of the experts below and above
        the tensors are not written."""
        gen = torch.Generator(device="cuda").manual_seed(4108)
        rng = np.random.default_rng(4108)
        experts, first = 20, 2
        types = (IQ3_KS, IQ2_KT, IQ1_KT)
        ranges = ((2, 7), (7, 12), (12, 17))
        for proj, k, n, top_k in PROJECTIONS:
            weights = [
                _weights(t, n, k, rng, hi - lo) for t, (lo, hi) in zip(types, ranges)
            ]
            for tokens in (1, 7, 54):
                ids = torch.randint(
                    -3, experts, (tokens, TOP_K), generator=gen, device="cuda"
                )
                x, pids, rows = _inputs(top_k, ids.clamp_min(-1).int(), k, gen)
                routes = pids.numel()
                ids1 = pids.view(-1)
                inside = (ids1 >= ranges[0][0]) & (ids1 < ranges[-1][1])

                def untouched():
                    return torch.full((routes, n), 7.0, device="cuda").bfloat16()

                want = untouched()
                for w, t, r in zip(weights, types, ranges):
                    gguf_moe_a8_vec(
                        x, w, pids, top_k, t, n, rows, expert_range=r, out=want
                    )
                # the single-route kernel writes zero for a negative route; the
                # multi-route kernels do not write that row
                want[ids1 < 0] = 7.0
                for block in (4, 8):
                    s, e, p = moe_align_block_size(
                        pids, block, experts, pad_expert_ids=True
                    )
                    for name, sids in (("", s), (" with holes", _with_holes(s, block))):
                        got = gguf_moe_vec_multi_fused(
                            x,
                            weights,
                            types,
                            sids,
                            e,
                            p,
                            n,
                            top_k,
                            rows,
                            block,
                            first_expert=first,
                            out=untouched(),
                        )
                        msg = f"{proj} T={tokens} block={block}{name}"
                        self.assertTrue(torch.equal(got, want), msg)
                        self.assertTrue(bool((got[~inside] == 7.0).all()), msg)
            del weights


if __name__ == "__main__":
    unittest.main()
