"""The multi-route GGUF MoE vector kernel on every type it serves, against the
single-route vector kernel, bit for bit.

``gguf_moe_vec_multi`` (several routes of one expert per block, the weight rows read
once per block) must give every route the row ``gguf_moe_a8_vec`` gives it: the same
Q8_1 activations, the same dot product, the same order of the additions. On random
valid rows:

* every type of ``GGUF_MOE_VEC_MULTI_TYPES`` (those of the vector kernel) at a small
  expert shape, the types most used in published recipes first: both projections
  (gate/up reads a token row per route, down a row per route), routes with repeats,
  negative ids, none or all active, one expert on every route, blocks with a hole (a
  padded column before a route), several lane counts;
* the same at DeepSeek-V4.1 expert shapes for six types (IQ2_S, Q4_0, IQ3_K, IQ2_KT,
  IQ3_KS, IQ1_KT);
* blocks of 2, 4 and 8 routes, with and without the code built per route count, and
  fp16 and fp32 inputs, on one type (the kernel template is the same for all);
* the experts in two weight tensors (``expert_range``) on one routing, of one type and
  of two, the second call writing into the first one's output;
* the down projection fed with the Q8_1 blocks of ``gguf_moe_cold_swiglu_q8`` against
  its own quantisation launch (Q4_0 reads the block sums that kernel writes);
* IQ2_S on the kernel template against IQ2_S on its own kernel;
* one CUDA-graph capture replayed on new routes.
"""

import unittest

import numpy as np
import torch

from sglang.kernels.ops.moe.gguf_moe_cold_swiglu import gguf_moe_cold_swiglu_q8
from sglang.kernels.ops.moe.gguf_moe_vec import gguf_moe_a8_vec
from sglang.kernels.ops.moe.gguf_moe_vec_multi import (
    GGUF_MOE_VEC_MULTI_ROUTES,
    GGUF_MOE_VEC_MULTI_TYPES,
    gguf_moe_vec_multi,
)
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.ggml_quant_reference import TYPES, random_rows
from sglang.test.kernels.gguf_kernel_rows import RECIPE_ORDER, kernel_rows
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=240, stage="nightly", runner_config="1-gpu-large")

HIDDEN, INTER, TOP_K, EXPERTS = 5120, 2304, 6, 12
IQ2_S, Q4_0, IQ3_KS, IQ2_KT = 22, 2, 156, 153
# the types compared at the full expert shapes; every type runs the small shape
FULL_SHAPE_TYPES = (IQ2_S, Q4_0, 138, IQ2_KT, IQ3_KS, 158)
SMALL_HIDDEN, SMALL_INTER = 1024, 512
# the type that runs every build of the kernel template (routes, per-count code, dtype)
MATRIX_TYPE = IQ3_KS
SWIGLU_LIMIT = 10.0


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
    full comes before its routes."""
    return sorted_ids.view(-1, routes).flip(1).reshape(-1).contiguous()


class TestGgufMoeVecMultiTypes(CustomTestCase):
    def _compare(self, qtype, w, x, pids, n, top_k, rows, msg, **build):
        """Every route row of the multi-route kernel against the vector kernel's."""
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
                got = gguf_moe_vec_multi(
                    x,
                    w,
                    sids,
                    expert_ids,
                    ntp,
                    qtype,
                    n,
                    top_k,
                    rows,
                    routes,
                    lanes=lanes,
                    **build,
                )
                self.assertTrue(
                    torch.equal(got, ref),
                    f"{msg}{label} routes={routes} lanes={lanes} {build}: "
                    f"max|d|={float((got.float() - ref.float()).abs().max()):.3e}",
                )
        return ref

    def _projections(self, qtype, rng):
        """(name, weight, K, N, top_k of the op)."""
        yield "w13", _weights(qtype, 2 * INTER, HIDDEN, rng), HIDDEN, 2 * INTER, TOP_K
        yield "w2", _weights(qtype, HIDDEN, INTER, rng), INTER, HIDDEN, 1

    @torch.inference_mode()
    def test_every_type_at_a_small_shape(self):
        """Every type: the kernel template of a type calls the dot product of its row
        of the vector kernels' table, which also launches the reference."""
        self.assertEqual(set(RECIPE_ORDER), set(GGUF_MOE_VEC_MULTI_TYPES))
        self.assertEqual(len(GGUF_MOE_VEC_MULTI_TYPES), len(RECIPE_ORDER))
        hidden, inter = SMALL_HIDDEN, SMALL_INTER
        for qtype in RECIPE_ORDER:
            name = TYPES[qtype].name
            gen = torch.Generator(device="cuda").manual_seed(3200 + qtype)
            compared = 0
            with self.subTest(type=name):
                for proj, k, n, top_k in (
                    ("w13", hidden, 2 * inter, TOP_K),
                    ("w2", inter, hidden, 1),
                ):
                    w = kernel_rows(qtype, (EXPERTS, n), k, gen)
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
                            compared += 1
                            if label == "all active":
                                self.assertTrue(bool(ref.isfinite().all()))
                                self.assertGreater(
                                    int(ref.count_nonzero()), ref.numel() // 2
                                )
                print(f"vecm {name} ({qtype}): {compared} cases equal", flush=True)

    @torch.inference_mode()
    def test_every_type_equals_the_vector_kernel(self):
        gen = torch.Generator(device="cuda").manual_seed(3101)
        rng = np.random.default_rng(3101)
        for qtype in FULL_SHAPE_TYPES:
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
    def test_every_build_of_the_kernel(self):
        """Blocks of 2, 4 and 8 routes, with and without the per-count code; fp16, fp32."""
        gen = torch.Generator(device="cuda").manual_seed(3102)
        rng = np.random.default_rng(3102)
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
                        )
            del w

    @torch.inference_mode()
    def test_iq2_s_template_equals_its_own_kernel(self):
        gen = torch.Generator(device="cuda").manual_seed(3103)
        rng = np.random.default_rng(3103)
        for proj, w, k, n, top_k in self._projections(IQ2_S, rng):
            for tokens in (6, 54):
                for label, ids in _route_cases(tokens, gen).items():
                    x, pids, rows = _inputs(top_k, ids, k, gen)
                    sorted_ids, expert_ids, ntp = moe_align_block_size(
                        pids, 4, w.shape[0], pad_expert_ids=True
                    )
                    args = (x, w, sorted_ids, expert_ids, ntp, IQ2_S, n, top_k, rows, 4)
                    own = gguf_moe_vec_multi(*args, generic=False)
                    self.assertTrue(
                        torch.equal(gguf_moe_vec_multi(*args, generic=True), own),
                        f"{proj} T={tokens} {label}",
                    )

    @torch.inference_mode()
    def test_expert_range(self):
        """The experts in two weight tensors, one call per tensor on one routing."""
        gen = torch.Generator(device="cuda").manual_seed(3104)
        rng = np.random.default_rng(3104)
        lo = 5
        for first, second in (
            (IQ3_KS, IQ3_KS),
            (IQ2_S, IQ2_S),
            (IQ3_KS, IQ2_KT),
            (IQ2_KT, IQ2_S),
        ):
            pair = f"{TYPES[first].name}+{TYPES[second].name}"
            for proj, k, n, top_k in (
                ("w13", HIDDEN, 2 * INTER, TOP_K),
                ("w2", INTER, HIDDEN, 1),
            ):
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
                        sorted_ids, expert_ids, ntp = moe_align_block_size(
                            pids, 4, EXPERTS, pad_expert_ids=True
                        )
                        aligned = (sorted_ids, expert_ids, ntp)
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

    def test_expert_range_is_checked(self):
        rng = np.random.default_rng(3105)
        w = _weights(IQ3_KS, 8, 256, rng, 4)
        x = torch.zeros(2, 256, dtype=torch.bfloat16, device="cuda")
        ids = torch.zeros(2, 1, dtype=torch.int32, device="cuda")
        aligned = moe_align_block_size(ids, 4, 4, pad_expert_ids=True)
        for bad in ((0, 5), (1, 4), (3, 3), (-1, 3)):
            with self.assertRaises(Exception, msg=str(bad)):
                gguf_moe_vec_multi(x, w, *aligned, IQ3_KS, 8, 1, 2, 4, expert_range=bad)
        with self.assertRaises(ValueError):
            gguf_moe_vec_multi(x, w, *aligned, 9999, 8, 1, 2, 4)

    @torch.inference_mode()
    def test_quantised_input(self):
        """The down projection on the Q8_1 blocks of the fused SwiGLU kernel."""
        gen = torch.Generator(device="cuda").manual_seed(3106)
        rng = np.random.default_rng(3106)
        for qtype in (Q4_0, IQ3_KS):
            w2 = _weights(qtype, HIDDEN, INTER, rng)
            for tokens in (6, 54):
                for label, ids in _route_cases(tokens, gen).items():
                    msg = f"{TYPES[qtype].name} T={tokens} {label}"
                    rows = tokens * TOP_K
                    h = (
                        torch.randn(rows, 2 * INTER, generator=gen, device="cuda") * 4.0
                    ).bfloat16()
                    pids = ids.reshape(-1, 1).contiguous()
                    a, quantized = gguf_moe_cold_swiglu_q8(
                        h, pids.view(-1), SWIGLU_LIMIT
                    )
                    active = pids.view(-1) >= 0
                    a[~active] = 0  # undefined rows: the reference reads none of them
                    ref = gguf_moe_a8_vec(a, w2, pids, 1, qtype, HIDDEN, rows)
                    sorted_ids, expert_ids, ntp = moe_align_block_size(
                        pids, 4, EXPERTS, pad_expert_ids=True
                    )
                    args = (
                        a,
                        w2,
                        sorted_ids,
                        expert_ids,
                        ntp,
                        qtype,
                        HIDDEN,
                        1,
                        rows,
                        4,
                    )
                    self.assertTrue(torch.equal(gguf_moe_vec_multi(*args), ref), msg)
                    got = gguf_moe_vec_multi(*args, quantized_input=quantized)
                    self.assertTrue(torch.equal(got, ref), f"{msg}: quantised input")
            del w2

    @torch.inference_mode()
    def test_graph_replay_on_new_routes(self):
        gen = torch.Generator(device="cuda").manual_seed(3107)
        rng = np.random.default_rng(3107)
        qtype = MATRIX_TYPE
        w = _weights(qtype, 2 * INTER, HIDDEN, rng)
        tokens = 54
        cases = list(_route_cases(tokens, gen).values())
        x = torch.randn(tokens, HIDDEN, generator=gen, device="cuda").bfloat16()
        ids = cases[0].clone()

        def multi():
            aligned = moe_align_block_size(ids, 4, EXPERTS, pad_expert_ids=True)
            return gguf_moe_vec_multi(
                x, w, *aligned, qtype, 2 * INTER, TOP_K, tokens, 4
            )

        multi()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = multi()
        for new_ids in cases:  # from 87 % inactive to every route active
            x.copy_(
                torch.randn(tokens, HIDDEN, generator=gen, device="cuda").bfloat16()
            )
            ids.copy_(new_ids)
            graph.replay()
            ref = gguf_moe_a8_vec(x, w, ids, TOP_K, qtype, 2 * INTER, tokens)
            self.assertTrue(torch.equal(out, ref))


if __name__ == "__main__":
    unittest.main()
