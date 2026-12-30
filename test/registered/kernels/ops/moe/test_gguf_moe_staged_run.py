"""The run form of the staged MoE MMQ kernel (``gguf_moe_mmq_staged(..., run=)``), bit for bit.

A CTA of the run form takes up to ``run`` consecutive blocks of 64 routes of one expert
and unpacks the expert's weights once for all of them; the arithmetic of a (route, row)
is the 16-route kernel's, so the output must equal ``gguf_moe_mmq`` in blocks of 16.

* Every type of ``GGUF_MOE_MMQ_STAGED_TYPES`` (the 41 of the MoE MMQ kernel) at a small
  expert shape, where 8 experts get 1, 4 and 10 blocks of routes (a run of one block, a
  run a CTA takes whole, runs that several CTAs share, last blocks of 1 to 8 column
  groups): the dense layout, the compact output (``sorted_rows``) and the counted input
  (``row_count``), 3 blocks a CTA; 2 and 4 blocks a CTA for one type of each staged
  product and staging form.
* The shape of a prefill of 2048 tokens on 128 experts of 4096 x 1536 with top-8 (95 to
  165 routes an expert: two or three blocks) and 1024 tokens (one or two), for the types
  of ``RUN_FULL``.
* The expert range of a layer whose experts come in several types (``expert_range``).
* One captured compact call replayed on new routes whose runs differ, the count on the
  device.

Random packed rows with finite scales.
"""

import unittest

import torch

from sglang.kernels.ops.moe.gguf_moe_mmq import gguf_moe_mmq
from sglang.kernels.ops.moe.gguf_moe_mmq_staged import (
    GGUF_MOE_MMQ_STAGED_RUN_BLOCK,
    GGUF_MOE_MMQ_STAGED_RUNS,
    GGUF_MOE_MMQ_STAGED_TYPES,
    gguf_moe_mmq_staged,
    gguf_moe_mmq_staged_runs,
)
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)
from sglang.srt.layers.quantization import hotcold as hc
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.gguf_kernel_rows import RECIPE_ORDER, kernel_rows
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=240, stage="nightly", runner_config="1-gpu-large")

WIDE = GGUF_MOE_MMQ_STAGED_RUN_BLOCK
TOP_K = 6
IQ2_S, Q4_0, Q4_K, IQ3_K, IQ3_KS = 22, 2, 12, 138, 156
Q8_0, Q2_K, IQ5_K, IQ4_KS = 8, 10, 140, 144
# One type of each staged product (a scale a 32 values, a scale a 16 values, the two with
# a min) and staging form (two staged tiles a CTA: IQ2_S, IQ3_K, IQ3_KS, Q2_K; one: Q4_0,
# IQ4_KS, Q4_K, Q8_0, IQ5_K).
RUN_FULL = (IQ2_S, Q4_0, IQ3_K, IQ3_KS, Q2_K, IQ4_KS, Q4_K, Q8_0, IQ5_K)


def _bits(a, b):
    """Equal as values and as bit patterns (so +0 against -0 and NaN count)."""
    return bool(torch.equal(a, b)) and bool(
        torch.equal(a.view(torch.int16), b.view(torch.int16))
    )


def _route_cases(tokens, experts, top_k, gen):
    """name -> int32 [tokens, top_k]; -1 = not a route of this layer."""
    rand = lambda: (
        torch.rand(tokens, experts, generator=gen, device="cuda")
        .argsort(1)[:, :top_k]
        .int()
    )
    mostly_off = rand()
    mostly_off[torch.rand(tokens, top_k, generator=gen, device="cuda") < 0.86] = -1
    few = torch.randint(
        0, 3, (tokens, top_k), generator=gen, device="cuda", dtype=torch.int32
    ) * ((experts - 1) // 2)  # the first, a middle and the last expert: long runs
    return {"86 % inactive": mostly_off, "all active": rand(), "three experts": few}


def _inputs(proj_top_k, ids, k, gen, dtype=torch.bfloat16):
    tokens, top_k = ids.shape
    if proj_top_k != 1:
        x = torch.randn(tokens, k, generator=gen, device="cuda").to(dtype)
        return x, ids.contiguous(), tokens
    x = torch.randn(tokens * top_k, k, generator=gen, device="cuda").to(dtype)
    return x, ids.reshape(-1, 1).contiguous(), tokens * top_k


def _align(ids, block, experts):
    return moe_align_block_size(ids, block, experts, pad_expert_ids=True)


def _mmq16(x, w, ids, qtype, n, top_k, rows, experts=None):
    s, e, p = _align(ids, 16, w.shape[0] if experts is None else experts)
    return gguf_moe_mmq(x, w, s, e, p, qtype, n, top_k, rows, 16)


def _run(x, w, ids, qtype, n, top_k, rows, run, experts=None, **kw):
    s, e, p = _align(ids, WIDE, w.shape[0] if experts is None else experts)
    return gguf_moe_mmq_staged(
        x, w, s, e, p, qtype, n, top_k, rows, WIDE, run=run, **kw
    )


def _blocks(ids, experts):
    """The blocks of 64 routes of the expert with the most routes."""
    active = ids[ids >= 0].long()
    if active.numel() == 0:
        return 0
    return -(-int(torch.bincount(active, minlength=experts).max()) // WIDE)


class TestGgufMoeMmqStagedRun(CustomTestCase):
    EXPERTS = 8
    # (name, rows N, values K, top-k of the op): 200 rows end a tile after 72 (need_check)
    PROJECTIONS = (("w13", 200, 768, TOP_K), ("w2", 256, 512, 1))

    @torch.inference_mode()
    def test_every_type_at_a_small_shape(self):
        longest = 0
        for qtype in RECIPE_ORDER:
            gen = torch.Generator(device="cuda").manual_seed(8100 + qtype)
            lengths = GGUF_MOE_MMQ_STAGED_RUNS if qtype in RUN_FULL else (3,)
            compared = 0
            with self.subTest(type=qtype):
                for proj, n, k, top_k in self.PROJECTIONS:
                    w = kernel_rows(qtype, (self.EXPERTS, n), k, gen)
                    for tokens in (65, 300):
                        cases = _route_cases(tokens, self.EXPERTS, TOP_K, gen)
                        for label, ids in cases.items():
                            msg = f"type {qtype} {proj} T={tokens} {label}"
                            x, pids, rows = _inputs(top_k, ids, k, gen)
                            longest = max(longest, _blocks(pids, self.EXPERTS))
                            ref = _mmq16(x, w, pids, qtype, n, top_k, rows)
                            self.assertTrue(bool(ref.isfinite().all()), msg)
                            for run in lengths:
                                got = _run(x, w, pids, qtype, n, top_k, rows, run)
                                self.assertTrue(_bits(got, ref), f"{msg} run={run}")
                                compared += 1
                            if label == "all active":
                                continue
                            # the compact output, and (down) the counted input
                            active = pids.reshape(-1) >= 0
                            s, e, ntp = _align(pids, WIDE, self.EXPERTS)
                            _, sorted_rows, count = hc._compact_row_map(pids, s, ntp)
                            cold = int(count)
                            got = gguf_moe_mmq_staged(
                                x,
                                w,
                                s,
                                e,
                                ntp,
                                qtype,
                                n,
                                top_k,
                                rows,
                                WIDE,
                                zero_init=False,
                                sorted_rows=sorted_rows,
                                out_rows=pids.numel(),
                                run=3,
                            )
                            self.assertTrue(
                                _bits(got[:cold], ref[active]), f"{msg} compact output"
                            )
                            compared += 1
                            if top_k != 1:
                                continue
                            a = torch.full_like(x, float("nan"))
                            a[:cold] = x[active]
                            got = gguf_moe_mmq_staged(
                                a,
                                w,
                                sorted_rows,
                                e,
                                ntp,
                                qtype,
                                n,
                                1,
                                rows,
                                WIDE,
                                zero_init=False,
                                row_count=count,
                                run=3,
                            )
                            self.assertTrue(
                                _bits(got[:cold], ref[active]), f"{msg} counted input"
                            )
                            compared += 1
                    del w
            print(f"run form type {qtype}: {compared} cases equal", flush=True)
        # the routes of three experts: runs that four CTAs of 3 blocks share
        self.assertGreaterEqual(longest, 10)
        # float16 activations
        gen = torch.Generator(device="cuda").manual_seed(8199)
        w = kernel_rows(IQ3_KS, (self.EXPERTS, 200), 768, gen)
        ids = _route_cases(300, self.EXPERTS, TOP_K, gen)["all active"]
        x, pids, rows = _inputs(TOP_K, ids, 768, gen, torch.float16)
        ref = _mmq16(x, w, pids, IQ3_KS, 200, TOP_K, rows)
        self.assertTrue(_bits(_run(x, w, pids, IQ3_KS, 200, TOP_K, rows, 3), ref))

    @torch.inference_mode()
    def test_a_prefill_on_128_experts(self):
        hidden, inter, experts, top_k = 4096, 1536, 128, 8
        for qtype in RUN_FULL:
            gen = torch.Generator(device="cuda").manual_seed(8200 + qtype)
            compared = 0
            for proj, n, k, op_top_k in (
                ("w13", 2 * inter, hidden, top_k),
                ("w2", hidden, inter, 1),
            ):
                # one expert's rows for every expert: the routes differ, not the bytes
                w = (
                    kernel_rows(qtype, (1, n), k, gen)
                    .repeat(experts, 1, 1)
                    .contiguous()
                )
                for tokens, most in ((1024, 2), (2048, 3)):
                    ids = (
                        torch.rand(tokens, experts, generator=gen, device="cuda")
                        .argsort(1)[:, :top_k]
                        .int()
                    )
                    x, pids, rows = _inputs(op_top_k, ids, k, gen)
                    self.assertEqual(_blocks(pids, experts), most)
                    ref = _mmq16(x, w, pids, qtype, n, op_top_k, rows)
                    self.assertGreater(int(ref.count_nonzero()), 0)
                    for run in GGUF_MOE_MMQ_STAGED_RUNS:
                        got = _run(x, w, pids, qtype, n, op_top_k, rows, run)
                        self.assertTrue(
                            _bits(got, ref),
                            f"type {qtype} {proj} T={tokens} run={run}: max|d|="
                            f"{float((got.float() - ref.float()).abs().max()):.3e}",
                        )
                        compared += 1
                del w
            print(f"run form type {qtype}, 128 experts: {compared} cases equal")

    @torch.inference_mode()
    def test_the_expert_range_of_a_group(self):
        # experts 2 .. 5 of 8 as one group's tensor: its routes' rows are the one-type call's,
        # the rows of the other routes keep the caller's bytes
        lo, hi, n, k = 2, 6, 200, 768
        for qtype in (IQ2_S, IQ3_KS, Q8_0):
            gen = torch.Generator(device="cuda").manual_seed(8300 + qtype)
            w = kernel_rows(qtype, (self.EXPERTS, n), k, gen)
            group = w[lo:hi].contiguous()
            for tokens in (65, 300):
                ids = _route_cases(tokens, self.EXPERTS, TOP_K, gen)["all active"]
                x, pids, rows = _inputs(TOP_K, ids, k, gen)
                ref = _mmq16(x, w, pids, qtype, n, TOP_K, rows)
                inside = ((pids >= lo) & (pids < hi)).reshape(-1)
                for run in GGUF_MOE_MMQ_STAGED_RUNS:
                    out = torch.full_like(ref, 7.0)
                    got = _run(
                        x,
                        group,
                        pids,
                        qtype,
                        n,
                        TOP_K,
                        rows,
                        run,
                        experts=self.EXPERTS,
                        expert_range=(lo, hi),
                        out=out,
                    )
                    self.assertIs(got, out)
                    self.assertTrue(_bits(got[inside], ref[inside]))
                    self.assertTrue(bool((got[~inside] == 7.0).all()))

    @torch.inference_mode()
    def test_graph_replay_with_the_count_on_the_device(self):
        # one captured compact call (row map, gate/up into compact rows, counted down projection)
        # replayed on new routes: the runs change from one block to ten, nothing is read on the host
        # (gate/up: 256 rows of 768 values; down: 200 rows, a tile that ends after 72, of 256 values)
        qtype, tokens, experts, inter, k, rows_down = (
            IQ3_KS,
            300,
            self.EXPERTS,
            256,
            768,
            200,
        )
        gen = torch.Generator(device="cuda").manual_seed(8400)
        w13 = kernel_rows(qtype, (experts, inter), k, gen)
        w2 = kernel_rows(qtype, (experts, rows_down), inter, gen)
        cases = list(_route_cases(tokens, experts, TOP_K, gen).values())
        x = torch.randn(tokens, k, generator=gen, device="cuda").bfloat16()
        ids = cases[0].clone()
        bound = tokens * TOP_K

        def call():
            s, e, ntp = _align(ids, WIDE, experts)
            _, sorted_rows, count = hc._compact_row_map(ids, s, ntp)
            h = gguf_moe_mmq_staged(
                x,
                w13,
                s,
                e,
                ntp,
                qtype,
                inter,
                TOP_K,
                tokens,
                WIDE,
                zero_init=False,
                sorted_rows=sorted_rows,
                out_rows=bound,
                run=3,
            )
            y = gguf_moe_mmq_staged(
                h,
                w2,
                sorted_rows,
                e,
                ntp,
                qtype,
                rows_down,
                1,
                bound,
                WIDE,
                zero_init=False,
                row_count=count,
                run=3,
            )
            return h, y, count

        call()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            h, y, count = call()
        seen = set()
        for new_ids in cases:
            x.copy_(torch.randn(tokens, k, generator=gen, device="cuda").bfloat16())
            ids.copy_(new_ids)
            graph.replay()
            seen.add(_blocks(ids, experts))
            active = (ids >= 0).reshape(-1)
            cold = int(count)
            self.assertEqual(cold, int(active.sum()))
            ref_h = _mmq16(x, w13, ids, qtype, inter, TOP_K, tokens)
            self.assertTrue(_bits(h[:cold], ref_h[active]))
            ref_y = _mmq16(
                ref_h,
                w2,
                ids.reshape(-1, 1).contiguous(),
                qtype,
                rows_down,
                1,
                bound,
            )
            self.assertTrue(_bits(y[:cold], ref_y[active]))
        self.assertEqual(len(seen), len(cases))

    def test_the_tables(self):
        self.assertEqual(set(RECIPE_ORDER), set(GGUF_MOE_MMQ_STAGED_TYPES))
        for qtype in GGUF_MOE_MMQ_STAGED_TYPES:
            self.assertEqual(gguf_moe_mmq_staged_runs(qtype, 64), (2, 3, 4), qtype)
            self.assertEqual(gguf_moe_mmq_staged_runs(qtype, 32), (), qtype)
        self.assertEqual(gguf_moe_mmq_staged_runs(1, 64), ())  # F16: not a type of it
        with self.assertRaises(ValueError):
            gguf_moe_mmq_staged(
                torch.empty(1, 256, dtype=torch.bfloat16),
                torch.empty(1, 1, 82, dtype=torch.uint8),
                torch.empty(64, dtype=torch.int32),
                torch.empty(1, dtype=torch.int32),
                torch.empty(1, dtype=torch.int32),
                IQ2_S,
                1,
                1,
                1,
                64,
                run=5,
            )


if __name__ == "__main__":
    unittest.main()
