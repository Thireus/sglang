"""The wide-block and staged MoE MMQ kernels for every type of the MoE MMQ kernel, bit for bit.

* ``gguf_moe_mmq_wide`` (16 / 32 / 64 / 128 routes of one expert per CTA) against
  ``gguf_moe_mmq`` in blocks of 16: the type's own tile loader and product per element,
  so the output must be equal.
* ``gguf_moe_mmq_staged`` (32 / 64 routes, the packed rows staged through shared memory)
  against the same reference, on the dense layout, the compact output (``sorted_rows``)
  and the counted input (``row_count``).
* Both for every type of ``GGUF_MOE_MMQ_WIDE_TYPES`` and ``GGUF_MOE_MMQ_STAGED_TYPES``
  (those of the MoE MMQ kernel) at a small expert shape, the types most used in
  published recipes first; at DeepSeek-V4.1 expert shapes for the types of
  ``WIDE_FULL`` and ``STAGED_FULL``: one of each staged product (a scale a 32 values, a
  scale a 16 values, the two with a min) and of each staging form (two staged tiles a
  CTA, one at 64 routes only, one at both block sizes).
* The expert range of a layer whose cold experts come in several types
  (``expert_range``): the rows of the routes inside the range equal the one-type call's,
  no other row of the caller's buffer is written.
* IQ2_S on the generic staged body against its own staged kernel.
* One captured call replayed on new routes, the compact count on the device.
* ``cold_moe`` above the MMQ threshold for the types the cold tier stages: its default
  (the staged kernel, compact rows by a device count) against the wide-block and the
  16-route kernels on the dense layout.
* The staged module a layer builds at load (``check_kernels``) is the one its first
  prefill calls: no module load in service.

Random packed rows with finite scales; 65, 150 and 2048 tokens at the DeepSeek-V4.1
shapes; small shapes whose row count is and is not a multiple of 128.
"""

import os
import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.moe.gguf_moe_mmq import gguf_moe_mmq
from sglang.kernels.ops.moe.gguf_moe_mmq_staged import (
    GGUF_MOE_MMQ_STAGED_TYPES,
    gguf_moe_mmq_staged,
    gguf_moe_mmq_staged_blocks,
)
from sglang.kernels.ops.moe.gguf_moe_mmq_wide import (
    GGUF_MOE_MMQ_WIDE_BLOCKS,
    GGUF_MOE_MMQ_WIDE_TYPES,
    gguf_moe_mmq_wide,
)
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)
from sglang.srt.layers.quantization import hotcold as hc
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.gguf_kernel_rows import RECIPE_ORDER, kernel_rows
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=240, stage="nightly", runner_config="1-gpu-large")

HIDDEN, INTER, TOP_K, EXPERTS = 5120, 2304, 6, 48
IQ2_S, Q4_0, Q4_K, IQ3_K, IQ2_KT, IQ3_KS, IQ1_KT = 22, 2, 12, 138, 153, 156, 158
Q8_0, Q2_K, IQ5_K, IQ4_KS = 8, 10, 140, 144
# The types compared at the DeepSeek-V4.1 shapes (every type runs the small shapes).
WIDE_FULL = (IQ2_S, Q4_0, Q4_K, IQ3_K, IQ2_KT, IQ3_KS, IQ1_KT)
# Staged: the template's four products and three staging forms. Two staged tiles a CTA
# at both block sizes: IQ2_S, IQ3_K, IQ2_KT, IQ3_KS, IQ1_KT and Q2_K (a scale and a min
# a 16 values); two at 32 routes, one at 64: Q4_0, IQ4_KS and Q4_K (a scale and a min a
# 32 values, the activation sums); one at both: Q8_0 and IQ5_K.
STAGED_FULL = (IQ2_S, Q4_0, IQ3_K, IQ2_KT, IQ3_KS, IQ1_KT, Q2_K, IQ4_KS, Q4_K, Q8_0, IQ5_K)  # fmt: skip
TOKENS = (65, 150, 2048)
SWITCHES = (
    "SGLANG_HOTCOLD_COLD_KERNEL",
    "SGLANG_HOTCOLD_MMQ_MIN_TOKENS",
    "SGLANG_HOTCOLD_MMQ_WIDE",
    "SGLANG_HOTCOLD_MMQ_WIDE_MIN_TOKENS",
    "SGLANG_HOTCOLD_MMQ_STAGED",
    "SGLANG_HOTCOLD_PREFILL_COMPACT",
    "SGLANG_HOTCOLD_PREFILL_FLOAT",
)


def _env(**kv):
    """The switches as given, every other one at its default."""
    clean = {k: v for k, v in os.environ.items() if k not in SWITCHES}
    clean.update({k: str(v) for k, v in kv.items()})
    return patch.dict(os.environ, clean, clear=True)


def _bits(a, b):
    """Equal as values and as bit patterns (so +0 against -0 and NaN count)."""
    return bool(torch.equal(a, b)) and bool(
        torch.equal(a.view(torch.int16), b.view(torch.int16))
    )


def _rows(qtype, shape, k, gen):
    """Random valid packed rows uint8 [*shape, row_bytes] of any type of the kernels."""
    return kernel_rows(qtype, shape, k, gen)


def _route_cases(tokens, experts, gen):
    """name -> int32 [tokens, TOP_K]; -1 = not a route of this tier."""
    rand = lambda: (
        torch.rand(tokens, experts, generator=gen, device="cuda")
        .argsort(1)[:, :TOP_K]
        .int()
    )
    mostly_off = rand()
    mostly_off[torch.rand(tokens, TOP_K, generator=gen, device="cuda") < 0.86] = -1
    few = torch.randint(
        0, 3, (tokens, TOP_K), generator=gen, device="cuda", dtype=torch.int32
    ) * ((experts - 1) // 2)  # the first, a middle and the last expert: full blocks
    return {"86 % inactive": mostly_off, "all active": rand(), "three experts": few}


def _projections(qtype, gen, experts=EXPERTS):
    """(name, weight, K, N, top_k of the op)."""
    w13 = _rows(qtype, (experts, 2 * INTER), HIDDEN, gen)
    yield "w13", w13, HIDDEN, 2 * INTER, TOP_K
    del w13
    w2 = _rows(qtype, (experts, HIDDEN), INTER, gen)
    yield "w2", w2, INTER, HIDDEN, 1


def _inputs(proj_top_k, ids, k, gen, dtype=torch.bfloat16):
    tokens = ids.shape[0]
    if proj_top_k == TOP_K:
        x = torch.randn(tokens, k, generator=gen, device="cuda").to(dtype)
        return x, ids.contiguous(), tokens
    x = torch.randn(tokens * TOP_K, k, generator=gen, device="cuda").to(dtype)
    return x, ids.reshape(-1, 1).contiguous(), tokens * TOP_K


def _align(ids, block, experts):
    return moe_align_block_size(ids, block, experts, pad_expert_ids=True)


def _mmq16(x, w, ids, qtype, n, top_k, rows):
    s, e, p = _align(ids, 16, w.shape[0])
    return gguf_moe_mmq(x, w, s, e, p, qtype, n, top_k, rows, 16)


def _wide(x, w, ids, qtype, n, top_k, rows, wide, experts=None, **kw):
    s, e, p = _align(ids, wide, w.shape[0] if experts is None else experts)
    return gguf_moe_mmq_wide(x, w, s, e, p, qtype, n, top_k, rows, wide, **kw)


def _staged(x, w, ids, qtype, n, top_k, rows, wide, experts=None, **kw):
    s, e, p = _align(ids, wide, w.shape[0] if experts is None else experts)
    return gguf_moe_mmq_staged(x, w, s, e, p, qtype, n, top_k, rows, wide, **kw)


class _Counts:
    """What one test compared, printed once at its end (the run's record)."""

    def __init__(self, name):
        self.name, self.compared, self.nonzero = name, 0, 0

    def add(self, ref):
        self.compared += 1
        self.nonzero += int(ref.count_nonzero() > 0)

    def done(self, case, at_least):
        print(
            f"{self.name}: {self.compared} comparisons, {self.nonzero} on non-empty outputs"
        )
        case.assertGreaterEqual(self.nonzero, at_least)


class TestGgufMoeMmqWideTypes(CustomTestCase):
    @torch.inference_mode()
    def test_equals_the_16_route_kernel(self):
        for qtype in WIDE_FULL:
            gen = torch.Generator(device="cuda").manual_seed(4100 + qtype)
            counts = _Counts(f"wide type {qtype}")
            for proj, w, k, n, top_k in _projections(qtype, gen):
                for tokens in TOKENS:
                    for label, ids in _route_cases(tokens, EXPERTS, gen).items():
                        x, pids, rows = _inputs(top_k, ids, k, gen)
                        ref = _mmq16(x, w, pids, qtype, n, top_k, rows)
                        for wide in GGUF_MOE_MMQ_WIDE_BLOCKS:
                            got = _wide(x, w, pids, qtype, n, top_k, rows, wide)
                            self.assertTrue(
                                _bits(got, ref),
                                f"type {qtype} {proj} T={tokens} {label} wide={wide}: max|d|="
                                f"{float((got.float() - ref.float()).abs().max()):.3e}",
                            )
                            counts.add(ref)
                del w
            counts.done(self, 60)

    @torch.inference_mode()
    def test_rows_off_the_tile_and_fp16(self):
        # 200 rows: the second tile of 128 rows ends after 72 (need_check); float16 activations
        counts = _Counts("wide, 200 rows and fp16")
        for qtype in WIDE_FULL:
            gen = torch.Generator(device="cuda").manual_seed(4200 + qtype)
            w = _rows(qtype, (8, 200), INTER, gen)
            for tokens in (65, 150):
                ids = _route_cases(tokens, 8, gen)["all active"]
                x, pids, rows = _inputs(1, ids, INTER, gen)
                ref = _mmq16(x, w, pids, qtype, 200, 1, rows)
                for wide in (16, 64):
                    got = _wide(x, w, pids, qtype, 200, 1, rows, wide)
                    self.assertTrue(
                        _bits(got, ref), f"type {qtype} T={tokens} wide={wide}"
                    )
                    counts.add(ref)
        gen = torch.Generator(device="cuda").manual_seed(4299)
        w = _rows(IQ3_KS, (8, 200), INTER, gen)
        ids = _route_cases(150, 8, gen)["86 % inactive"]
        x, pids, rows = _inputs(1, ids, INTER, gen, torch.float16)
        ref = _mmq16(x, w, pids, IQ3_KS, 200, 1, rows)
        self.assertTrue(_bits(_wide(x, w, pids, IQ3_KS, 200, 1, rows, 64), ref))
        counts.add(ref)
        counts.done(self, 25)

    @torch.inference_mode()
    def test_the_expert_range_of_a_group(self):
        # experts 10 .. 29 of 48 as one group's tensor: its routes' rows are the one-type call's,
        # the rows of the other routes keep the caller's bytes
        lo, hi = 10, 30
        counts = _Counts("wide, expert range")
        for qtype in (IQ2_S, IQ3_KS):
            gen = torch.Generator(device="cuda").manual_seed(4300 + qtype)
            w = _rows(qtype, (EXPERTS, 2 * INTER), HIDDEN, gen)
            group = w[lo:hi].contiguous()
            for tokens in (65, 150):
                ids = _route_cases(tokens, EXPERTS, gen)["all active"]
                x, pids, rows = _inputs(TOP_K, ids, HIDDEN, gen)
                ref = _mmq16(x, w, pids, qtype, 2 * INTER, TOP_K, rows)
                inside = ((pids >= lo) & (pids < hi)).reshape(-1)
                for wide in (32, 64):
                    out = torch.full_like(ref, 7.0)
                    got = _wide(
                        x,
                        group,
                        pids,
                        qtype,
                        2 * INTER,
                        TOP_K,
                        rows,
                        wide,
                        experts=EXPERTS,
                        expert_range=(lo, hi),
                        out=out,
                    )
                    self.assertIs(got, out)
                    self.assertTrue(_bits(got[inside], ref[inside]))
                    self.assertTrue(bool((got[~inside] == 7.0).all()))
                    counts.add(ref[inside])
        counts.done(self, 8)

    @torch.inference_mode()
    def test_graph_replay_on_new_routes(self):
        gen = torch.Generator(device="cuda").manual_seed(4400)
        w = _rows(IQ3_KS, (EXPERTS, 2 * INTER), HIDDEN, gen)
        tokens = 150
        cases = list(_route_cases(tokens, EXPERTS, gen).values())
        x = torch.randn(tokens, HIDDEN, generator=gen, device="cuda").bfloat16()
        ids = cases[0].clone()
        _wide(x, w, ids, IQ3_KS, 2 * INTER, TOP_K, tokens, 64)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = _wide(x, w, ids, IQ3_KS, 2 * INTER, TOP_K, tokens, 64)
        for new_ids in cases:
            x.copy_(
                torch.randn(tokens, HIDDEN, generator=gen, device="cuda").bfloat16()
            )
            ids.copy_(new_ids)
            graph.replay()
            ref = _mmq16(x, w, ids, IQ3_KS, 2 * INTER, TOP_K, tokens)
            active = (ids >= 0).reshape(-1)
            self.assertTrue(_bits(out[active], ref[active]))


class TestGgufMoeMmqStagedTypes(CustomTestCase):
    @torch.inference_mode()
    def test_equals_the_16_route_kernel(self):
        for qtype in STAGED_FULL:
            blocks = gguf_moe_mmq_staged_blocks(qtype)
            gen = torch.Generator(device="cuda").manual_seed(5100 + qtype)
            counts = _Counts(f"staged type {qtype}")
            for proj, w, k, n, top_k in _projections(qtype, gen):
                for tokens in TOKENS:
                    for label, ids in _route_cases(tokens, EXPERTS, gen).items():
                        x, pids, rows = _inputs(top_k, ids, k, gen)
                        ref = _mmq16(x, w, pids, qtype, n, top_k, rows)
                        for wide in blocks:
                            got = _staged(x, w, pids, qtype, n, top_k, rows, wide)
                            self.assertTrue(
                                _bits(got, ref),
                                f"type {qtype} {proj} T={tokens} {label} staged={wide}: max|d|="
                                f"{float((got.float() - ref.float()).abs().max()):.3e}",
                            )
                            counts.add(ref)
                            if qtype == IQ2_S:
                                # the template against IQ2_S's own kernel (and so the reference)
                                got = _staged(
                                    x,
                                    w,
                                    pids,
                                    qtype,
                                    n,
                                    top_k,
                                    rows,
                                    wide,
                                    generic=True,
                                )
                                self.assertTrue(
                                    _bits(got, ref),
                                    f"IQ2_S on the template {proj} T={tokens} {label} staged={wide}",
                                )
                                counts.add(ref)
                del w
            counts.done(self, 15 * len(blocks))

    @torch.inference_mode()
    def test_rows_off_the_tile_and_fp16(self):
        # 200 rows: the second tile ends after 72 rows; 9 QK_K blocks of an odd byte count a row
        # for most types (every staged row offset occurs); float16 activations
        counts = _Counts("staged, 200 rows and fp16")
        for qtype in STAGED_FULL:
            blocks = gguf_moe_mmq_staged_blocks(qtype)
            gen = torch.Generator(device="cuda").manual_seed(5200 + qtype)
            w = _rows(qtype, (8, 200), INTER, gen)
            for tokens in (65, 150):
                for label in ("all active", "86 % inactive"):
                    ids = _route_cases(tokens, 8, gen)[label]
                    x, pids, rows = _inputs(1, ids, INTER, gen)
                    ref = _mmq16(x, w, pids, qtype, 200, 1, rows)
                    for wide in blocks:
                        got = _staged(x, w, pids, qtype, 200, 1, rows, wide)
                        self.assertTrue(
                            _bits(got, ref),
                            f"type {qtype} T={tokens} {label} staged={wide}",
                        )
                        counts.add(ref)
        gen = torch.Generator(device="cuda").manual_seed(5299)
        w = _rows(IQ3_KS, (8, 200), INTER, gen)
        ids = _route_cases(150, 8, gen)["86 % inactive"]
        x, pids, rows = _inputs(1, ids, INTER, gen, torch.float16)
        ref = _mmq16(x, w, pids, IQ3_KS, 200, 1, rows)
        self.assertTrue(_bits(_staged(x, w, pids, IQ3_KS, 200, 1, rows, 64), ref))
        counts.add(ref)
        counts.done(self, 20)

    @torch.inference_mode()
    def test_compact_output_and_counted_input(self):
        # the compact prefill rows: gate/up writes one row per active route (sorted_rows), the down
        # projection reads those rows only and quantises them by a count read on the device
        counts = _Counts("staged, compact rows")
        for qtype in STAGED_FULL:
            gen = torch.Generator(device="cuda").manual_seed(5300 + qtype)
            wide = gguf_moe_mmq_staged_blocks(qtype)[-1]
            for proj, w, k, n, top_k in _projections(qtype, gen):
                for tokens in (65, 2048):
                    ids = _route_cases(tokens, EXPERTS, gen)["86 % inactive"]
                    x, pids, rows = _inputs(top_k, ids, k, gen)
                    ref = _mmq16(x, w, pids, qtype, n, top_k, rows)
                    active = pids.reshape(-1) >= 0
                    s, e, ntp = _align(pids, wide, EXPERTS)
                    _, sorted_rows, count = hc._compact_row_map(pids, s, ntp)
                    cold = int(count)
                    self.assertEqual(cold, int(active.sum()))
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
                        wide,
                        zero_init=False,
                        sorted_rows=sorted_rows,
                        out_rows=pids.numel(),
                    )
                    self.assertTrue(
                        _bits(got[:cold], ref[active]), f"type {qtype} {proj}"
                    )
                    counts.add(ref)
                    if top_k == 1:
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
                            wide,
                            zero_init=False,
                            row_count=count,
                        )
                        self.assertTrue(
                            _bits(got[:cold], ref[active]),
                            f"type {qtype} {proj} counted",
                        )
                        counts.add(ref)
                del w
        counts.done(self, 6 * len(STAGED_FULL))

    @torch.inference_mode()
    def test_the_expert_range_of_a_group(self):
        lo, hi = 10, 30
        counts = _Counts("staged, expert range")
        for qtype in (IQ2_S, IQ3_KS, IQ2_KT):
            gen = torch.Generator(device="cuda").manual_seed(5400 + qtype)
            w = _rows(qtype, (EXPERTS, 2 * INTER), HIDDEN, gen)
            group = w[lo:hi].contiguous()
            for tokens in (65, 150):
                ids = _route_cases(tokens, EXPERTS, gen)["all active"]
                x, pids, rows = _inputs(TOP_K, ids, HIDDEN, gen)
                ref = _mmq16(x, w, pids, qtype, 2 * INTER, TOP_K, rows)
                inside = ((pids >= lo) & (pids < hi)).reshape(-1)
                out = torch.full_like(ref, 7.0)
                got = _staged(
                    x,
                    group,
                    pids,
                    qtype,
                    2 * INTER,
                    TOP_K,
                    rows,
                    64,
                    experts=EXPERTS,
                    expert_range=(lo, hi),
                    out=out,
                )
                self.assertIs(got, out)
                self.assertTrue(_bits(got[inside], ref[inside]))
                self.assertTrue(bool((got[~inside] == 7.0).all()))
                counts.add(ref[inside])
        counts.done(self, 6)

    @torch.inference_mode()
    def test_graph_replay_with_the_count_on_the_device(self):
        # one captured compact call (row map, gate/up into compact rows, counted down projection)
        # replayed on new routes: nothing of it is read on the host
        qtype, wide, tokens = IQ3_KS, 64, 150
        gen = torch.Generator(device="cuda").manual_seed(5500)
        w13 = _rows(qtype, (EXPERTS, 2 * INTER), HIDDEN, gen)
        w2 = _rows(qtype, (EXPERTS, HIDDEN), INTER, gen)
        cases = list(_route_cases(tokens, EXPERTS, gen).values())
        x = torch.randn(tokens, HIDDEN, generator=gen, device="cuda").bfloat16()
        ids = cases[0].clone()
        bound = tokens * TOP_K

        def call():
            s, e, ntp = _align(ids, wide, EXPERTS)
            _, sorted_rows, count = hc._compact_row_map(ids, s, ntp)
            h = gguf_moe_mmq_staged(
                x,
                w13,
                s,
                e,
                ntp,
                qtype,
                2 * INTER,
                TOP_K,
                tokens,
                wide,
                zero_init=False,
                sorted_rows=sorted_rows,
                out_rows=bound,
            )
            a = h[:, :INTER].contiguous()
            y = gguf_moe_mmq_staged(
                a,
                w2,
                sorted_rows,
                e,
                ntp,
                qtype,
                HIDDEN,
                1,
                bound,
                wide,
                zero_init=False,
                row_count=count,
            )
            return h, y, count

        call()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            h, y, count = call()
        for new_ids in cases:
            x.copy_(
                torch.randn(tokens, HIDDEN, generator=gen, device="cuda").bfloat16()
            )
            ids.copy_(new_ids)
            graph.replay()
            active = (ids >= 0).reshape(-1)
            cold = int(count)
            self.assertEqual(cold, int(active.sum()))
            ref_h = _mmq16(x, w13, ids, qtype, 2 * INTER, TOP_K, tokens)
            self.assertTrue(_bits(h[:cold], ref_h[active]))
            ref_y = _mmq16(
                ref_h[:, :INTER].contiguous(),
                w2,
                ids.reshape(-1, 1).contiguous(),
                qtype,
                HIDDEN,
                1,
                bound,
            )
            self.assertTrue(_bits(y[:cold], ref_y[active]))

    def test_the_layer_tables(self):
        # one block size a layer: every type is built for both block sizes
        self.assertEqual(len(GGUF_MOE_MMQ_STAGED_TYPES), len(RECIPE_ORDER))
        self.assertEqual(set(GGUF_MOE_MMQ_STAGED_TYPES), set(GGUF_MOE_MMQ_WIDE_TYPES))
        self.assertEqual(set(GGUF_MOE_MMQ_STAGED_TYPES), set(RECIPE_ORDER))
        for qtype in GGUF_MOE_MMQ_STAGED_TYPES:
            self.assertEqual(gguf_moe_mmq_staged_blocks(qtype), (32, 64), qtype)
        self.assertLessEqual(hc.COLD_PATH_TYPES["wide"], set(GGUF_MOE_MMQ_WIDE_TYPES))
        self.assertLessEqual(
            hc.COLD_PATH_TYPES["staged"], set(GGUF_MOE_MMQ_STAGED_TYPES)
        )
        self.assertEqual(gguf_moe_mmq_staged_blocks(1), ())  # F16: not a type of it


class TestGgufMoeMmqEveryType(CustomTestCase):
    """Every type of the MoE MMQ kernel on the wide-block and the staged kernel, at a
    small expert shape: gate/up on 200 rows (a tile that ends after 72 rows) of three
    256-value steps, down on 256 rows of two steps; the dense layout, the compact output
    and the counted input (whose quantisation has a form of its own for the types whose
    product reads the activation sums)."""

    EXPERTS = 8
    # (name, rows N, values K, top-k of the op)
    PROJECTIONS = (("w13", 200, 768, TOP_K), ("w2", 256, 512, 1))

    @torch.inference_mode()
    def test_every_type_at_a_small_shape(self):
        for qtype in RECIPE_ORDER:
            gen = torch.Generator(device="cuda").manual_seed(6100 + qtype)
            compared = 0
            with self.subTest(type=qtype):
                for proj, n, k, top_k in self.PROJECTIONS:
                    w = _rows(qtype, (self.EXPERTS, n), k, gen)
                    for tokens in (65, 300):
                        for label, ids in _route_cases(
                            tokens, self.EXPERTS, gen
                        ).items():
                            msg = f"type {qtype} {proj} T={tokens} {label}"
                            x, pids, rows = _inputs(top_k, ids, k, gen)
                            ref = _mmq16(x, w, pids, qtype, n, top_k, rows)
                            self.assertTrue(bool(ref.isfinite().all()), msg)
                            got = _wide(x, w, pids, qtype, n, top_k, rows, 64)
                            self.assertTrue(_bits(got, ref), f"{msg} wide=64")
                            for wide in gguf_moe_mmq_staged_blocks(qtype):
                                got = _staged(x, w, pids, qtype, n, top_k, rows, wide)
                                self.assertTrue(_bits(got, ref), f"{msg} staged={wide}")
                                compared += 1
                                if label == "all active":
                                    continue
                                # the compact output, and (down) the counted input
                                active = pids.reshape(-1) >= 0
                                s, e, ntp = _align(pids, wide, self.EXPERTS)
                                _, sorted_rows, count = hc._compact_row_map(
                                    pids, s, ntp
                                )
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
                                    wide,
                                    zero_init=False,
                                    sorted_rows=sorted_rows,
                                    out_rows=pids.numel(),
                                )
                                self.assertTrue(
                                    _bits(got[:cold], ref[active]),
                                    f"{msg} staged={wide} compact output",
                                )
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
                                    wide,
                                    zero_init=False,
                                    row_count=count,
                                )
                                self.assertTrue(
                                    _bits(got[:cold], ref[active]),
                                    f"{msg} staged={wide} counted input",
                                )
                    del w
                print(f"mmq type {qtype}: {compared} staged cases equal", flush=True)


class TestColdMoePathsOfTheTypes(CustomTestCase):
    """cold_moe above the MMQ threshold, one cold type: the default against the dense layouts."""

    PATHS = {
        "16-route, dense": {
            "SGLANG_HOTCOLD_MMQ_STAGED": 0,
            "SGLANG_HOTCOLD_MMQ_WIDE": 0,
        },
        "wide, dense": {"SGLANG_HOTCOLD_MMQ_STAGED": 0},
        "staged, dense": {"SGLANG_HOTCOLD_PREFILL_COMPACT": 0},
        "staged, compact (default)": {},
    }

    @torch.inference_mode()
    def test_paths_are_bit_equal(self):
        counts = _Counts("cold_moe paths")
        for qtype in sorted(hc.COLD_PATH_TYPES["staged"] - {IQ2_S}):
            gen = torch.Generator(device="cuda").manual_seed(5600 + qtype)
            w13 = _rows(qtype, (EXPERTS, 2 * INTER), HIDDEN, gen)
            w2 = _rows(qtype, (EXPERTS, HIDDEN), INTER, gen)
            with _env():
                self.assertEqual(hc.select_mmq_staged(2048, qtype, qtype), 64)
            for tokens in (65, 2048):
                ids = _route_cases(tokens, EXPERTS, gen)["86 % inactive"]
                x = (
                    torch.randn(tokens, HIDDEN, generator=gen, device="cuda") * 0.02
                ).bfloat16()
                weights = torch.rand(tokens, TOP_K, generator=gen, device="cuda") + 0.05
                ref = None
                for name, kv in self.PATHS.items():
                    with _env(**kv):
                        out = hc.cold_moe(
                            x, w13, w2, weights, ids, qtype, qtype, 10.0, kernel="mmq"
                        )
                    if ref is None:
                        ref = out
                        continue
                    self.assertTrue(
                        _bits(out, ref), f"type {qtype} T={tokens}: {name} differs"
                    )
                    counts.add(ref)
            del w13, w2
        counts.done(self, 6 * (len(hc.COLD_PATH_TYPES["staged"]) - 1))


class TestStagedModuleBuiltAtLoad(CustomTestCase):
    """The staged module a layer builds at load (check_kernels) is the one its first
    prefill above the MMQ threshold calls: no module load in service, for IQ2_S's own
    kernel and for a type on the template."""

    @torch.inference_mode()
    def test_the_first_prefill_loads_no_module(self):
        from sglang.kernels.ops.moe import gguf_moe_mmq_staged as staged_op

        real = staged_op.load_jit
        for qtype in (IQ2_S, IQ3_KS):
            gen = torch.Generator(device="cuda").manual_seed(5700 + qtype)
            layer = hc.ColdGGUFExperts(
                num_cold=EXPERTS,
                hidden_size=HIDDEN,
                intermediate_size=INTER,
                w13_type=qtype,
                w2_type=qtype,
                swiglu_limit=10.0,
                layer_id=0,
            ).cuda()
            layer.w13_qweight.data.copy_(
                _rows(qtype, (EXPERTS, 2 * INTER), HIDDEN, gen)
            )
            layer.w2_qweight.data.copy_(_rows(qtype, (EXPERTS, HIDDEN), INTER, gen))
            loads = []

            def counting(*args, **kwargs):
                loads.append(args)
                return real(*args, **kwargs)

            with _env():
                self.assertEqual(hc.select_mmq_staged(150, qtype, qtype), 64)
                layer.check_kernels()
                ids = _route_cases(150, EXPERTS, gen)["86 % inactive"]
                x = (
                    torch.randn(150, HIDDEN, generator=gen, device="cuda") * 0.02
                ).bfloat16()
                weights = torch.rand(150, TOP_K, generator=gen, device="cuda") + 0.05
                with patch.object(staged_op, "load_jit", counting):
                    hc.cold_moe(
                        x,
                        layer.w13_qweight,
                        layer.w2_qweight,
                        weights,
                        ids,
                        qtype,
                        qtype,
                        10.0,
                    )
            self.assertEqual(loads, [], f"type {qtype}: staged module loaded again")
            self.assertIs(
                staged_op._jit_gguf_moe_mmq_staged_module(torch.bfloat16, qtype, 64),
                staged_op._jit_gguf_moe_mmq_staged_module(
                    torch.bfloat16, qtype, 64, False
                ),
            )
            del layer


if __name__ == "__main__":
    unittest.main()
