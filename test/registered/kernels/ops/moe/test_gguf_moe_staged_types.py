"""The wide-block MoE MMQ kernel for the cold types beyond IQ2_S, bit for bit.

* ``gguf_moe_mmq_wide`` (16 / 32 / 64 / 128 routes of one expert per CTA) against
  ``gguf_moe_mmq`` in blocks of 16 for every type of ``GGUF_MOE_MMQ_WIDE_TYPES``: the
  type's own tile loader and product per element, so the output must be equal.
* The expert range of a layer whose cold experts come in several types
  (``expert_range``): the rows of the routes inside the range equal the one-type call's,
  no other row of the caller's buffer is written.
* One captured call replayed on new routes.

Random packed rows with finite scales at DeepSeek-V4.1 expert shapes, 65, 150 and 2048
tokens; a small shape whose row count is not a multiple of 128.
"""

import unittest

import torch

from sglang.kernels.ops.moe.gguf_moe_mmq import gguf_moe_mmq, gguf_moe_mmq_row_bytes
from sglang.kernels.ops.moe.gguf_moe_mmq_wide import (
    GGUF_MOE_MMQ_WIDE_BLOCKS,
    GGUF_MOE_MMQ_WIDE_TYPES,
    gguf_moe_mmq_wide,
)
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=240, stage="nightly", runner_config="1-gpu-large")

HIDDEN, INTER, TOP_K, EXPERTS = 5120, 2304, 6, 48
IQ2_S, Q4_0, Q4_K, IQ3_K, IQ2_KT, IQ3_KS, IQ1_KT = 22, 2, 12, 138, 153, 156, 158
# where the scales sit: (offset in the row header, numpy-style dtype) or a half every
# `step` bytes of the blocks at the given offsets
ROW_SCALE = {IQ3_KS: torch.float16, IQ2_KT: torch.float32, IQ1_KT: torch.float32}
BLOCK_SCALES = {
    IQ2_S: (82, (0,)),
    IQ3_K: (110, (0,)),
    Q4_0: (18, (0,)),
    Q4_K: (144, (0, 2)),
}
TOKENS = (65, 150, 2048)


def _bits(a, b):
    """Equal as values and as bit patterns (so +0 against -0 and NaN count)."""
    return bool(torch.equal(a, b)) and bool(
        torch.equal(a.view(torch.int16), b.view(torch.int16))
    )


def _rows(qtype, shape, k, gen):
    """Random packed rows uint8 [*shape, row_bytes]: random bytes (every code, sub-block
    scale and sign occurs) with a finite scale of random size and sign in each scale field."""
    rb = gguf_moe_mmq_row_bytes(qtype, k)
    n = shape[0] * shape[1]
    raw = torch.randint(
        0, 256, (n, rb), dtype=torch.uint8, device="cuda", generator=gen
    )

    def scale(count):
        u = torch.rand(count, generator=gen, device="cuda")
        d = torch.exp(-9.2 + 2.3 * u)  # 1e-4 .. 1e-3
        return d * (
            1 - 2 * (torch.rand(count, generator=gen, device="cuda") < 0.5).float()
        )

    if qtype in ROW_SCALE:
        dtype = ROW_SCALE[qtype]
        size = torch.empty((), dtype=dtype).element_size()
        raw[:, :size] = scale(n).to(dtype).view(torch.uint8).view(n, size)
    else:
        step, offsets = BLOCK_SCALES[qtype]
        blocks = raw.view(n, rb // step, step)
        for o in offsets:
            blocks[:, :, o : o + 2] = (
                scale(n * (rb // step))
                .to(torch.float16)
                .view(torch.uint8)
                .view(n, rb // step, 2)
            )
    return raw.view(*shape, rb)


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
        for qtype in GGUF_MOE_MMQ_WIDE_TYPES:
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
        for qtype in GGUF_MOE_MMQ_WIDE_TYPES:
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


if __name__ == "__main__":
    unittest.main()
