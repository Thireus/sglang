"""The cold tier's kernels for ik_llama.cpp's nibble trellis types IQ4_NT (171) and IQ3_NT
(172): the vector kernels and the staged MMQ of a list of weight tensors that has one of
these types (gguf_moe_vec_nt_fused.cuh, gguf_moe_mmq_nt_staged.cuh), a list of one tensor
among them.

Each writes the rows of the kernels that serve one tensor, bit for bit: the vector kernels
(one route a CTA, and several) those of ``gguf_moe_a8_vec``, the staged MMQ (dense and
compact output, counted input) those of ``gguf_moe_mmq`` in blocks of 16. Those two are
compared with the dequantised weights in test_gguf_nt_kernels.py. A tensor of another type
in the list has its one-tensor rows too.

The rows are random valid rows (every code and block scale occurs) with the exact columns
of each expert, an expert without any, and an expert whose rows name different columns.
SGLANG_TEST_GGUF_NT_ROWS names a folder of served rows of a quantiser for the same
comparison (test_gguf_nt_kernels.py describes it).
"""

import glob
import math
import os
import unittest

import numpy as np
import torch

from sglang.kernels.ops.moe.gguf_moe_mmq import gguf_moe_mmq
from sglang.kernels.ops.moe.gguf_moe_mmq_staged import (
    GGUF_MOE_MMQ_STAGED_BLOCKS,
    GGUF_MOE_MMQ_STAGED_NT_TYPES,
    gguf_moe_mmq_staged,
    gguf_moe_mmq_staged_fused,
    gguf_moe_mmq_staged_fused_serves,
)
from sglang.kernels.ops.moe.gguf_moe_vec import gguf_moe_a8_vec
from sglang.kernels.ops.moe.gguf_moe_vec_fused import (
    GGUF_MOE_VEC_FUSED_NT_TYPES,
    gguf_moe_vec_fused,
    gguf_moe_vec_fused_serves,
    gguf_moe_vec_multi_fused,
)
from sglang.kernels.ops.moe.gguf_moe_vec_multi import GGUF_MOE_VEC_MULTI_ROUTES
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)
from sglang.srt.model_loader.gguf_ik import types as T
from sglang.srt.model_loader.gguf_ik.nt import with_exact_columns
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.ggml_quant_reference import nt_exact_trailer, random_rows
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=300, stage="nightly", runner_config="1-gpu-large")

IQ2_S, IQ2_KT, IQ3_KS, IQ1_KT, IQ4_NT, IQ3_NT = 22, 153, 156, 158, 171, 172
TYPES = (IQ4_NT, IQ3_NT)
HIDDEN, INTER, TOP_K = 5120, 2304, 6
# (values a row, rows an expert): the projections of a DeepSeek-V4 expert, rows off the
# 128-row tile, one step of 256 values, rows that start on 8 bytes
SHAPES = ((HIDDEN, 2 * INTER), (INTER, HIDDEN), (HIDDEN, 200), (256, 200), (768, 132))
LISTS = (
    (IQ3_NT, IQ2_S),
    (IQ3_NT, IQ3_KS, IQ2_S),
    (IQ2_S, IQ3_NT),
    (IQ3_NT, IQ2_KT, IQ1_KT),
    (IQ2_KT, IQ3_NT, IQ1_KT),
    (IQ3_KS, IQ4_NT),
)
ROWS = os.environ.get("SGLANG_TEST_GGUF_NT_ROWS")


def nt_rows(qtype, experts, n, k, rng):
    """Served rows uint8 [experts, n, row bytes]; the last expert has no exact column,
    the one before it rows of different columns."""
    t = T.by_id(qtype)
    out = with_exact_columns(t, t.name, random_rows(qtype, experts * n, k, rng))
    out = out.reshape(experts, n, -1)
    for e in range(experts - 1):
        vals = rng.standard_normal((4, n)).astype(np.float32) * 2e-2
        bits = (vals.view(np.uint32) >> 16).astype(np.uint16)
        bits[rng.random((4, n)) < 0.1] = 0
        bits[1, 0] = 0x8000  # a negative zero is no exact column
        out[e, :, -16:] = nt_exact_trailer(rng.choice(k, 4, replace=False), bits)
        if e == experts - 2:
            out[e, n // 3 :, -16:-8] = nt_exact_trailer(
                rng.choice(k, 4, replace=False), bits
            )[n // 3 :, :8]
    return torch.from_numpy(out).cuda()


def other_rows(qtype, experts, n, k, gen):
    """Random valid rows of a header-and-blocks type of the lists."""
    meta, block = {IQ2_S: (0, 82), IQ2_KT: (4, 68), IQ3_KS: (2, 102), IQ1_KT: (4, 56)}[
        qtype
    ]
    blocks = k // 256
    shape = (experts * n, meta + blocks * block)
    out = torch.randint(0, 256, shape, dtype=torch.uint8, device="cuda", generator=gen)

    def scales(count, lo, hi):
        u = torch.rand(count, generator=gen, device="cuda")
        return torch.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))

    if meta == 4:
        out[:, :4] = scales(shape[0], 1e-5, 1e-4).float().view(torch.uint8).view(-1, 4)
    elif meta == 2:
        out[:, :2] = scales(shape[0], 1e-4, 1e-3).half().view(torch.uint8).view(-1, 2)
    else:
        half = scales(shape[0] * blocks, 1e-4, 1e-3).half().view(torch.uint8)
        out.view(shape[0], blocks, block)[..., :2] = half.view(shape[0], blocks, 2)
    return out.view(experts, n, -1)


def rows_of(qtype, experts, n, k, gen, rng):
    if qtype in TYPES:
        return nt_rows(qtype, experts, n, k, rng)
    return other_rows(qtype, experts, n, k, gen)


def routes(tokens, experts, top_k, gen, inactive=0.25):
    keys = torch.rand(tokens, experts, generator=gen, device="cuda")
    ids = keys.argsort(dim=1)[:, :top_k].to(torch.int32)
    ids[torch.rand(tokens, top_k, generator=gen, device="cuda") < inactive] = -1
    return ids.contiguous()


def align(ids, block, experts):
    return moe_align_block_size(ids, block, experts, pad_expert_ids=True)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TestGGUFNibbleTrellisColdKernels(CustomTestCase):
    def setUp(self):
        self.gen = torch.Generator(device="cuda").manual_seed(1721)
        self.rng = np.random.default_rng(1721)

    def _equal(self, got, want, label):
        same = got.shape == want.shape and torch.equal(
            got.view(torch.uint8), want.view(torch.uint8)
        )
        self.assertTrue(same, label)
        self.compared += 1

    def _reference(self, x, tensors, types, ids, top_k, first):
        """The rows of the one-tensor kernels: the vector kernel's, and the 16-route
        MMQ's, each route from the tensor of its expert; the others are NaN."""
        n, tokens = tensors[0].shape[1], x.shape[0]
        vec = x.new_full((tokens * top_k, n), float("nan"))
        mmq = vec.clone()
        lo = first
        for w, t in zip(tensors, types):
            hi = lo + w.shape[0]
            local = torch.where((ids >= lo) & (ids < hi), ids - lo, -1)
            local = local.to(torch.int32).contiguous()
            mine = (local >= 0).view(-1, 1)
            y = gguf_moe_a8_vec(x, w, local, top_k, t, n, tokens)
            vec = torch.where(mine, y, vec)
            aligned = align(local, 16, w.shape[0])
            y = gguf_moe_mmq(x, w, *aligned, t, n, top_k, tokens, 16)
            mmq = torch.where(mine, y, mmq)
            lo = hi
        return vec, mmq

    @torch.inference_mode()
    def _check(self, tensors, types, k, tokens_list, dtype, label, first=0, every=True):
        """Every form of the list's kernels on the routes of all experts, and of an
        expert below the first tensor and one past the last. ``every``: at every block
        size the kernels are built for, else at the cold tier's (4 and 64 routes)."""
        n = tensors[0].shape[1]
        held = first + sum(w.shape[0] for w in tensors)
        experts = held + 1
        for tokens, top_k in tokens_list:
            top_k = min(top_k, experts)
            tag = f"{label} {dtype} T={tokens}"
            x = torch.randn(tokens, k, generator=self.gen, device="cuda").to(dtype)
            ids = routes(tokens, experts, top_k, self.gen)
            flat = ids.reshape(-1)
            vec, mmq = self._reference(x, tensors, types, ids, top_k, first)
            numel = tokens * top_k
            nan = lambda rows: x.new_full((rows, n), float("nan"))
            if numel <= 65535:
                want = torch.where((flat < 0).view(-1, 1), 0, vec)
                got = gguf_moe_vec_fused(
                    *(x, tensors, types, ids, top_k, n, tokens),
                    first_expert=first,
                    out=nan(numel),
                )
                self._equal(got, want, f"{tag} one route a CTA")
            for block in GGUF_MOE_VEC_MULTI_ROUTES if every else (4,):
                aligned = align(ids, block, experts)
                got = gguf_moe_vec_multi_fused(
                    *(x, tensors, types, *aligned, n, top_k, tokens, block),
                    first_expert=first,
                    out=nan(numel),
                )
                self._equal(got, vec, f"{tag} {block} routes a CTA")
                holes = aligned[0].clone()
                holes[:: 2 * block] = numel  # the first column of every second block
                gone = aligned[0][:: 2 * block]
                gone = gone[(gone >= 0) & (gone < numel)].long()
                want = vec.clone()
                want[gone] = float("nan")
                got = gguf_moe_vec_multi_fused(
                    *(x, tensors, types, holes, *aligned[1:], n, top_k, tokens, block),
                    first_expert=first,
                    out=nan(numel),
                )
                self._equal(got, want, f"{tag} {block} routes a CTA, holes")
            for wide in GGUF_MOE_MMQ_STAGED_BLOCKS if every else (64,):
                aligned = align(ids, wide, experts)
                args = (x, tensors, types, *aligned, n, top_k, tokens, wide)
                got = gguf_moe_mmq_staged_fused(
                    *args, first_expert=first, out=nan(numel)
                )
                self._equal(got, mmq, f"{tag} staged {wide}")
                if len(types) == 1:
                    got = gguf_moe_mmq_staged(
                        *(x, tensors[0], *aligned, types[0], n, top_k, tokens, wide),
                        expert_range=(first, held),
                        out=nan(numel),
                    )
                    self._equal(got, mmq, f"{tag} staged {wide}, one tensor")
                # a compact output: the active routes in reverse order
                active = (flat >= first) & (flat < held)
                order = torch.flip(active.nonzero().view(-1), (0,))
                if order.numel() == 0:
                    continue
                row_of = torch.full((numel + 1,), -1, dtype=torch.int32, device="cuda")
                row_of[order] = torch.arange(
                    order.numel(), dtype=torch.int32, device="cuda"
                )
                picked = row_of[aligned[0].clamp(0, numel).long()]
                got = gguf_moe_mmq_staged_fused(
                    *args,
                    sorted_rows=picked,
                    out_rows=order.numel(),
                    first_expert=first,
                    out=nan(order.numel()),
                )
                self._equal(got, mmq[order], f"{tag} staged {wide}, compact")
                # a counted input: one row a route, junk past the count
                buffer = x.new_full((numel, k), float("nan"))
                buffer[: order.numel()] = x[order // top_k]
                sorted_rows = torch.where(picked >= 0, picked, numel).to(torch.int32)
                count = torch.tensor([order.numel()], dtype=torch.int32, device="cuda")
                got = gguf_moe_mmq_staged_fused(
                    *(buffer, tensors, types, sorted_rows, *aligned[1:]),
                    *(n, 1, numel, wide),
                    row_count=count,
                    first_expert=first,
                    out=nan(numel),
                )
                want = nan(numel)
                want[: order.numel()] = mmq[order]
                self._equal(got, want, f"{tag} staged {wide}, counted")

    def test_tables(self):
        self.assertEqual(set(TYPES), set(GGUF_MOE_VEC_FUSED_NT_TYPES))
        self.assertEqual(set(TYPES), set(GGUF_MOE_MMQ_STAGED_NT_TYPES))
        for t in TYPES:
            self.assertTrue(gguf_moe_vec_fused_serves((t,)))
            self.assertTrue(gguf_moe_mmq_staged_fused_serves((t,), 64))
        for types in LISTS:
            self.assertTrue(gguf_moe_vec_fused_serves(types))
            self.assertTrue(gguf_moe_mmq_staged_fused_serves(types, 64))
        for types in ((IQ3_KS,), (IQ3_NT, 144), (IQ3_NT,) * 5):
            self.assertFalse(gguf_moe_vec_fused_serves(types))
            self.assertFalse(gguf_moe_mmq_staged_fused_serves(types, 64))

    def test_one_tensor(self):
        self.compared = 0
        for qtype in TYPES:
            for k, n in SHAPES:
                w = nt_rows(qtype, 5, n, k, self.rng)
                for dtype in (torch.bfloat16, torch.float32):
                    self._check(
                        *((w,), (qtype,), k),
                        ((1, 6), (6, 6), (54, 1), (9, 6), (150, 6)),
                        dtype,
                        f"{T.by_id(qtype).name} {k}x{n}",
                        first=1 if k == INTER else 0,
                        every=dtype == torch.bfloat16,
                    )
        print(f"one tensor: {self.compared} outputs, all equal")

    def test_lists_of_tensors(self):
        self.compared = 0
        for types in LISTS:
            for k, n in SHAPES[:2]:
                tensors = [rows_of(t, 3, n, k, self.gen, self.rng) for t in types]
                self._check(
                    *(tensors, types, k),
                    ((1, 6), (6, 6), (54, 1), (150, 6), (1024, 6)),
                    torch.bfloat16,
                    f"{types} {k}x{n}",
                    first=2 if n == HIDDEN else 0,
                    every=False,
                )
        print(f"lists of tensors: {self.compared} outputs, all equal")

    @unittest.skipUnless(ROWS, "SGLANG_TEST_GGUF_NT_ROWS names no folder")
    def test_rows_of_a_quantiser(self):
        self.compared = 0
        for tag, qtype in (("iq4_nt", IQ4_NT), ("iq3_nt", IQ3_NT)):
            for path in sorted(glob.glob(os.path.join(ROWS, f"*-{tag}.npz"))):
                served = np.load(path)["served"]
                t = T.by_id(qtype)
                k = next(
                    b * 256
                    for b in range(1, 257)
                    if T.served_row_size(t, b * 256) == served.shape[1]
                )
                n = served.shape[0] // 2
                w = torch.from_numpy(served[: 2 * n]).cuda().view(2, n, -1).contiguous()
                if n * w.shape[2] % 16:
                    continue
                self._check(
                    *((w,), (qtype,), k),
                    ((6, 2), (54, 1), (300, 2)),
                    torch.bfloat16,
                    os.path.basename(path),
                )
        print(f"rows of a quantiser: {self.compared} outputs, all equal")
        self.assertGreater(self.compared, 0)


if __name__ == "__main__":
    unittest.main()
