"""The matmul kernels of ik_llama.cpp's nibble trellis types IQ4_NT (171) and IQ3_NT (172).

A row of these types is not a header and whole blocks: the block scales sit in the row
header, a code word is decoded with the word before it, and the loader appends the exact
columns of the row (gguf_ik/nt.py). The kernels are the vector kernel of an all-GGUF MoE layer
(``gguf_moe_a8_vec``), the dense vector kernel (``gguf_vec_rows_matmul``), the kernel of several
routes a CTA (``gguf_moe_vec_multi``), the batched tensor-core kernel of an MoE layer
(``gguf_moe_mmq``) and its dense form with plain tiling and stream-k (``gguf_mmq_matmul``).

Every kernel is compared with the product of the dequantise kernel's weights (the decoded
values plus the exact columns, test_gguf_dequantize.py) and the activations as the kernels
round them, within the fp32 rounding of the scales, products and sums, and in bf16 with
dequantise-then-multiply within the activation rounding. Where a kernel repeats another one's
sums the two are compared bit for bit: the dense vector kernel with one warp a row and the
kernel of several routes against the vector kernel, the dense batched kernel with plain
tiling against the MoE one.

The rows are random valid rows (every code and block scale occurs) with exact columns of the
size of the weights, some rows without a value, one matrix without any; a matrix whose rows
name different columns (a merged layer); and rows cut along K, whose header carries the
symbols before the cut. SGLANG_TEST_GGUF_NT_ROWS names a folder of served rows of a quantiser
(``*-iq4_nt.npz`` / ``*-iq3_nt.npz`` with a ``served`` array) for the same comparison.
"""

import glob
import os
import unittest

import numpy as np
import torch

from sglang.kernels.ops.moe.gguf_moe_mmq import (
    GGUF_MMQ_DENSE_TILES,
    GGUF_MOE_MMQ_BLOCKS,
    GGUF_MOE_MMQ_NT_TYPES,
    gguf_mmq_matmul,
    gguf_mmq_matmul_serves,
    gguf_moe_mmq,
    gguf_moe_mmq_row_bytes,
)
from sglang.kernels.ops.moe.gguf_moe_vec import (
    GGUF_MOE_VEC_NT_TYPES,
    gguf_a8_vec_matmul,
    gguf_a8_vec_matmul_serves,
    gguf_moe_a8_vec,
    gguf_moe_vec_columns,
    gguf_moe_vec_nt_row_bytes,
    gguf_moe_vec_whole_rows,
    gguf_vec_rows_matmul,
)
from sglang.kernels.ops.moe.gguf_moe_vec_multi import (
    GGUF_MOE_VEC_MULTI_NT_TYPES,
    GGUF_MOE_VEC_MULTI_ROUTES,
    gguf_moe_vec_multi,
)
from sglang.kernels.ops.quantization.gguf_dequantize import (
    gguf_dequantize,
    gguf_dequantize_matmul,
)
from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)
from sglang.srt.model_loader.gguf_ik import types as T
from sglang.srt.model_loader.gguf_ik.nt import with_exact_columns
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.ggml_quant_reference import nt_exact_trailer, random_rows
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=300, stage="nightly", runner_config="1-gpu-large")

TYPES = (171, 172)
HIDDEN, INTER = 5120, 2304
EXPERTS, TOP_K = 4, 3
NMSE_BOUND = 5e-4  # the activation rounding (ik test-backend-ops MUL_MAT_ID)
MAX_ERR_BOUND = 2e-2  # x max|ref|
FLOAT_BOUND = 1e-6  # x sum of |terms|: fp32 rounding of the scales, products and sums
ROWS = os.environ.get("SGLANG_TEST_GGUF_NT_ROWS")


def name_of(qtype):
    return T.by_id(qtype).name


def exact_trailer(k, rows, rng, columns=None, scale=2e-2):
    """The 16 bytes a row of one matrix: four columns (random ones unless given) and
    bf16 values of the size of a weight; a tenth of the rows has no value for a
    column, and one value is a negative zero."""
    if columns is None:
        columns = rng.choice(k, 4, replace=False)
    vals = rng.standard_normal((4, rows)).astype(np.float32) * scale
    bits = (vals.view(np.uint32) >> 16).astype(np.uint16)
    bits[rng.random((4, rows)) < 0.1] = 0
    bits[1, 0] = 0x8000
    return nt_exact_trailer(np.asarray(columns), bits)


def served_rows(qtype, shape, k, rng, exact=True):
    """Random valid served rows uint8 [*shape, row bytes] on the GPU, as the loader
    serves them: the bytes before the codes zero, and the exact columns of each matrix
    (the last dimension of ``shape`` is its rows); ``exact`` False: none."""
    t = T.by_id(qtype)
    rows = shape[-1]
    mats = int(np.prod(shape[:-1])) if len(shape) > 1 else 1
    served = with_exact_columns(t, t.name, random_rows(qtype, mats * rows, k, rng))
    if exact:
        for m in range(mats):
            part = served[m * rows : (m + 1) * rows]
            part[:, -16:] = exact_trailer(k, rows, rng)
    assert served.shape[1] == gguf_moe_vec_nt_row_bytes(qtype, k)
    return torch.from_numpy(served).view(*shape, -1).cuda()


def cut_rows(qtype, served, k, first):
    """The rows of ``served`` (numpy uint8 [n, row bytes] of k values, no exact
    columns) from block ``first`` on, as rows of their own: the scales and the codes
    of those blocks, and in the last bytes of the header the symbols before the cut."""
    code = GGUF_MOE_VEC_NT_TYPES[qtype]
    blocks = k // 128
    hdr = (4 + blocks + 2 + 3) // 4 * 4
    rest = blocks - first
    hdr2 = (4 + rest + 2 + 3) // 4 * 4
    out = np.zeros((served.shape[0], hdr2 + rest * code + 16), np.uint8)
    out[:, :4] = served[:, :4]
    out[:, 4 : 4 + rest] = served[:, 4 + first : 4 + blocks]
    codes = served[:, hdr : hdr + blocks * code]
    if qtype == 171:
        out[:, hdr2 : hdr2 + 64 * rest] = codes[:, 64 * first :]
        # the three symbols before the cut: the last three nibbles
        out[:, hdr2 - 2 : hdr2] = codes[:, 64 * first - 2 : 64 * first]
    else:
        low, high = codes[:, : 32 * blocks], codes[:, 32 * blocks :]
        out[:, hdr2 : hdr2 + 32 * rest] = low[:, 32 * first :]
        out[:, hdr2 + 32 * rest : hdr2 + 48 * rest] = high[:, 16 * first :]
        # the four symbols before the cut: their low bits, then their high bits
        out[:, hdr2 - 1] = low[:, 32 * first - 1]
        even = high[:, 16 * (first - 1) + 7] >> 6
        odd = high[:, 16 * (first - 1) + 15] >> 6
        out[:, hdr2 - 2] = even | (odd << 2)
    return out


def dequant(w, qtype, dtype=torch.float32):
    """The dequantise kernel's weights for served rows [..., N, row bytes]."""
    rows = w.reshape(-1, w.shape[-1]).contiguous()
    return gguf_dequantize(rows, qtype, dtype).view(*w.shape[:-1], -1)


def q8_1(x):
    """The activations as the kernels round them: a 32 values d = amax / 127 in fp32,
    q = roundf(x / d), and the products use half(d). float64 [T, K]."""
    t, k = x.shape
    xf = x.float().view(t, k // 32, 32)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    d = amax / torch.full_like(amax, 127.0)
    ratio = (xf / d).double()
    q = torch.sign(ratio) * torch.floor(ratio.abs() + 0.5)
    q = torch.where(amax > 0, q, torch.zeros_like(q))
    return (q * d.to(torch.float16).double()).view(t, k)


def routes(tokens, experts, top_k, gen, inactive=0.25):
    keys = torch.rand(tokens, experts, generator=gen, device="cuda")
    ids = keys.argsort(dim=1)[:, :top_k].to(torch.int32)
    if inactive > 0:
        ids[torch.rand(tokens, top_k, generator=gen, device="cuda") < inactive] = -1
    return ids.contiguous()


def reference(x, weights, ids, top_k):
    """float64 [routes, N]: x[route // top_k] @ W[expert].T, 0 for a negative route."""
    flat = ids.reshape(-1)
    out = torch.zeros(
        flat.numel(), weights.shape[1], dtype=torch.float64, device="cuda"
    )
    for e in flat[flat >= 0].unique().tolist():
        r = (flat == e).nonzero().squeeze(1)
        out[r] = x[r // top_k].double() @ weights[e].double().T
    return out


def vec(x, w, ids, qtype, top_k):
    return gguf_moe_a8_vec(x, w, ids, top_k, qtype, w.shape[1], x.shape[0])


def mmq(x, w, ids, qtype, top_k, block=16):
    sorted_ids, expert_ids, post_padded = moe_align_block_size(
        ids, block, w.shape[0], pad_expert_ids=True
    )
    return gguf_moe_mmq(
        x,
        w,
        sorted_ids,
        expert_ids,
        post_padded,
        qtype,
        w.shape[1],
        top_k,
        x.shape[0],
        block,
    )


def dense(x, w, ids, qtype, top_k):
    """The dense batched kernel on the routes of each expert."""
    flat = ids.reshape(-1)
    out = torch.zeros(flat.numel(), w.shape[1], dtype=x.dtype, device=x.device)
    for e in flat[flat >= 0].unique().tolist():
        r = (flat == e).nonzero().squeeze(1)
        out[r] = gguf_mmq_matmul(x[r // top_k], w[e], qtype)
    return out


def dense_vec(x, w, ids, qtype, top_k):
    """The dense vector kernel on the routes of each expert."""
    flat = ids.reshape(-1)
    out = torch.zeros(flat.numel(), w.shape[1], dtype=x.dtype, device=x.device)
    for e in flat[flat >= 0].unique().tolist():
        r = (flat == e).nonzero().squeeze(1)
        out[r] = gguf_a8_vec_matmul(x[r // top_k], w[e], qtype)
    return out


KERNELS = (("vec", vec), ("mmq", mmq), ("dense", dense), ("dense vec", dense_vec))


def nmse(y, ref):
    y, ref = y.double(), ref.double()
    return float(((y - ref) ** 2).sum() / (ref**2).sum().clamp_min(1e-300))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TestGGUFNibbleTrellisKernels(CustomTestCase):
    def _check(self, qtype, w, k, tokens_list, gen, label, kernels=KERNELS):
        """Real-valued activations through the kernels of served experts ``w``."""
        weights = dequant(w, qtype)
        weights16 = dequant(w, qtype, torch.bfloat16)
        n, top_k = w.shape[1], min(TOP_K, w.shape[0])
        worst = {"float": 0.0, "nmse": 0.0}
        for tokens in tokens_list:
            x = torch.randn(tokens, k, generator=gen, device="cuda").bfloat16()
            ids = routes(tokens, w.shape[0], top_k, gen)
            xq = q8_1(x)
            ref = reference(xq, weights, ids, top_k)
            terms = reference(xq.abs(), weights.abs(), ids, top_k)
            flat = ids.reshape(-1)
            plain = torch.zeros(flat.numel(), n, dtype=torch.bfloat16, device="cuda")
            for e in flat[flat >= 0].unique().tolist():
                r = (flat == e).nonzero().squeeze(1)
                plain[r] = x[r // top_k] @ weights16[e].T
            for name, fn in kernels:
                tag = f"{label} {name} T={tokens}"
                y32 = fn(x.float(), w, ids, qtype, top_k)
                ratio = float(
                    ((y32.double() - ref).abs() / terms.clamp_min(1e-30)).max()
                )
                self.assertLessEqual(ratio, FLOAT_BOUND, tag)
                y16 = fn(x, w, ids, qtype, top_k)
                if y16.numel() >= 4096:
                    err = nmse(y16, plain)
                    self.assertLessEqual(err, NMSE_BOUND, tag)
                    self.assertLessEqual(
                        float((y16.double() - plain.double()).abs().max()),
                        MAX_ERR_BOUND * float(plain.double().abs().max()),
                        tag,
                    )
                    worst["nmse"] = max(worst["nmse"], err)
                self.assertEqual(int(y16[flat < 0].count_nonzero()), 0, tag)
                self.assertEqual(int(y32[flat < 0].count_nonzero()), 0, tag)
                worst["float"] = max(worst["float"], ratio)
        print(
            f"{label}: fp32 max |y - ref| / sum|terms| {worst['float']:.2e}, "
            f"bf16 nmse vs dequantise-then-multiply {worst['nmse']:.2e}"
        )

    def test_row_tables(self):
        """The ops' row sizes are the loader's, and a row width is found again from its
        bytes; rows off a 256 step are not the kernels'."""
        for qtype in TYPES:
            t = T.by_id(qtype)
            self.assertIn(qtype, GGUF_MOE_VEC_NT_TYPES)
            self.assertIn(qtype, GGUF_MOE_MMQ_NT_TYPES)
            self.assertIn(qtype, GGUF_MOE_VEC_MULTI_NT_TYPES)
            self.assertEqual(GGUF_MOE_VEC_NT_TYPES[qtype], T.NT_TYPES[t.name])
            for blocks in range(1, 600):
                k = 128 * blocks
                rb = T.served_row_size(t, k)
                self.assertEqual(gguf_moe_vec_nt_row_bytes(qtype, k), rb)
                self.assertEqual(rb % 4, 0)
                whole = blocks % 2 == 0
                self.assertEqual(gguf_moe_vec_columns(rb, qtype), k if whole else 0)
                self.assertEqual(gguf_moe_vec_whole_rows(rb, qtype), whole)
                self.assertFalse(gguf_moe_vec_whole_rows(rb + 4, qtype))
                if whole:
                    self.assertEqual(gguf_moe_mmq_row_bytes(qtype, k), rb)

    @torch.inference_mode()
    def test_kernels_match_dequantise_then_multiply(self):
        """Every kernel on one block and one row, on a height off the 128-row tile and
        on the two projections of a DeepSeek-V4 expert; the last expert of each shape
        has no exact column."""
        gen = torch.Generator(device="cuda").manual_seed(171)
        rng = np.random.default_rng(171)
        shapes = ((256, 1), (256, 200), (HIDDEN, 2 * INTER), (INTER, HIDDEN))
        for qtype in TYPES:
            for k, n in shapes:
                w = served_rows(qtype, (EXPERTS, n), k, rng)
                w[-1, :, -16:] = 0
                tokens = (1, 6, 18, 54, 300) if n > 1 else (1, 6, 54, 2048)
                self._check(qtype, w, k, tokens, gen, f"{name_of(qtype)} {k}x{n}")
                del w

    @torch.inference_mode()
    def test_dense_vector_kernel(self):
        """With one warp a row the dense vector kernel writes the MoE vector kernel's
        bits at every batch size and pass; with several warps a row the same products
        are summed in another order."""
        gen = torch.Generator(device="cuda").manual_seed(172)
        rng = np.random.default_rng(172)
        for qtype in TYPES:
            for n, k in ((200, HIDDEN), (96, INTER), (3, 256)):
                w = served_rows(qtype, (n,), k, rng)
                weights = dequant(w, qtype).double()
                for tokens in (1, 2, 5, 8, 9, 16, 17, 33):
                    x = torch.randn(tokens, k, generator=gen, device="cuda").bfloat16()
                    label = f"{name_of(qtype)} {k}x{n} T={tokens}"
                    self.assertTrue(gguf_a8_vec_matmul_serves(x, w, qtype), label)
                    ids = torch.zeros(tokens, 1, dtype=torch.int32, device="cuda")
                    moe = vec(x, w[None], ids, qtype, 1)
                    for per_pass in (1, 3, 8, 16):
                        for per_block in (1, 8):
                            y = gguf_vec_rows_matmul(
                                x, w, qtype, per_pass, per_block, 1
                            )
                            self.assertTrue(
                                torch.equal(y, moe), f"{label} {per_pass} {per_block}"
                            )
                    xq = q8_1(x)
                    ref = xq @ weights.T
                    terms = (xq.abs() @ weights.abs().T).clamp_min(1e-30)
                    for warps in (0, 2, 8):
                        y = gguf_vec_rows_matmul(x.float(), w, qtype, 8, 1, warps)
                        err = float(((y.double() - ref).abs() / terms).max())
                        self.assertLessEqual(err, FLOAT_BOUND, f"{label} warps={warps}")

    @torch.inference_mode()
    def test_several_routes_a_block(self):
        """The kernel of several routes a CTA writes the vector kernel's bits: blocks
        of 2, 4 and 8 routes, with and without the code built per route count, blocks
        with a hole, the two projections."""
        gen = torch.Generator(device="cuda").manual_seed(173)
        rng = np.random.default_rng(173)
        experts, top_k = 6, 3
        for qtype in TYPES:
            for k, n, op_top_k in ((HIDDEN, 2 * INTER, top_k), (INTER, HIDDEN, 1)):
                w = served_rows(qtype, (experts, n), k, rng)
                for tokens in (1, 6, 54):
                    ids = routes(tokens, experts, top_k, gen)
                    rows = tokens if op_top_k > 1 else tokens * top_k
                    pids = ids if op_top_k > 1 else ids.reshape(-1, 1).contiguous()
                    x = torch.randn(rows, k, generator=gen, device="cuda").bfloat16()
                    ref = gguf_moe_a8_vec(x, w, pids, op_top_k, qtype, n, rows)
                    for block in GGUF_MOE_VEC_MULTI_ROUTES:
                        sorted_ids, expert_ids, ntp = moe_align_block_size(
                            pids, block, experts, pad_expert_ids=True
                        )
                        # the first route of every other block becomes padding
                        holes = sorted_ids.clone()
                        holes[:: 2 * block] = pids.numel()
                        for prefix in (True, False):
                            got = gguf_moe_vec_multi(
                                x,
                                w,
                                sorted_ids,
                                expert_ids,
                                ntp,
                                qtype,
                                n,
                                op_top_k,
                                rows,
                                block,
                                prefix=prefix,
                            )
                            label = (
                                f"{name_of(qtype)} {k}x{n} T={tokens} {block} {prefix}"
                            )
                            self.assertTrue(torch.equal(got, ref), label)
                        # a hole leaves its route unwritten: the others keep their bits
                        got = gguf_moe_vec_multi(
                            x,
                            w,
                            holes,
                            expert_ids,
                            ntp,
                            qtype,
                            n,
                            op_top_k,
                            rows,
                            block,
                        )
                        kept = torch.ones(pids.numel(), dtype=torch.bool, device="cuda")
                        dropped = sorted_ids[:: 2 * block]
                        kept[dropped[dropped < pids.numel()].long()] = False
                        self.assertTrue(torch.equal(got[kept], ref[kept]), label)
                        self.assertEqual(int(got[~kept].count_nonzero()), 0, label)
                del w

    @torch.inference_mode()
    def test_moe_batched_kernel_blocks(self):
        """The MoE batched kernel at both block sizes gives one result, and a tile
        whose rows name different exact columns the same values as tiles of one set."""
        gen = torch.Generator(device="cuda").manual_seed(174)
        rng = np.random.default_rng(174)
        for qtype in TYPES:
            k, n = INTER, 328
            w = served_rows(qtype, (EXPERTS, n), k, rng)
            x = torch.randn(300, k, generator=gen, device="cuda").bfloat16()
            ids = routes(300, EXPERTS, TOP_K, gen)
            outs = [mmq(x, w, ids, qtype, TOP_K, b) for b in GGUF_MOE_MMQ_BLOCKS]
            self.assertTrue(torch.equal(outs[0], outs[1]), name_of(qtype))
            # rows 0 and 130 of every expert take the columns of another matrix: the
            # other rows of their tiles then read their own columns, with the same result
            other = torch.from_numpy(exact_trailer(k, 1, rng)).cuda()
            mixed = w.clone()
            mixed[:, 0, -16:] = other
            mixed[:, 130, -16:] = other
            got = mmq(x, mixed, ids, qtype, TOP_K)
            keep = torch.ones(n, dtype=torch.bool, device="cuda")
            keep[0] = keep[130] = False
            self.assertTrue(torch.equal(got[:, keep], outs[0][:, keep]), name_of(qtype))
            self._check(
                qtype,
                mixed,
                k,
                (65, 300),
                gen,
                f"{name_of(qtype)} mixed columns",
                (("mmq", mmq), ("dense", dense)),
            )

    @torch.inference_mode()
    def test_dense_batched_kernel(self):
        """Plain tiling: the bits of the MoE batched kernel with the matrix as the one
        expert of every row, at every build, on row counts on and off the builds and
        heights on and off the 128-row tile. Stream-k: the same bits with one range,
        and with ranges whose borders cut tiles every element within the fp32 rounding
        of the additions that join the parts."""
        gen = torch.Generator(device="cuda").manual_seed(175)
        rng = np.random.default_rng(175)
        counts = (1, 15, 16, 17, 33, 64, 127, 128, 129, 300)
        for qtype in TYPES:
            worst = 0.0
            for n in (384, 200, 1):
                w = served_rows(qtype, (n,), HIDDEN, rng)
                weights = dequant(w, qtype).double().abs()
                x = torch.randn(counts[-1], HIDDEN, generator=gen, device="cuda")
                x = x.bfloat16()
                for tokens in counts:
                    xt = x[:tokens].contiguous()
                    self.assertTrue(gguf_mmq_matmul_serves(xt, w, qtype))
                    ids = torch.zeros(tokens, 1, dtype=torch.int32, device="cuda")
                    want = mmq(xt, w[None], ids, qtype, 1)
                    want32 = mmq(xt.float(), w[None], ids, qtype, 1).double()
                    terms = (q8_1(xt).abs() @ weights.T).clamp_min(1e-30)
                    for tile in GGUF_MMQ_DENSE_TILES:
                        label = f"{name_of(qtype)} N={n} T={tokens} tile={tile}"
                        for ranges in (0, 1):
                            y = gguf_mmq_matmul(xt, w, qtype, tile, ranges)
                            self.assertTrue(torch.equal(y, want), f"{label} {ranges}")
                        for ranges in (2, 7, 188, 5000):
                            y = gguf_mmq_matmul(xt.float(), w, qtype, tile, ranges)
                            err = float(((y.double() - want32).abs() / terms).max())
                            self.assertLessEqual(
                                err, FLOAT_BOUND, f"{label} ranges={ranges}"
                            )
                            worst = max(worst, err)
                            y = gguf_mmq_matmul(xt, w, qtype, tile, ranges)
                            self.assertLessEqual(nmse(y, want), 1e-6, label)
                    y = gguf_mmq_matmul(xt, w, qtype)
                    self.assertLessEqual(nmse(y, want), 1e-6)
            print(
                f"{name_of(qtype)}: stream-k max |y - plain| / sum|terms| {worst:.2e}"
            )

    @torch.inference_mode()
    def test_rows_cut_along_k(self):
        """A row cut at a block border is a row again when its header carries the
        symbols before the cut: every kernel then gives the columns after the cut the
        weights they have in the whole row. Cut at a whole pass of the vector kernel and
        with the activations before the cut zero, the bits are the whole row's."""
        gen = torch.Generator(device="cuda").manual_seed(176)
        rng = np.random.default_rng(176)
        k, n = 4096, 200
        for qtype in TYPES:
            t = T.by_id(qtype)
            whole = with_exact_columns(t, t.name, random_rows(qtype, n, k, rng))
            weights = dequant(torch.from_numpy(whole).cuda(), qtype)
            for first in (2, 8, 14):
                rest = k - 128 * first
                part = torch.from_numpy(cut_rows(qtype, whole, k, first)).cuda()
                self.assertEqual(gguf_moe_vec_columns(part.shape[1], qtype), rest)
                sub = weights[:, 128 * first :].contiguous()
                for tokens in (3, 70):
                    x = torch.randn(tokens, rest, generator=gen, device="cuda")
                    ids = torch.zeros(tokens, 1, dtype=torch.int32, device="cuda")
                    xq = q8_1(x)
                    ref = xq @ sub.double().T
                    terms = (xq.abs() @ sub.double().abs().T).clamp_min(1e-30)
                    label = f"{name_of(qtype)} cut at block {first} T={tokens}"
                    for name, fn in KERNELS:
                        y = fn(x, part[None], ids, qtype, 1)
                        err = float(((y.double() - ref).abs() / terms).max())
                        self.assertLessEqual(err, FLOAT_BOUND, f"{label} {name}")
                    if first == 8:
                        full = torch.zeros(tokens, k, device="cuda")
                        full[:, 128 * first :] = x
                        w = torch.from_numpy(whole).cuda()
                        for name, fn in (("vec", vec), ("mmq", mmq)):
                            self.assertTrue(
                                torch.equal(
                                    fn(x, part[None], ids, qtype, 1),
                                    fn(full, w[None], ids, qtype, 1),
                                ),
                                f"{label} {name}",
                            )

    @torch.inference_mode()
    def test_layer_dispatch(self):
        """The GGUF layer: a dense matrix on the vector kernel up to the type's row limit
        and on the batched kernel above it, an all-GGUF MoE layer on the vector kernel
        up to 64 tokens and on the batched kernel above; dequantise-and-multiply with
        the switch at none and for a width off the 256 step."""
        from sglang.srt.layers.quantization import gguf as layer

        gen = torch.Generator(device="cuda").manual_seed(178)
        rng = np.random.default_rng(178)
        for qtype in TYPES:
            name = name_of(qtype)
            self.assertIn(qtype, T.GGUF_ONLY_NATIVE_IDS)
            self.assertIn(qtype, layer.native_vec_types())
            self.assertIn(qtype, layer.native_mmq_types())
            self.assertIn(qtype, layer.native_dense_mmq_types())
            w = served_rows(qtype, (2048,), HIDDEN, rng)
            limit = layer.native_vec_max_rows(qtype, 2048, HIDDEN)
            x = torch.randn(limit + 1, HIDDEN, generator=gen, device="cuda").bfloat16()
            at, above = x[:limit].contiguous(), x
            self.assertEqual(layer.native_dense_route(at, w, qtype), "vec")
            self.assertEqual(layer.native_dense_route(above, w, qtype), "mmq")
            self.assertTrue(
                torch.equal(
                    layer.fused_mul_mat_gguf(at, w, qtype),
                    gguf_a8_vec_matmul(at, w, qtype),
                )
            )
            self.assertTrue(
                torch.equal(
                    layer.fused_mul_mat_gguf(above, w, qtype),
                    gguf_mmq_matmul(above, w, qtype),
                )
            )
            self.assertTrue(layer.native_kernels_cover(w, qtype))
            with envs.SGLANG_GGUF_NATIVE_TYPES.override("none"):
                self.assertNotIn(qtype, layer.native_vec_types())
                for rows in (at, above):
                    self.assertIsNone(layer.native_dense_route(rows, w, qtype))
                    self.assertTrue(
                        torch.equal(
                            layer.fused_mul_mat_gguf(rows, w, qtype),
                            gguf_dequantize_matmul(rows, w, qtype),
                        )
                    )
            # 11 blocks: no kernel takes the rows, the layer dequantises
            odd = served_rows(qtype, (64,), 1408, rng)
            xo = torch.randn(3, 1408, generator=gen, device="cuda").bfloat16()
            self.assertIsNone(layer.native_dense_route(xo, odd, qtype))
            self.assertTrue(
                torch.equal(
                    layer.fused_mul_mat_gguf(xo, odd, qtype),
                    gguf_dequantize_matmul(xo, odd, qtype),
                )
            )
            # an all-GGUF MoE layer: hidden 512, intermediate 256, 8 experts, top-2
            hidden, inter, experts, top_k = 512, 256, 8, 2
            w13 = served_rows(qtype, (experts, 2 * inter), hidden, rng)
            w2 = served_rows(qtype, (experts, hidden), inter, rng)
            for tokens in (9, layer.MOE_MMQ_MIN_TOKENS, 100):
                x = torch.randn(tokens, hidden, generator=gen, device="cuda").bfloat16()
                ids = routes(tokens, experts, top_k, gen).long()
                weights = torch.rand(
                    tokens, top_k, generator=gen, device="cuda"
                ).bfloat16()
                args = (x, w13, w2, weights, ids, qtype, qtype, "silu")
                native = layer.fused_moe_gguf(*args)
                with envs.SGLANG_GGUF_NATIVE_TYPES.override("none"):
                    fallback = layer.fused_moe_gguf(*args)
                err = nmse(native, fallback)
                print(
                    f"layer {name} MoE T={tokens}: nmse(kernels, dequantise) {err:.2e}"
                )
                self.assertLessEqual(err, 4 * NMSE_BOUND)
                self.assertFalse(torch.equal(native, fallback))
                # the kernels' own composition, bit for bit: the vector kernel's bits
                # from the vector kernels, the 16-route kernel's from the batched ones
                served = layer.moe_native_kernels(w13, w2, qtype, qtype, tokens * top_k)
                kernel, _ = layer.select_moe_kernel(
                    layer.moe_kernel_mode(),
                    tokens,
                    top_k,
                    experts,
                    qtype,
                    qtype,
                    *served,
                    *layer.moe_fast_kernels(w13, w2, qtype, qtype, *served),
                )
                self.assertIn(kernel, ("vec", "vecm", "mmq", "wide", "staged"), name)
                project = vec if kernel in ("vec", "vecm") else mmq
                ids32 = ids.to(torch.int32)
                h = layer.silu_and_mul(project(x, w13, ids32, qtype, top_k))
                y = project(h, w2, ids32.reshape(-1, 1).contiguous(), qtype, 1)
                layer.apply_gguf_moe_weights(y, weights, ids)
                out = torch.empty_like(x)
                layer.moe_sum(y.view(tokens, top_k, -1), out)
                self.assertTrue(torch.equal(native, out), f"{name} T={tokens}")

    @unittest.skipUnless(
        ROWS, "set SGLANG_TEST_GGUF_NT_ROWS to a folder of served rows"
    )
    @torch.inference_mode()
    def test_quantiser_rows(self):
        """Rows a quantiser wrote, with the exact columns of their tensor."""
        gen = torch.Generator(device="cuda").manual_seed(177)
        seen = 0
        for qtype in TYPES:
            for path in sorted(glob.glob(f"{ROWS}/*-{name_of(qtype).lower()}.npz")):
                served = np.load(path)["served"]
                k = gguf_moe_vec_columns(served.shape[1], qtype)
                if k == 0:
                    continue
                w = torch.from_numpy(np.ascontiguousarray(served)).cuda()[None]
                label = f"{name_of(qtype)} {os.path.basename(path)}"
                self._check(qtype, w, k, (1, 6, 70), gen, label)
                seen += 1
        self.assertGreater(seen, 0)


if __name__ == "__main__":
    unittest.main()
