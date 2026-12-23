"""The launches for experts in FITQ's 2-bit code (kernels/ops/moe/fitq_moe.py), at
DeepSeek-V4.1-Flash's widths (hidden 5120, moe_intermediate 2304), top-k 6.

* The activations, the vector projections (one route and several a block of threads, every
  split of the columns) and the tensor-core projection (16, 32 and 64 routes a block) give
  the bits of a reference in torch ops (sglang/test/kernels/fitq_reference.py), and the
  rows stay within the bound the 8-bit activations allow of the product with the
  dequantised matrix.
* The experts outside the launch's range and the inactive routes keep their rows.
* Beside experts of ggml types: those experts' rows are the bits of their own launches,
  also when the 2-bit code's experts sit between two tensors, in the vector launches and
  in the staged tensor-core one; the Q8_1 rows, the SwiGLU's and the fold are those of the
  ops a layer without the 2-bit code runs.
"""

import unittest

import torch

from sglang.kernels.ops.moe import fitq_moe as op
from sglang.kernels.ops.moe.gguf_moe_cold_sum import gguf_moe_cold_sum
from sglang.kernels.ops.moe.gguf_moe_cold_swiglu import gguf_moe_cold_swiglu_q8
from sglang.kernels.ops.moe.gguf_moe_mmq_staged import gguf_moe_mmq_staged
from sglang.kernels.ops.moe.gguf_moe_vec import gguf_moe_a8_vec_quantize
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)
from sglang.srt.layers.quantization import hotcold as hc
from sglang.srt.model_loader import fitq
from sglang.srt.model_loader.hotcold_manifest import cold_row_bytes
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels import fitq_reference as ref
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="nightly", runner_config="1-gpu-large")

HIDDEN, INTER, TOP_K, LIMIT = 5120, 2304, 6, 10.0
IQ2_S, IQ3_KS, IQ1_KT, IQ3_NT = 22, 156, 158, 172
EXPERTS, LO, SLOTS = 5, 4, 12  # the experts 4 to 8 of 12
SENTINEL = 7.0


def ggml_rows(qtype, shape, k, gen):
    """Random valid packed rows of the ggml types beside the 2-bit code."""
    size = cold_row_bytes(qtype, k)
    count = shape[0] * shape[1]
    w = torch.randint(
        0, 256, (count, size), dtype=torch.uint8, device="cuda", generator=gen
    )

    def put(at, value, dtype):
        data = torch.full((count, 1), value, device="cuda", dtype=dtype)
        w[:, at : at + data.element_size()] = data.view(torch.uint8)

    if qtype == IQ3_NT:
        put(0, 1e-4, torch.float32)
        blocks = k // 128
        w[:, 4 + blocks : (4 + blocks + 2 + 3) // 4 * 4] = 0
        columns = torch.randint(0, k, (shape[0], 1, 4), device="cuda", generator=gen)
        columns = columns.to(torch.int16).expand(*shape, 4).reshape(count, 4)
        w[:, -16:-8] = columns.contiguous().view(torch.uint8)
        exact = torch.randn(count, 4, device="cuda", generator=gen) * 2e-2
        w[:, -8:] = exact.bfloat16().view(torch.uint8)
    elif qtype == IQ1_KT:
        put(0, 5e-5, torch.float32)
    elif qtype == IQ3_KS:
        put(0, 5e-4, torch.float16)
    else:
        half = torch.tensor([5e-4], device="cuda").half().view(torch.uint8)
        w.view(count, k // 256, 82)[..., :2] = half
    return w.view(*shape, size)


class TestFitqMoe(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.gen = torch.Generator(device="cuda").manual_seed(1223)
        cls.w13, cls.w2 = ref.random_layer(EXPERTS, INTER, HIDDEN, cls.gen)

    def _x(self, rows, k):
        x = torch.randn(rows, k, generator=self.gen, device="cuda") * 0.5
        return x.bfloat16()

    def _ids(self, tokens, top_k=TOP_K):
        """Routes over the slots, a third of them inactive."""
        ids = torch.randint(
            -SLOTS // 2, SLOTS, (tokens, top_k), generator=self.gen, device="cuda"
        )
        return ids.clamp_min(-1).to(torch.int32).contiguous()

    def _mine(self, ids):
        flat = ids.view(-1)
        return (flat >= LO) & (flat < LO + EXPERTS)

    def _matrices(self, weight, matrices):
        return weight.view(EXPERTS, matrices, -1, weight.shape[-1])

    def _expected(self, act, ids, weight, matrices, top_k):
        """(rotated fp32, bf16) [routes, rows] of the routes of these experts."""
        flat = ids.view(-1)
        rows = weight.shape[1]
        rotated = torch.zeros(flat.numel(), rows, device="cuda")
        out = rotated.bfloat16()
        n = rows // matrices
        for e in range(EXPERTS):
            routes = (flat == LO + e).nonzero().view(-1)
            if routes.numel() == 0:
                continue
            tokens = routes // top_k
            mine = ref.Rows(act.codes[tokens], act.scale[tokens])
            for m, packed in enumerate(self._matrices(weight, matrices)[e]):
                part = slice(m * n, (m + 1) * n)
                r = ref.rotated_rows(mine, packed)
                rotated[routes, part] = r
                out[routes, part] = ref.rows(r, packed)
        return rotated, out

    def _act(self, x, weight):
        """(the reference's rows, the kernel's), equal."""
        signs = fitq.unpack(weight[0, : weight.shape[1] // 2]).in_signs
        want = ref.activations(x, signs)
        got, _ = op.fitq_moe_input_rows(x, weight)
        self._same_rows(got, want)
        return want, got

    def _same_rows(self, got, want, keep=slice(None)):
        codes = got.values.int() - 128
        self.assertTrue(torch.equal(codes[keep], want.codes[keep]))
        self.assertTrue(torch.equal(got.scale[keep], want.scale[keep]))
        self.assertTrue(torch.equal(got.sum[keep], want.codes.sum(-1).int()[keep]))

    @torch.inference_mode()
    def test_input_rows(self):
        for k, n in ((HIDDEN, INTER), (512, 256), (768, 256), (256, 128)):
            w = ref.random_matrices(1, n, k, self.gen)
            signs = fitq.unpack(w[0]).in_signs
            for rows in (1, 3, 70):
                x = self._x(rows, k)
                if rows == 3:
                    x[1] = 0  # a row without a scale
                got, q8 = op.fitq_moe_input_rows(x, w, matrices=1, with_q8=True)
                self._same_rows(got, ref.activations(x, signs))
                own = gguf_moe_a8_vec_quantize(x, IQ2_S, None)
                blocks = k // 32 * 9
                self.assertTrue(torch.equal(q8[:, :blocks], own[:, :blocks]), k)

    @torch.inference_mode()
    def test_vector_projections(self):
        shapes = {HIDDEN: [(4, 8), (20, 20), (5, 10), (2, 8)], INTER: [(3, 6), (9, 9)]}
        for weight, matrices, k in ((self.w13, 2, HIDDEN), (self.w2, 1, INTER)):
            top_k = TOP_K if matrices == 2 else 1
            for tokens in (1, 2, 9, 54):
                x = self._x(tokens, k)
                if matrices == 1:
                    signs = fitq.unpack(weight[0]).in_signs
                    want = ref.activations(x, signs)
                    act, _ = op.fitq_moe_input_rows(x, weight, matrices=1)
                    self._same_rows(act, want)
                else:
                    want, act = self._act(x, weight)
                ids = self._ids(tokens, top_k)
                mine = self._mine(ids)
                expected, rows = self._expected(want, ids, weight, matrices, top_k)
                for shape in [None] + shapes[k]:
                    label = f"K={k} T={tokens} {shape}"
                    got, _ = op.fitq_moe_vec(
                        act, weight, ids.view(-1), top_k, matrices, LO, shape=shape
                    )
                    self.assertTrue(torch.equal(got[mine], expected[mine]), label)
                    if shape is not None and shape[1] > 10:
                        continue  # too many registers for the kernels of 2 routes up
                    for block in (4,) if shape is not None else (2, 4, 8):
                        aligned = moe_align_block_size(
                            ids, block, SLOTS, pad_expert_ids=True
                        )
                        multi, _ = op.fitq_moe_vec_multi(
                            act,
                            weight,
                            *aligned,
                            top_k,
                            matrices,
                            LO,
                            routes_a_block=block,
                            lanes=3,
                            shape=shape,
                        )
                        same = torch.equal(multi[mine], expected[mine])
                        self.assertTrue(same, f"{label} {block} routes a block")
                out = torch.full_like(rows, SENTINEL)
                op.fitq_moe_rows(got, ids.view(-1), weight, matrices, LO, out=out)
                self.assertTrue(torch.equal(out[mine], rows[mine]))
                self.assertTrue(bool((out[~mine] == SENTINEL).all()))

    @torch.inference_mode()
    def test_vector_projections_of_other_widths(self):
        """An odd number of 256-column steps: one warp a pair of tile rows."""
        for k, n in ((256, 512), (1280, 768), (1792, 256)):
            signs = torch.rand(k, generator=self.gen, device="cuda") < 0.5
            weight = ref.random_matrices(EXPERTS, n, k, self.gen, signs)
            x = self._x(9, k)
            want = ref.activations(x, signs)
            act, _ = op.fitq_moe_input_rows(x, weight, matrices=1)
            self._same_rows(act, want)
            ids = self._ids(9)
            mine = self._mine(ids)
            expected, _ = self._expected(want, ids, weight, 1, TOP_K)
            got, _ = op.fitq_moe_vec(act, weight, ids.view(-1), TOP_K, 1, LO)
            self.assertTrue(torch.equal(got[mine], expected[mine]), k)
            aligned = moe_align_block_size(ids, 4, SLOTS, pad_expert_ids=True)
            got, _ = op.fitq_moe_vec_multi(act, weight, *aligned, TOP_K, 1, LO)
            self.assertTrue(torch.equal(got[mine], expected[mine]), k)

    @torch.inference_mode()
    def test_tensor_core_projection(self):
        for weight, matrices, k in ((self.w13, 2, HIDDEN), (self.w2, 1, INTER)):
            top_k = TOP_K if matrices == 2 else 1
            for tokens in (1, 7, 66, 400):
                x = self._x(tokens, k)
                signs = fitq.unpack(weight[0, : weight.shape[1] // matrices]).in_signs
                want = ref.activations(x, signs)
                act, _ = op.fitq_moe_input_rows(x, weight, matrices=matrices)
                ids = self._ids(tokens, top_k)
                mine = self._mine(ids)
                _, rows = self._expected(want, ids, weight, matrices, top_k)
                for wide in op.FITQ_MOE_MMQ_BLOCKS:
                    aligned = moe_align_block_size(
                        ids, wide, SLOTS, pad_expert_ids=True
                    )
                    out = torch.full_like(rows, SENTINEL)
                    op.fitq_moe_mmq(
                        act, weight, *aligned, top_k, matrices, wide, LO, out=out
                    )
                    label = f"K={k} T={tokens} {wide} routes a block"
                    self.assertTrue(torch.equal(out[mine], rows[mine]), label)
                    self.assertTrue(bool((out[~mine] == SENTINEL).all()), label)
                # a caller that keeps a row a cold route
                compact, sorted_rows, count = hc._compact_row_map(
                    ids, aligned[0], aligned[2]
                )
                out = torch.full_like(rows, SENTINEL)
                op.fitq_moe_mmq(
                    act,
                    weight,
                    *aligned,
                    top_k,
                    matrices,
                    wide,
                    LO,
                    sorted_rows,
                    out=out,
                )
                at = compact.view(-1)[mine].long()
                self.assertTrue(torch.equal(out[at], rows[mine]), f"T={tokens} compact")

    @torch.inference_mode()
    def test_rows_against_the_dequantised_matrix(self):
        """Within half an activation step a value, the rounding of the 8-bit rows."""
        for weight, matrices, k in ((self.w13, 2, HIDDEN), (self.w2, 1, INTER)):
            x = self._x(16, k)
            n = weight.shape[1] // matrices
            packed = weight[0, :n]
            act = ref.activations(x, fitq.unpack(packed).in_signs)
            bound = ref.error_bound(act, packed)
            stored = fitq.dequantize(packed, stored=True).double()
            m = fitq.unpack(packed)
            turned = fitq.rotate(
                torch.where(m.in_signs, -x.double(), x.double()), fitq.input_block(k)
            )
            exact = turned @ stored.T
            got = ref.rotated_rows(act, packed).double()
            self.assertTrue(bool(((got - exact).abs() <= bound * 1.0001 + 1e-6).all()))
            y = x.double() @ fitq.dequantize(packed).double().T
            rows = ref.rows(got.float(), packed).double()
            blocks = lambda v: v.view(16, -1, fitq.ROW_BLOCK).norm(dim=-1)
            slack = blocks(bound) * 1.0001 + blocks(y) * 2**-8 + 1e-6
            self.assertTrue(bool((blocks(rows - y) <= slack).all()))
            error = float((rows - y).pow(2).sum() / y.pow(2).sum())
            print(f"K={k}: relative squared error {error:.2e}")
            self.assertLess(error, 1e-3)

    @torch.inference_mode()
    def test_swiglu_and_fold(self):
        """The SwiGLU's rows within one code of fp64, the same from the rotated rows and
        from the bf16 rows; the fold as gguf_moe_cold_sum on the bf16 rows."""
        for tokens in (1, 6, 54):
            x = self._x(tokens, HIDDEN)
            act, _ = op.fitq_moe_input_rows(x, self.w13)
            ids = self._ids(tokens)
            flat, mine = ids.view(-1), self._mine(ids)
            others = (flat >= 0) & ~mine
            rotated, _ = op.fitq_moe_vec(act, self.w13, flat, TOP_K, 2, LO)
            h = op.fitq_moe_rows(rotated, flat, self.w13, 2, LO)
            dense = torch.where(mine[:, None], h, self._x(h.shape[0], 2 * INTER) * 4)
            for limit in (LIMIT, None):
                got, q8 = op.fitq_moe_swiglu_routes(
                    rotated, flat, self.w13, self.w2, LO, limit, others=dense
                )
                again = op.fitq_moe_swiglu_rows(dense, flat, self.w2, LO, limit)
                for a, b in zip(got, again):
                    self.assertTrue(torch.equal(a[mine], b[mine]))
                a = ref.swiglu(h, limit)
                for r in mine.nonzero().view(-1).tolist():
                    signs = fitq.unpack(self.w2[int(flat[r]) - LO]).in_signs
                    v = fitq.rotate(torch.where(signs, -a[r], a[r]), 256)
                    code = torch.round(v * 127 / v.abs().max())
                    off = (code - (got.values[r].int() - 128)).abs().max()
                    self.assertLessEqual(float(off), 1.0)
                if limit is not None:
                    _, own = gguf_moe_cold_swiglu_q8(dense, flat, limit)
                    blocks = INTER // 32 * 9
                    self.assertTrue(
                        torch.equal(q8[others][:, :blocks], own[others][:, :blocks])
                    )
            act2, _ = op.fitq_moe_swiglu_routes(
                rotated, flat, self.w13, self.w2, LO, LIMIT
            )
            rotated2, _ = op.fitq_moe_vec(act2, self.w2, flat, 1, 1, LO)
            y = op.fitq_moe_rows(rotated2, flat, self.w2, 1, LO)
            y = torch.where(mine[:, None], y, self._x(y.shape[0], HIDDEN))
            weights = torch.rand(tokens, TOP_K, generator=self.gen, device="cuda")
            base = self._x(tokens, HIDDEN)
            for w in (weights, weights.bfloat16()):
                want = gguf_moe_cold_sum(y, ids, w, dense=True, out=base.clone())
                got = op.fitq_moe_fold(
                    rotated2, w, ids, self.w2, LO, base.clone(), others=y
                )
                self.assertTrue(torch.equal(got, want))
                alone = torch.where(self._mine(ids).view(ids.shape), ids, -1)
                want = gguf_moe_cold_sum(y, alone, w, dense=True, out=base.clone())
                got = op.fitq_moe_fold(rotated2, w, ids, self.w2, LO, base.clone())
                self.assertTrue(torch.equal(got, want))

    def _beside(self, types, spans, tokens_list=(1, 2, 9, 54)):
        """The vector launches with experts of ggml ``types``: tensor i has the slots
        ``spans[i]``."""
        for weight, matrices, k, rows in (
            (self.w13, 2, HIDDEN, 2 * INTER),
            (self.w2, 1, INTER, HIDDEN),
        ):
            top_k = TOP_K if matrices == 2 else 1
            tensors = [
                ggml_rows(t, (hi - lo, rows), k, self.gen)
                for t, (lo, hi) in zip(types, spans)
            ]
            first = [lo for lo, _ in spans]
            for tokens in tokens_list:
                x = self._x(tokens, k)
                act, q8 = op.fitq_moe_input_rows(x, weight, matrices, with_q8=True)
                ids = self._ids(tokens, top_k)
                flat, mine = ids.view(-1), self._mine(ids)
                alone, _ = op.fitq_moe_vec(act, weight, flat, top_k, matrices, LO)
                want = torch.zeros(flat.numel(), rows, device="cuda").bfloat16()
                live = torch.zeros_like(mine)
                for t, w, (lo, hi) in zip(types, tensors, spans):
                    inside = (flat >= lo) & (flat < hi)
                    own = hc._vec_project(
                        x,
                        w,
                        torch.where(inside, flat - lo, -1).view(ids.shape).contiguous(),
                        top_k,
                        t,
                        rows,
                        tokens,
                    )
                    want[inside] = own[inside]
                    live |= inside
                others = op.OtherExperts(tensors, tuple(types), first, q8)
                aligned = moe_align_block_size(ids, 4, SLOTS, pad_expert_ids=True)
                for got, y in (
                    op.fitq_moe_vec(act, weight, flat, top_k, matrices, LO, others),
                    op.fitq_moe_vec_multi(
                        act, weight, *aligned, top_k, matrices, LO, others
                    ),
                ):
                    label = f"{types} {spans} K={k} T={tokens}"
                    self.assertTrue(torch.equal(got[mine], alone[mine]), label)
                    self.assertTrue(torch.equal(y[live], want[live]), label)

    @torch.inference_mode()
    def test_beside_iq3nt_and_iq1kt(self):
        self._beside((IQ3_NT, IQ1_KT), ((0, 2), (2, 4)))
        self._beside((IQ3_NT, IQ1_KT), ((0, LO), (LO + EXPERTS, SLOTS)))

    @torch.inference_mode()
    def test_beside_iq3ks_and_iq2s(self):
        self._beside((IQ3_KS, IQ2_S), ((9, 10), (10, 12)), (1, 9))

    def _staged_beside(self, types, spans, tokens_list=(66, 400)):
        """The staged launch: each type's rows are its own staged launch's, and the rows
        of ``fitq_moe_mmq``; a row a route, the compact rows, the counted input."""
        for weight, matrices, k, rows in (
            (self.w13, 2, HIDDEN, 2 * INTER),
            (self.w2, 1, INTER, HIDDEN),
        ):
            top_k = TOP_K if matrices == 2 else 1
            tensors = [
                ggml_rows(t, (hi - lo, rows), k, self.gen)
                for t, (lo, hi) in zip(types, spans)
            ]
            others = lambda x: op.OtherExperts(
                tensors, tuple(types), [lo for lo, _ in spans], x
            )
            for tokens in tokens_list:
                x = self._x(tokens, k)
                ids = self._ids(tokens, top_k)
                live = self._mine(ids)
                aligned = moe_align_block_size(ids, 64, SLOTS, pad_expert_ids=True)
                shape = (top_k, matrices, 64, LO)
                act, _ = op.fitq_moe_input_rows(x, weight, matrices)
                want = torch.full(
                    (ids.numel(), rows), SENTINEL, device="cuda", dtype=torch.bfloat16
                )
                op.fitq_moe_mmq(act, weight, *aligned, *shape, out=want)
                for t, w, (lo, hi) in zip(types, tensors, spans):
                    gguf_moe_mmq_staged(
                        x,
                        w,
                        *aligned,
                        t,
                        rows,
                        top_k,
                        tokens,
                        64,
                        expert_range=(lo, hi),
                        out=want,
                    )
                    live = live | (ids.view(-1) >= lo) & (ids.view(-1) < hi)
                label = f"{types} {spans} K={k} T={tokens}"
                blank = torch.full_like(want, SENTINEL)
                got = op.fitq_moe_staged(
                    act, weight, others(x), *aligned, *shape, out=blank.clone()
                )
                self.assertTrue(torch.equal(got, want), label)
                compact, sorted_rows, _ = hc._compact_row_map(
                    ids, aligned[0], aligned[2]
                )
                got = op.fitq_moe_staged(
                    act,
                    weight,
                    others(x),
                    *aligned,
                    *shape,
                    sorted_rows,
                    out=blank.clone(),
                )
                at = compact.view(-1)[live].long()
                self.assertTrue(torch.equal(got[at], want[live]), f"{label} compact")
                count = torch.tensor([tokens], dtype=torch.int32, device="cuda")
                more = torch.cat([x, torch.full_like(x[:7], float("nan"))])
                wide = op.RotatedRows(*(torch.cat([a, a[:7]]) for a in act))
                got = op.fitq_moe_staged(
                    wide,
                    weight,
                    others(more),
                    *aligned,
                    *shape,
                    row_count=count,
                    out=torch.cat([blank, blank[: 7 * top_k]]),
                )
                self.assertTrue(
                    torch.equal(got[: ids.numel()][live], want[live]),
                    f"{label} counted",
                )

    @torch.inference_mode()
    def test_staged_beside_iq3nt_and_iq1kt(self):
        self._staged_beside((IQ3_NT, IQ1_KT), ((0, 2), (2, 4)))
        self._staged_beside((IQ3_NT, IQ1_KT), ((0, LO), (LO + EXPERTS, SLOTS)))

    @torch.inference_mode()
    def test_staged_beside_iq3ks_and_iq2s(self):
        self._staged_beside((IQ3_KS, IQ2_S), ((9, 10), (10, 12)), (66,))

    @torch.inference_mode()
    def test_refusals(self):
        x = self._x(2, HIDDEN)
        act, q8 = op.fitq_moe_input_rows(x, self.w13, with_q8=True)
        ids = self._ids(2).view(-1)
        with self.assertRaisesRegex(Exception, "warps a block"):
            op.fitq_moe_vec(act, self.w13, ids, TOP_K, 2, LO, shape=(3, 8))
        with self.assertRaisesRegex(ValueError, "takes up to"):
            op.fitq_moe_vec(
                act,
                self.w13,
                ids,
                TOP_K,
                2,
                LO,
                op.OtherExperts([self.w13], (2,), [0], q8),
            )
        overlap = ggml_rows(IQ3_KS, (6, 2 * INTER), HIDDEN, self.gen)
        after = ggml_rows(IQ2_S, (2, 2 * INTER), HIDDEN, self.gen)
        with self.assertRaisesRegex(Exception, "two tensors|of no tensor"):
            others = op.OtherExperts((overlap, after), (IQ3_KS, IQ2_S), (0, 9), q8)
            op.fitq_moe_vec(act, self.w13, ids, TOP_K, 2, LO, others)

    @torch.inference_mode()
    def test_rows_no_route_reads_are_skipped(self):
        """With the routes, only the rows of the kind a route reads are made."""
        x = self._x(3, HIDDEN)
        ids = torch.full((3, TOP_K), -1, dtype=torch.int32, device="cuda")
        ids[0, 2], ids[1, 5], ids[2, 0], ids[2, 1] = LO, LO + EXPERTS, 0, LO + 1
        want, q8 = op.fitq_moe_input_rows(x, self.w13, with_q8=True)
        got, some = op.fitq_moe_input_rows(x, self.w13, with_q8=True, ids=ids, lo=LO)
        for a, b in zip(got, want):
            self.assertTrue(torch.equal(a[[0, 2]], b[[0, 2]]))
        self.assertTrue(torch.equal(some[[1, 2]], q8[[1, 2]]))


if __name__ == "__main__":
    unittest.main()
