"""The vector projections of experts in FITQ's codes (kernels/ops/moe/fitq_codes_vec.py),
at DeepSeek-V4.1-Flash's widths (hidden 5120, moe_intermediate 2304), top-k 6.

* All fifteen codes in one launch, one route and four a block of threads, every split of
  the columns: the bits of a reference in torch ops (sglang/test/kernels/
  fitq_codes_reference.py, which test_fitq_codes_reference.py holds to FITQ's reader).
* Routes of an expert in no tensor and inactive routes are not written, nor is anything
  around the output.
* Beside experts of FITQ 1.0's 2-bit code, and of ggml types whose slots lie between the
  codes': each expert's rows are those of its own launch.
* The rows stay within the bound the 8-bit activations allow of the product with the
  dequantised matrix.
"""

import unittest
from unittest import mock

import torch

from sglang.kernels.ops.moe import fitq_codes_vec as op
from sglang.kernels.ops.moe.fitq_moe import OtherExperts, RotatedRows, fitq_moe_vec
from sglang.kernels.ops.moe.gguf_moe_vec import gguf_moe_a8_vec_quantize
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)
from sglang.srt.layers.quantization import hotcold as hc
from sglang.srt.model_loader import fitq
from sglang.srt.model_loader.fitq_codes import FITQ_CODES
from sglang.srt.model_loader.hotcold_manifest import cold_row_bytes
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels import fitq_codes_reference as ref
from sglang.test.kernels import fitq_reference
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=300, stage="nightly", runner_config="1-gpu-large")

HIDDEN, INTER, TOP_K = 5120, 2304, 6
IQ1_KT, IQ3_NT = 158, 172
SENTINEL, GUARD = 1234.5, 4096
# (columns, rows of a matrix, matrices an expert)
GATE_UP, DOWN = (HIDDEN, INTER, 2), (INTER, HIDDEN, 1)


def ggml_rows(qtype, shape, k, gen):
    """Random valid packed rows of the two ggml types beside the codes."""
    size, count = cold_row_bytes(qtype, k), shape[0] * shape[1]
    on = {"device": "cuda", "generator": gen}
    w = torch.randint(0, 256, (count, size), dtype=torch.uint8, **on)
    scale = 1e-4 if qtype == IQ3_NT else 5e-5
    w[:, :4] = torch.full((count, 1), scale, device="cuda").view(torch.uint8)
    if qtype == IQ3_NT:
        w[:, 4 + k // 128 : (4 + k // 128 + 2 + 3) // 4 * 4] = 0
        columns = torch.randint(0, k, (shape[0], 1, 4), **on).to(torch.int16)
        columns = columns.expand(*shape, 4).reshape(count, 4).contiguous()
        w[:, -16:-8] = columns.view(torch.uint8)
        exact = torch.randn(count, 4, **on) * 2e-2
        w[:, -8:] = exact.bfloat16().view(torch.uint8)
    return w.view(*shape, size)


class TestFitqCodesVec(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.gen = torch.Generator(device="cuda").manual_seed(1228)

    def _experts(self, codes, first, shape, count=1):
        """(CodeExperts, {slot: its matrices}, in signs): ``count`` experts a code."""
        k, n, matrices = shape
        signs = torch.rand(k, generator=self.gen, device="cuda") < 0.5
        make = lambda c: ref.random_matrix(c, n, k, self.gen, signs)  # noqa: E731
        by_slot, weights = {}, []
        for code, lo in zip(codes, first):
            of = [[make(code) for _ in range(matrices)] for _ in range(count)]
            by_slot.update({lo + e: m for e, m in enumerate(of)})
            weights.append(
                torch.stack([torch.cat([m.pack() for m in one]) for one in of])
            )
        return op.CodeExperts(weights, tuple(codes), first), by_slot, signs

    def _input(self, rows, k, signs):
        x = torch.randn(rows, k, generator=self.gen, device="cuda") * 0.5
        x = x.bfloat16()
        want = fitq_reference.activations(x, signs)
        act = RotatedRows(
            (want.codes + 128).to(torch.uint8),
            want.scale,
            want.codes.sum(-1, dtype=torch.int32),
        )
        return x, want, act

    def _ids(self, tokens, top_k, slots):
        """Routes over the slots, a fifth of them inactive."""
        ids = torch.randint(
            -slots // 4, slots, (tokens, top_k), generator=self.gen, device="cuda"
        )
        return ids.clamp_min(-1).to(torch.int32).contiguous()

    def _expected(self, by_slot, act, flat, top_k, shape):
        """The whole output: the routes of these experts, the sentinel elsewhere."""
        k, n, matrices = shape
        out = torch.full((flat.numel(), n * matrices), SENTINEL, device="cuda")
        for slot, ms in by_slot.items():
            routes = (flat == slot).nonzero().view(-1)
            if routes.numel():
                rows = act.codes[routes // top_k], act.scale[routes // top_k]
                out[routes] = torch.cat([ref.rotated_rows(*rows, m) for m in ms], -1)
        return out

    def _launch(self, act, experts, ids, top_k, shape, routes, slots, split=None):
        """The launch into a buffer that starts as the sentinel, inside a larger one."""
        buffers = []

        def empty(size, dtype=None, device=None):
            count = size[0] * size[1]
            data = torch.full(
                (count + 2 * GUARD,), SENTINEL, dtype=dtype, device=device
            )
            buffers.append(data)
            return data[GUARD : GUARD + count].view(size)

        grouped = moe_align_block_size(ids, routes, slots, pad_expert_ids=True)
        with mock.patch.object(op.torch, "empty", empty):
            if routes == 1:
                got, _ = op.fitq_codes_vec(
                    act, experts, ids.view(-1), top_k, shape[2], shape=split
                )
            else:
                got, _ = op.fitq_codes_vec_multi(
                    act,
                    experts,
                    *grouped,
                    top_k,
                    shape[2],
                    routes_a_block=routes,
                    shape=split,
                )
        for data in buffers:
            around = torch.cat([data[:GUARD], data[-GUARD:]])
            self.assertTrue(bool((around == SENTINEL).all()))
        return got

    @torch.inference_mode()
    def test_every_code_in_one_launch(self):
        codes = tuple(FITQ_CODES)
        first = [e + e // 5 for e in range(len(codes))]  # slots 5, 11 and 17: nobody's
        slots = first[-1] + 2
        for shape in (GATE_UP, DOWN):
            k, _, matrices = shape
            top_k = TOP_K if matrices == 2 else 1
            experts, by_slot, signs = self._experts(codes, first, shape)
            for tokens in (1, 6, 54):
                rows = tokens * TOP_K // top_k
                _, codes8, act = self._input(rows, k, signs)
                ids = self._ids(rows, top_k, slots)
                want = self._expected(by_slot, codes8, ids.view(-1), top_k, shape)
                splits = [None]
                if tokens == 6:
                    many = 10 if k == HIDDEN else 9
                    splits += [(1, 1), (1, 4), (many, many)]
                for routes in (1, 4):
                    for split in splits:
                        got = self._launch(
                            act, experts, ids, top_k, shape, routes, slots, split
                        )
                        self.assertTrue(
                            torch.equal(got, want), f"{shape} {tokens} {routes} {split}"
                        )

    @torch.inference_mode()
    def test_beside_ggml_types(self):
        """fq1p5 and fq3 around IQ3_NT and IQ1_KT: slots 0-1, 4-5 and 2-3, 6-7."""
        codes, types, slots = (1106, 1112), (IQ3_NT, IQ1_KT), 9
        for shape in (GATE_UP, DOWN):
            k, n, matrices = shape
            top_k, rows = TOP_K if matrices == 2 else 1, n * matrices
            experts, by_slot, signs = self._experts(codes, (0, 4), shape, count=2)
            tensors = [ggml_rows(t, (2, rows), k, self.gen) for t in types]
            for tokens in (1, 6, 54):
                count = tokens * TOP_K // top_k
                x, codes8, act = self._input(count, k, signs)
                ids = self._ids(count, top_k, slots)
                flat = ids.view(-1)
                want = self._expected(by_slot, codes8, flat, top_k, shape)
                q8 = gguf_moe_a8_vec_quantize(x, IQ3_NT)
                others = OtherExperts(tensors, types, (2, 6), q8)
                grouped = moe_align_block_size(ids, 4, slots, pad_expert_ids=True)
                mine = sum(flat == s for s in by_slot).bool()
                for got, y in (
                    op.fitq_codes_vec(act, experts, flat, top_k, matrices, others),
                    op.fitq_codes_vec_multi(
                        act, experts, *grouped, top_k, matrices, others
                    ),
                ):
                    self.assertTrue(torch.equal(got[mine], want[mine]))
                    for t, w, lo in zip(types, tensors, (2, 6)):
                        at = (flat >= lo) & (flat < lo + 2)
                        own = torch.where(at, flat - lo, -1).view(ids.shape)
                        own = hc._vec_project(
                            x, w, own.contiguous(), top_k, t, rows, count
                        )
                        self.assertTrue(torch.equal(y[at], own[at]), f"type {t}")

    @torch.inference_mode()
    def test_beside_the_first_two_bit_code(self):
        """fq1p5 in slot 0, FITQ 1.0's 2-bit code in the slots 1 and 2."""
        for shape in (GATE_UP, DOWN):
            k, n, matrices = shape
            top_k = TOP_K if matrices == 2 else 1
            new, by_slot, signs = self._experts((1106,), (0,), shape)
            old = fitq_reference.random_matrices(
                2 * matrices, n, k, self.gen, in_signs=signs
            ).view(2, matrices * n, -1)
            experts = op.CodeExperts(
                [*new.weights, old], (1106, fitq.FITQ_2BIT), (0, 1)
            )
            for tokens in (1, 54):
                rows = tokens * TOP_K // top_k
                _, codes8, act = self._input(rows, k, signs)
                ids = self._ids(rows, top_k, 4)
                flat = ids.view(-1)
                want = self._expected(by_slot, codes8, flat, top_k, shape)
                own, _ = fitq_moe_vec(act, old, flat, top_k, matrices, 1)
                at = (flat == 1) | (flat == 2)
                want[at] = own[at]
                for routes in (1, 4):
                    got = self._launch(act, experts, ids, top_k, shape, routes, 4)
                    self.assertTrue(
                        torch.equal(got, want), f"{shape} {tokens} {routes}"
                    )

    @torch.inference_mode()
    def test_against_the_dequantised_matrix(self):
        for type_id, code in FITQ_CODES.items():
            m = ref.random_matrix(type_id, 256, INTER, self.gen)
            x, codes8, _ = self._input(16, INTER, m.in_signs)
            turned = torch.where(m.in_signs, -x.double(), x.double())
            exact = fitq.rotate(turned, fitq.input_block(INTER)) @ m.stored().T
            got = ref.rotated_rows(codes8.codes, codes8.scale, m).double()
            half = 0.5 * codes8.scale.double()[:, None] * m.stored().abs().sum(-1)
            self.assertTrue(
                bool(((got - exact).abs() <= half * 1.0001 + 1e-6).all()), code.name
            )

    def test_refused_lists(self):
        for types, others in (((), ()), ((1021,), ()), ((1106,), (2,))):
            self.assertFalse(op.fitq_codes_vec_serves(types, others))
            with self.assertRaises(ValueError):
                op._jit_fitq_codes_vec_module(4, types, others)
        self.assertTrue(op.fitq_codes_vec_serves(tuple(FITQ_CODES), (IQ3_NT, IQ1_KT)))

    def test_a_block_too_large_for_the_registers(self):
        experts, _, signs = self._experts((1106,), (0,), GATE_UP)
        _, _, act = self._input(1, HIDDEN, signs)
        ids = self._ids(1, TOP_K, 1)
        with self.assertRaisesRegex(RuntimeError, "registers"):
            self._launch(act, experts, ids, TOP_K, GATE_UP, 4, 1, (20, 20))


if __name__ == "__main__":
    unittest.main()
