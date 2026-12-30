"""The tensor-core launch for experts in FITQ 2.0's codes (kernels/ops/moe/
fitq_codes_mmq.py), at DeepSeek-V4.1-Flash's widths (hidden 5120, moe_intermediate 2304)
and at an odd number of 128-row blocks, top-k 6.

* The rows of a code at 16, 32 and 64 routes a block are the bits of a reference in torch
  ops (sglang/test/kernels/fitq_matrix_reference.py), a row a route or compact rows; the
  rows of other routes are left alone.
* Several codes and ggml types in one launch: each code's rows are the same bits, each
  ggml type's those of its own staged launch.
"""

import unittest

import torch

from sglang.kernels.ops.moe import fitq_codes_mmq as op
from sglang.kernels.ops.moe.fitq_moe import RotatedRows
from sglang.kernels.ops.moe.gguf_moe_mmq_staged import gguf_moe_mmq_staged
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)
from sglang.srt.layers.quantization import hotcold as hc
from sglang.srt.model_loader import fitq_matrix
from sglang.srt.model_loader.fitq_codes import FITQ_CODES
from sglang.srt.model_loader.hotcold_manifest import cold_row_bytes
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels import fitq_matrix_reference as ref
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=300, stage="nightly", runner_config="1-gpu-large")

TOP_K, EXPERTS, LO, SLOTS = 6, 2, 1, 5
IQ1_KT, IQ3_NT = 158, 172
SENTINEL = 7.0
# (columns, rows of a matrix, matrices an expert)
SHAPES = ((5120, 2304, 2), (2304, 5120, 1), (768, 384, 1))


class TestFitqCodesMmq(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.gen = torch.Generator(device="cuda").manual_seed(1228)

    def _act(self, tokens, k, signs):
        """(plain bf16 rows, the reference's rotated rows, the same as the launch reads)."""
        x = (torch.randn(tokens, k, generator=self.gen, device="cuda") * 0.5).bfloat16()
        rows = ref.activations(x, signs, fitq_matrix.default_input_block(k))
        packed = RotatedRows(
            (rows.codes + 128).to(torch.uint8).contiguous(),
            rows.scale.contiguous(),
            rows.codes.sum(-1).to(torch.int32),
        )
        return x, rows, packed

    def _ids(self, tokens, slots, top_k):
        """Routes over the slots, a third of them inactive."""
        ids = torch.randint(
            -slots // 2, slots, (tokens, top_k), generator=self.gen, device="cuda"
        )
        return ids.clamp_min(-1).to(torch.int32).contiguous()

    def _experts(self, code, k, n, matrices, signs):
        parts = [
            ref.random_matrices(code, EXPERTS, n, k, self.gen, signs)
            for _ in range(matrices)
        ]
        return torch.cat(parts, 1)

    def _expect(self, out, code, weight, matrices, lo, ids, rows):
        """Writes the rows of these experts' routes; bool [routes]: which."""
        flat, top_k = ids.view(-1), ids.shape[1]
        for e in range(weight.shape[0]):
            routes = (flat == lo + e).nonzero().view(-1)
            if routes.numel() == 0:
                continue
            act = ref.Rows(rows.codes[routes // top_k], rows.scale[routes // top_k])
            parts = [
                ref.rows(code, ref.rotated_rows(code, act, m), m)
                for m in weight[e].chunk(matrices)
            ]
            out[routes] = torch.cat(parts, -1)
        return (flat >= lo) & (flat < lo + weight.shape[0])

    @torch.inference_mode()
    def test_every_code_alone(self):
        for code, info in FITQ_CODES.items():
            for k, n, matrices in SHAPES:
                signs = torch.rand(k, generator=self.gen, device="cuda") < 0.5
                weight = self._experts(code, k, n, matrices, signs)
                experts = op.ExpertTensors((weight,), (code,), (LO,))
                top_k = TOP_K if matrices == 2 else 1
                for tokens in (1, 66, 400):
                    _, rows, act = self._act(tokens, k, signs)
                    ids = self._ids(tokens, SLOTS, top_k)
                    want = torch.full(
                        (ids.numel(), matrices * n),
                        SENTINEL,
                        device="cuda",
                        dtype=torch.bfloat16,
                    )
                    blank = want.clone()
                    mine = self._expect(want, code, weight, matrices, LO, ids, rows)
                    for wide in op.FITQ_CODES_MMQ_BLOCKS:
                        aligned = moe_align_block_size(
                            ids, wide, SLOTS, pad_expert_ids=True
                        )
                        shape = (top_k, matrices, wide)
                        label = f"{info.name} K={k} T={tokens} {wide} routes a block"
                        got = op.fitq_codes_mmq(
                            act, experts, *aligned, *shape, out=blank.clone()
                        )
                        self.assertTrue(torch.equal(got, want), label)
                    # a caller that keeps a row a cold route
                    compact, sorted_rows, _ = hc._compact_row_map(
                        ids, aligned[0], aligned[2]
                    )
                    got = op.fitq_codes_mmq(
                        act, experts, *aligned, *shape, sorted_rows, out=blank.clone()
                    )
                    at = compact.view(-1)[mine].long()
                    self.assertTrue(
                        torch.equal(got[at], want[mine]), f"{label} compact"
                    )

    def _ggml(self, qtype, rows, k):
        """Random valid packed rows of IQ3_NT and IQ1_KT."""
        size, count = cold_row_bytes(qtype, k), EXPERTS * rows
        w = torch.randint(
            0, 256, (count, size), dtype=torch.uint8, device="cuda", generator=self.gen
        )
        scale = torch.full((count, 1), 1e-4, device="cuda")
        w[:, :4] = scale.view(torch.uint8)
        if qtype == IQ3_NT:
            blocks = k // 128
            w[:, 4 + blocks : (4 + blocks + 2 + 3) // 4 * 4] = 0
            shape = (EXPERTS, 1, 4)
            columns = torch.randint(0, k, shape, device="cuda", generator=self.gen)
            columns = columns.to(torch.int16).expand(EXPERTS, rows, 4)
            w[:, -16:-8] = columns.reshape(count, 4).contiguous().view(torch.uint8)
            exact = torch.randn(count, 4, device="cuda", generator=self.gen) * 2e-2
            w[:, -8:] = exact.bfloat16().view(torch.uint8)
        return w.view(EXPERTS, rows, size)

    @torch.inference_mode()
    def _beside(self, types, wide=64):
        """The tensors in the order of ``types``, an empty slot behind the second."""
        first = [LO + EXPERTS * i + int(i > 1) for i in range(len(types))]
        slots = first[-1] + EXPERTS + 1
        for k, n, matrices in SHAPES[:2]:
            signs = torch.rand(k, generator=self.gen, device="cuda") < 0.5
            weights = [
                self._experts(t, k, n, matrices, signs)
                if t in FITQ_CODES
                else self._ggml(t, matrices * n, k)
                for t in types
            ]
            experts = op.ExpertTensors(weights, tuple(types), first)
            top_k = TOP_K if matrices == 2 else 1
            for tokens in (66, 400):
                x, rows, act = self._act(tokens, k, signs)
                ids = self._ids(tokens, slots, top_k)
                flat = ids.view(-1)
                aligned = moe_align_block_size(ids, wide, slots, pad_expert_ids=True)
                shape = (top_k, matrices, wide)
                want = torch.full(
                    (ids.numel(), matrices * n),
                    SENTINEL,
                    device="cuda",
                    dtype=torch.bfloat16,
                )
                blank, live = want.clone(), torch.zeros_like(flat, dtype=torch.bool)
                for t, w, lo in zip(types, weights, first):
                    if t in FITQ_CODES:
                        live |= self._expect(want, t, w, matrices, lo, ids, rows)
                        continue
                    span = (lo, lo + EXPERTS)
                    gguf_moe_mmq_staged(
                        x,
                        w,
                        *aligned,
                        t,
                        matrices * n,
                        top_k,
                        tokens,
                        wide,
                        expert_range=span,
                        out=want,
                    )
                    live |= (flat >= span[0]) & (flat < span[1])
                label = f"{types} K={k} T={tokens}"
                got = op.fitq_codes_mmq(
                    act, experts, *aligned, *shape, others=x, out=blank.clone()
                )
                self.assertTrue(torch.equal(got, want), label)
                compact, sorted_rows, _ = hc._compact_row_map(
                    ids, aligned[0], aligned[2]
                )
                got = op.fitq_codes_mmq(
                    act,
                    experts,
                    *aligned,
                    *shape,
                    sorted_rows,
                    others=x,
                    out=blank.clone(),
                )
                at = compact.view(-1)[live].long()
                self.assertTrue(torch.equal(got[at], want[live]), f"{label} compact")
                # an input buffer with rows that hold nothing
                more = torch.cat([x, torch.full_like(x[:7], float("nan"))])
                got = op.fitq_codes_mmq(
                    RotatedRows(*(torch.cat([a, a[:7]]) for a in act)),
                    experts,
                    *aligned,
                    *shape,
                    others=more,
                    row_count=torch.tensor([tokens], dtype=torch.int32, device="cuda"),
                    out=torch.cat([blank, blank[: 7 * top_k]]),
                )
                same = torch.equal(got[: ids.numel()][live], want[live])
                self.assertTrue(same, f"{label} counted")

    def test_several_codes(self):
        self._beside((1106, 1107, 1110, 1112))

    def test_codes_beside_ggml_types(self):
        self._beside((IQ3_NT, 1106, IQ1_KT, 1112))

    def test_refusals(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            op._jit_fitq_codes_mmq_module(64, (IQ3_NT,))
        with self.assertRaisesRegex(ValueError, "routes a block"):
            op._jit_fitq_codes_mmq_module(16, (IQ3_NT, 1112))
        with self.assertRaisesRegex(ValueError, "at least one"):
            op._jit_fitq_codes_mmq_module(64, (1020,))


if __name__ == "__main__":
    unittest.main()
