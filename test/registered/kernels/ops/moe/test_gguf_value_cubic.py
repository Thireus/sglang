"""The computed int8 values of IQ5_K (140), IQ6_K (141) and IQ5_KS (152).

The kernels of these types compute a code's value (iqk_value_cubic.cuh) where the ones
ported from ik_llama.cpp read a table in global memory. The value must be the table's
own entry, on every kernel that serves the type.

* Every entry: a constructed expert whose 256 rows put every code at every one of the 256
  values of a block with the offset bit set and unset, multiplied by the unit rows, so that
  each output is one entry. The expected values are written out below: a comparison of two
  kernels that share a wrong value would pass.
* Random packed rows, a short last tile and inactive routes: the vector and the 16-route
  MMQ kernels against their builds without the new headers, bit for bit.
* Only the modules of the three types list the headers: the sources of the other types'
  modules, and so their cached builds, do not change.
"""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from sglang.kernels.ops.moe import gguf_moe_mmq as mmq_ops
from sglang.kernels.ops.moe import gguf_moe_vec as vec_ops
from sglang.kernels.ops.moe import gguf_value_cubic as cubic
from sglang.kernels.ops.moe.gguf_moe_mmq_staged import (
    gguf_moe_mmq_staged,
    gguf_moe_mmq_staged_blocks,
)
from sglang.kernels.ops.moe.gguf_moe_mmq_wide import (
    GGUF_MOE_MMQ_WIDE_TYPES,
    gguf_moe_mmq_wide,
)
from sglang.kernels.ops.moe.gguf_moe_vec_multi import (
    GGUF_MOE_VEC_MULTI_TYPES,
    gguf_moe_vec_multi,
)
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="nightly", runner_config="1-gpu-large")

IQ5_K, IQ6_K, IQ5_KS = 140, 141, 152
TYPES = (IQ5_K, IQ6_K, IQ5_KS)
# iq5nl_values and iq6nl_values of ik_llama.cpp: the first half of each table; the second
# is the first plus 2 and plus 1.
IQ5_VALUES = [
    -126, -114, -103, -92, -83, -74, -65, -57, -50, -43, -36, -30, -24, -18, -12, -6,
    -1, 5, 11, 17, 23, 29, 36, 43, 51, 59, 68, 77, 87, 97, 109, 121,
]  # fmt: skip
IQ6_VALUES = [
    -127, -121, -115, -109, -104, -98, -93, -88, -84, -79, -74, -70, -66, -62, -58, -54,
    -51, -47, -44, -40, -37, -34, -31, -28, -25, -22, -19, -16, -13, -11, -8, -5,
    -2, 0, 3, 6, 9, 12, 14, 17, 20, 23, 27, 30, 33, 36, 40, 44,
    47, 51, 55, 59, 63, 68, 72, 77, 82, 87, 92, 98, 103, 109, 115, 121,
]  # fmt: skip
VALUES = {
    IQ5_K: np.array([*IQ5_VALUES, *(v + 2 for v in IQ5_VALUES)]),
    IQ6_K: np.array([*IQ6_VALUES, *(v + 1 for v in IQ6_VALUES)]),
}
VALUES[IQ5_KS] = VALUES[IQ5_K]


def _nibbles(low, high):
    return (low & 15) | ((high & 15) << 4)


def _every_entry(qtype):
    """Packed rows uint8 [256, row bytes] of 256 values with every scale 1, and the table
    index [256, 256] of each value: column j takes every code with both offset bits."""
    codes = len(VALUES[qtype]) // 2
    r, j = np.arange(256)[:, None], np.arange(256)[None, :]
    code = np.where(r < 128, r + j, 7 * j + 3 * r) % codes
    # one offset bit a 32 values (IQ5_KS) or a 16: the same for a whole row in the first 128
    # rows, random and then inverted in the others
    subs = 8 if qtype == IQ5_KS else 16
    offset = np.repeat((r // codes) % 2, subs, 1)
    offset[128:192] = np.random.default_rng(5).integers(0, 2, (64, subs))
    offset[192:] = 1 - offset[128:192]
    index = code + codes * np.repeat(offset, 256 // subs, 1)

    if qtype == IQ5_KS:
        rows = np.zeros((256, 4 + 168), np.uint8)
        rows[:, 0:4] = np.frombuffer(np.float32(1).tobytes(), np.uint8)
        rows[:, 4:12] = 128 + offset  # (128 & 254) - 127
        c = code.reshape(256, 4, 2, 32)
        rows[:, 12:140] = _nibbles(c[:, :, 0], c[:, :, 1]).reshape(256, 128)
        for i in range(4):
            high = (c[:, i, 0] >> 4) | ((c[:, i, 1] >> 4) << 1)
            rows[:, 140:172] |= (high << (2 * i)).astype(np.uint8)
        return rows, index

    rows = np.zeros((256, 176 if qtype == IQ5_K else 212), np.uint8)
    rows[:, 0:2] = np.frombuffer(np.float16(1).tobytes(), np.uint8)
    extra = (offset << np.arange(16)).sum(1).astype("<u2")
    rows[:, 2:4] = extra.view(np.uint8).reshape(256, 2)
    # quarter q of 64 values: the low nibbles of 16 bytes for q = 0, 1, their high ones for 2, 3
    c = code.reshape(256, 4, 4, 16)
    low = np.stack([_nibbles(c[:, :, h], c[:, :, h + 2]) for h in (0, 1)], 2)
    if qtype == IQ5_K:
        rows[:, 4:8], rows[:, 8:16] = 0xAA, 0x11  # the 6-bit scale 33, minus 32
        rows[:, 16:144] = low.reshape(256, 128)
        high = np.zeros((256, 2, 16), np.uint8)
        for i in range(4):
            for h in (0, 1):
                bits = (c[:, i, h] >> 4) | ((c[:, i, h + 2] >> 4) << 1)
                high[:, h] |= (bits << (2 * i)).astype(np.uint8)
        rows[:, 144:176] = high.reshape(256, 32)
    else:
        rows[:, 4:20] = 1
        rows[:, 20:148] = low.reshape(256, 128)
        high = np.zeros((256, 2, 2, 16), np.uint8)
        for i in range(4):
            for h in (0, 1):
                bits = (c[:, i, h] >> 4) | ((c[:, i, h + 2] >> 4) << 2)
                high[:, i // 2, h] |= (bits << (4 * (i % 2))).astype(np.uint8)
        rows[:, 148:212] = high.reshape(256, 64)
    return rows, index


def _random_rows(qtype, shape, blocks, gen):
    """Random packed rows [*shape, row bytes] of ``blocks`` x 256 values, the scales finite."""
    n = shape[0] * shape[1]
    header, block = (4, 168) if qtype == IQ5_KS else (0, 176 if qtype == IQ5_K else 212)
    rows = torch.randint(
        0,
        256,
        (n, header + blocks * block),
        dtype=torch.uint8,
        device="cuda",
        generator=gen,
    )
    scales = 1 if header else blocks
    d = torch.rand(n, scales, generator=gen, device="cuda") * 2e-3 - 1e-3
    if header:
        rows[:, 0:4] = (d * 0.05).view(torch.uint8)
    else:
        rows.view(n, blocks, block)[..., 0:2] = (
            d.half().view(torch.uint8).view(n, blocks, 2)
        )
    return rows.view(*shape, -1)


def _kernels(qtype):
    """name -> call(x, w, ids, rows of w, top_k) of every kernel the type has."""

    def vec(x, w, ids, n, top_k):
        return vec_ops.gguf_moe_a8_vec(x, w, ids, top_k, qtype, n, x.shape[0])

    def aligned(op, block, **kw):
        def call(x, w, ids, n, top_k):
            routes = moe_align_block_size(ids, block, w.shape[0], pad_expert_ids=True)
            return op(x, w, *routes, qtype, n, top_k, x.shape[0], block, **kw)

        return call

    calls = {"vec": vec, "mmq": aligned(mmq_ops.gguf_moe_mmq, 16)}
    if qtype in GGUF_MOE_VEC_MULTI_TYPES:
        for routes in (2, 4, 8):
            calls[f"vec {routes} routes"] = aligned(gguf_moe_vec_multi, routes)
    if qtype in GGUF_MOE_MMQ_WIDE_TYPES:
        calls["wide"] = aligned(gguf_moe_mmq_wide, 64)
    for block in gguf_moe_mmq_staged_blocks(qtype):
        calls[f"staged {block}"] = aligned(gguf_moe_mmq_staged, block)
    return calls


@unittest.skipUnless(torch.cuda.is_available(), "the GGUF kernels need a CUDA device")
class TestGgufValueCubic(CustomTestCase):
    @torch.inference_mode()
    def test_every_entry(self):
        # a unit row times 127 / 128: its Q8_1 row is one 127 with the scale 2^-7
        x = (torch.eye(256, device="cuda") * (127 / 128)).bfloat16()
        ids = torch.zeros(256, 1, dtype=torch.int32, device="cuda")
        for qtype in TYPES:
            rows, index = _every_entry(qtype)
            entries = len(VALUES[qtype])
            seen = np.zeros((256, entries), bool)
            seen[np.arange(256)[None, :].repeat(256, 0), index] = True
            self.assertTrue(seen.all())
            want = VALUES[qtype][index].astype(np.float32) * (127 / 128)
            want = torch.from_numpy(want).bfloat16().T.cuda()
            w = torch.from_numpy(rows).cuda()
            calls = {
                name: lambda call=call: call(x, w[None], ids, 256, 1)
                for name, call in _kernels(qtype).items()
            }
            calls["dense"] = lambda: mmq_ops.gguf_mmq_matmul(x, w, qtype, 64)
            calls["dense rows"] = lambda: vec_ops.gguf_vec_rows_matmul(x[:8], w, qtype)
            for name, call in calls.items():
                with self.subTest(type=qtype, kernel=name):
                    got = call()
                    self.assertTrue(torch.equal(got, want[: got.shape[0]]))

    @torch.inference_mode()
    def test_bits_of_the_table_builds(self):
        """Random rows: every kernel against the 16-route and the single-route kernel built
        from mmq_id.cuh and moe_vec_iqk.cuh alone, which read the tables."""
        experts, n, k, top_k = 8, 200, 1024, 4
        for qtype in TYPES:
            with patch.object(cubic, "GGUF_VALUE_CUBIC_TYPES", frozenset()):
                tables = {
                    "_jit_gguf_moe_mmq_module": mmq_ops._jit_gguf_moe_mmq_module.__wrapped__(
                        torch.bfloat16, qtype, 16
                    ),
                    "_jit_gguf_moe_vec_module": vec_ops._jit_gguf_moe_vec_module.__wrapped__(
                        torch.bfloat16, qtype
                    ),
                }
            gen = torch.Generator(device="cuda").manual_seed(900 + qtype)
            w = _random_rows(qtype, (experts, n), k // 256, gen)
            for tokens in (1, 6, 150, 600):
                x = torch.randn(tokens, k, generator=gen, device="cuda").bfloat16()
                ids = torch.rand(tokens, experts, generator=gen, device="cuda")
                ids = ids.argsort(1)[:, :top_k].int().contiguous()
                off = torch.rand(tokens, top_k, generator=gen, device="cuda") < 0.1
                ids[off] = -1
                calls = _kernels(qtype)
                want = {}
                for ops, name in ((mmq_ops, "mmq"), (vec_ops, "vec")):
                    jit = f"_jit_gguf_moe_{name}_module"
                    with patch.object(ops, jit, lambda *_, m=tables[jit]: m):
                        want[name] = calls[name](x, w, ids, n, top_k)
                for name, call in calls.items():
                    ref = want["vec" if name.startswith("vec") else "mmq"]
                    with self.subTest(type=qtype, kernel=name, tokens=tokens):
                        got = call(x, w, ids, n, top_k)
                        self.assertTrue(
                            torch.equal(got.view(torch.int16), ref.view(torch.int16))
                        )

    def test_only_the_three_types_list_the_headers(self):
        served = (*mmq_ops.GGUF_MOE_MMQ_TYPES, *mmq_ops.GGUF_MOE_MMQ_CLASSIC_TYPES)
        for qtype in served:
            for sources in (cubic.gguf_mmq_sources, cubic.gguf_vec_sources):
                got = sources(qtype, "moe/kernel.cuh")
                self.assertEqual(got[-1], "moe/kernel.cuh")
                self.assertEqual(len(got), 2 if qtype in TYPES else 1)


if __name__ == "__main__":
    unittest.main()
