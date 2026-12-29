"""IQ1_S_R4, IQ1_M_R4 and Q8_K_R8 rows as the GGUF loader hands them to the kernels.

ik_llama.cpp stores these three types as interleaved groups of 4 or 8 rows.
``split_row_groups`` rewrites a group as its rows one after the other. Checked
here: it is a byte permutation with ``join_row_groups`` as its inverse, a row of
the result depends on that row's values only (rows can be moved and selected),
and decoding the rows straight from ik's field definitions gives the values of
the bit-exact reference on the stored groups. The loader's view of the types
served by dequantising, the switch that names them and its refusals follow.
"""

import os
import unittest

import numpy as np

from sglang.srt.environ import envs
from sglang.srt.model_loader.gguf_ik import types as T
from sglang.srt.model_loader.gguf_ik.rowgroups import (
    join_row_groups,
    split_row_groups,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kernels import ggml_quant_reference as ref
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

F32 = np.float32
GROUP_IDS = {name: int(T.BY_NAME[name]) for name in T.ROW_GROUPS}


def f16(b):
    return np.ascontiguousarray(b).view("<f2").astype(F32)[..., 0]


def decode_row(name: str, row: np.ndarray, k: int) -> np.ndarray:
    """One self-contained row -> float32 [k], from ik's field definitions."""
    grid = ref._grid("IQ1_S")
    y = np.empty(k, F32)
    if name == "Q8_K_R16":  # [float d][256 unsigned codes]: fma(d, u, -128 d)
        blk = row.reshape(k // 256, 260)
        d = blk[:, 0:4].copy().view("<f4")
        m = (F32(-128.0) * d).astype(np.float64)
        return (d.astype(np.float64) * blk[:, 4:] + m).astype(F32).reshape(k)
    if name == "IQ3_KS_R16":  # float d, then IQ3_KS's blocks
        d = row[0:4].copy().view("<f4")[0]
        return ref._iq3_ks(row[4:].reshape(1, k // 256, 102), d, False).reshape(k)
    if name == "Q8_K_R8":
        blk = row.reshape(k // 256, 258)
        for b in range(k // 256):
            y[256 * b : 256 * b + 256] = f16(blk[b, 0:2]) * blk[b, 2:].view(
                np.int8
            ).astype(F32)
        return y
    d = f16(row[0:2])
    blk = row[2:].reshape(k // 32, 6 if name == "IQ1_S_R4" else 7)
    for b in range(k // 32):
        if name == "IQ1_S_R4":
            qh = int(blk[b, 4]) | (int(blk[b, 5]) << 8)
            dl = d * F32(2 * ((qh >> 12) & 7) + 1)
            delta = F32(-0.125 if qh & 0x8000 else 0.125)
            for i in range(4):
                idx = int(blk[b, i]) | (((qh >> (3 * i)) & 7) << 8)
                y[32 * b + 8 * i : 32 * b + 8 * i + 8] = dl * (grid[idx] + delta)
        else:
            sc = int(blk[b, 6])
            for i in range(2):
                dl = d * F32((sc >> 4) if i else (sc & 15))
                qh = int(blk[b, 4 + i])
                for h in range(2):
                    hi = ((qh & 0x70) << 4) if h else ((qh & 0x07) << 8)
                    delta = F32(-0.125 if qh & (0x80 if h else 0x08) else 0.125)
                    o = 32 * b + 16 * i + 8 * h
                    y[o : o + 8] = dl * (grid[int(blk[b, 2 * i + h]) | hi] + delta)
    return y


class TestRowGroups(CustomTestCase):
    def test_split_is_a_byte_permutation_with_an_inverse(self):
        rng = np.random.default_rng(0)
        for name, group in T.ROW_GROUPS.items():
            t = T.BY_NAME[name]
            for k in (256, 1280):
                rb = T.row_size(t, k)
                stored = rng.integers(0, 256, (3, 2 * group, rb), dtype=np.uint8)
                rows = split_row_groups(t, stored)
                self.assertEqual(rows.shape, stored.shape)
                self.assertFalse(np.array_equal(rows, stored))
                np.testing.assert_array_equal(join_row_groups(t, rows), stored)
                np.testing.assert_array_equal(
                    split_row_groups(int(t), join_row_groups(t, stored)), stored
                )
                # every byte of a group lands in exactly one place of its rows
                # (IQ3_KS_R16 moves bits: rowgroups checks its map is a permutation)
                if name == "IQ3_KS_R16":
                    continue
                one = np.arange(group * rb, dtype=np.int64)
                tag = (one % 251).astype(np.uint8).reshape(group, rb)
                np.testing.assert_array_equal(
                    np.sort(split_row_groups(t, tag).reshape(-1)),
                    np.sort(tag.reshape(-1)),
                )

    def test_rows_decode_to_the_reference(self):
        rng = np.random.default_rng(1)
        for name, group in T.ROW_GROUPS.items():
            with self.subTest(name):
                tid, k = GROUP_IDS[name], 512
                stored = ref.random_rows(tid, 2 * group, k, rng)
                want = ref.dequantize(tid, stored, k)
                rows = split_row_groups(tid, stored)
                for r in range(2 * group):
                    got = decode_row(name, rows[r], k)
                    self.assertTrue(
                        np.array_equal(got.view(np.uint32), want[r].view(np.uint32)),
                        f"{name} row {r}",
                    )

    def test_a_row_is_self_contained(self):
        """Rows of two groups can be mixed: each keeps the values it had."""
        rng = np.random.default_rng(2)
        for name, group in T.ROW_GROUPS.items():
            with self.subTest(name):
                tid, k = GROUP_IDS[name], 256
                a = ref.random_rows(tid, group, k, rng)
                b = ref.random_rows(tid, group, k, rng)
                va, vb = ref.dequantize(tid, a, k), ref.dequantize(tid, b, k)
                rows = split_row_groups(tid, a)
                pick = rng.random(group) < 0.5
                pick[0], pick[1] = True, False
                rows[pick] = split_row_groups(tid, b)[pick]
                mixed = ref.dequantize(tid, join_row_groups(tid, rows), k)
                want = np.where(pick[:, None], vb, va)
                self.assertTrue(
                    np.array_equal(mixed.view(np.uint32), want.view(np.uint32))
                )

    def test_refusals(self):
        with self.assertRaisesRegex(T.GGMLTypeError, "not stored as interleaved"):
            split_row_groups(T.BY_NAME["IQ4_KS"], np.zeros((4, 140), np.uint8))
        with self.assertRaisesRegex(T.GGMLTypeError, "whole groups of 4 rows"):
            split_row_groups(T.BY_NAME["IQ1_S_R4"], np.zeros((6, 50), np.uint8))
        with self.assertRaisesRegex(T.GGMLTypeError, "whole groups of 8 rows"):
            split_row_groups(T.BY_NAME["Q8_K_R8"], np.zeros((8, 259), np.uint8))

    def test_a_tensor_is_refused_by_its_name(self):
        """In the loader's first pass (``served_type``), before a tensor is handed on."""
        from types import SimpleNamespace

        from sglang.srt.model_loader.gguf_ik import served_type

        def tensor(name, *shape):
            return SimpleNamespace(
                name="blk.0.ffn_up.weight", tensor_type=T.BY_NAME[name], shape=shape
            )

        for name, group in T.ROW_GROUPS.items():
            for shape in ((512, 2 * group), (512, group, 3)):
                self.assertEqual(served_type(tensor(name, *shape)).name, name)
            for shape in ((512, group + 1), (512, group // 2, 2), (512,)):
                with self.assertRaisesRegex(
                    T.GGMLTypeError,
                    f"blk.0.ffn_up.weight: type {name} .*groups of {group},",
                ):
                    served_type(tensor(name, *shape))
        for name in (
            "Q8_K_R16",
            "IQ3_KS_R16",
        ):  # ik takes such rows, the kernels do not
            with self.assertRaisesRegex(T.GGMLTypeError, "whole blocks of 256 values"):
                served_type(tensor(name, 288, 16))


class TestDequantSwitch(CustomTestCase):
    def test_every_dequant_type_is_in_the_reference(self):
        for tid in T.GGUF_DEQUANT_IDS:
            t, q = T.BY_ID[tid], ref.TYPES[tid]
            self.assertEqual(
                (t.name, t.blck_size, t.type_size, t.row_meta),
                (q.name, q.block, q.block_bytes, q.header),
            )
            self.assertEqual(q.rows, T.ROW_GROUPS.get(t.name, 1))
        self.assertFalse(T.GGUF_DEQUANT_IDS & T.GGUF_SERVED_IDS)
        self.assertEqual(set(T.ROW_GROUPS), set(T.NOT_REPACKS))

    def test_kernel_table_matches(self):
        try:
            from sglang.kernels.ops.quantization.gguf_dequantize import (
                GGUF_DEQUANTIZE_TYPES,
            )
        except ImportError as e:  # pragma: no cover - kernels missing on this host
            self.skipTest(f"the kernel module does not import here: {e}")
        self.assertEqual(set(GGUF_DEQUANTIZE_TYPES), set(T.GGUF_DEQUANT_IDS))
        for tid, row in GGUF_DEQUANTIZE_TYPES.items():
            t = T.BY_ID[tid]
            self.assertEqual(row, (t.name, t.blck_size, t.type_size, t.row_meta))

    def test_switch(self):
        iq3ks, q6 = T.BY_NAME["IQ3_KS"], T.BY_NAME["Q6_0"]
        self.assertEqual(T.dequant_served_ids(), T.GGUF_DEQUANT_IDS)
        self.assertTrue(T.served_today(iq3ks))
        with envs.SGLANG_GGUF_DEQUANT_TYPES.override("none"):
            self.assertEqual(T.dequant_served_ids(), frozenset())
            self.assertFalse(T.served_today(iq3ks))
            self.assertTrue(T.served_today(T.BY_NAME["Q4_K"]))
            msg = T.why_not_served(iq3ks)
            self.assertIn("dequantising on the GPU", msg)
            self.assertIn("SGLANG_GGUF_DEQUANT_TYPES='none'", msg)
        with envs.SGLANG_GGUF_DEQUANT_TYPES.override("iq3_ks, IQ2_KL"):
            self.assertEqual(T.dequant_served_ids(), {156, 157})
            self.assertTrue(T.served_today(iq3ks))
            self.assertFalse(T.served_today(q6))
            self.assertIn("leaves it out", T.why_not_served(T.BY_NAME["Q6_0_R4"]))
        with envs.SGLANG_GGUF_DEQUANT_TYPES.override("IQ3_KS,Q4_K"):
            with self.assertRaisesRegex(T.GGMLTypeError, "'Q4_K' is not a type served"):
                T.dequant_served_ids()


class TestNativeSwitch(CustomTestCase):
    """The types with matmul kernels of their own beside their dequantise path."""

    def test_native_types_keep_their_dequantise_path(self):
        # the layer kinds and shapes without a kernel fall back to it
        self.assertTrue(T.GGUF_NATIVE_IDS <= T.GGUF_DEQUANT_IDS)
        # each is a cold type too, but the ones served in the GGUF model path only
        self.assertTrue(
            T.GGUF_NATIVE_IDS - T.GGUF_ONLY_NATIVE_IDS <= T.HOTCOLD_COLD_IDS
        )
        self.assertTrue(T.GGUF_ONLY_NATIVE_IDS <= T.GGUF_NATIVE_IDS)
        self.assertFalse(T.GGUF_ONLY_NATIVE_IDS & T.HOTCOLD_COLD_IDS)
        self.assertEqual(
            {T.BY_ID[i].name for i in T.GGUF_NATIVE_IDS},
            {"IQ2_K", "IQ3_KS", "IQ2_KL", "IQ1_KT", "IQ2_KT", "IQ3_KT"}
            | {"IQ3_K", "IQ4_K", "IQ5_K", "IQ6_K"}
            | {"TQK6", "TQK7", "TQ2_T", "TQP5", "TQP6", "TQP7"}
            | {"IQ4_KS", "IQ2_KS", "IQ4_KSS", "IQ5_KS", "IQ4_KT"}
            | {"MXFP4", "NVFP4_KS"}
            | {"Q6_0", "Q8_KV"}
            | {"Q2_0", "PQ2_0"}
            | {"IQ1_S_R4", "IQ1_M_R4", "Q8_K_R8"}
            | {"Q8_K_R16", "IQ3_KS_R16"}
            | {"IQ1_BN", "IQ2_BN"}
            | {"IQ4_NT", "IQ3_NT"},
        )

    def test_cold_table_matches(self):
        from sglang.srt.model_loader.hotcold_manifest import (
            COLD_GGML_TYPES,
            COLD_NT_TYPES,
            cold_row_bytes,
        )

        # the nibble trellis types: rows of another layout, with their exact columns
        self.assertEqual(
            set(COLD_GGML_TYPES) | set(COLD_NT_TYPES), set(T.HOTCOLD_COLD_IDS)
        )
        for tid, (meta, block) in COLD_GGML_TYPES.items():
            t = T.BY_ID[tid]
            # the table's block is 256 values: one K block, or eight blocks of 32
            self.assertEqual(256 % t.blck_size, 0)
            per256 = t.type_size * (256 // t.blck_size)
            self.assertEqual((t.row_meta, per256), (meta, block))
            for k in (256, 2304, 5120):
                self.assertEqual(cold_row_bytes(tid, k), T.row_size(t, k))

    def test_kernel_tables_match(self):
        try:
            from sglang.kernels.ops.moe.gguf_moe_mmq import (
                GGUF_MOE_MMQ_NT_TYPES,
                GGUF_MOE_MMQ_TYPES,
            )
            from sglang.kernels.ops.moe.gguf_moe_vec import (
                GGUF_MOE_VEC_IK_TYPES,
                GGUF_MOE_VEC_NT_TYPES,
                gguf_moe_vec_nt_row_bytes,
            )
        except ImportError as e:  # pragma: no cover - kernels missing on this host
            self.skipTest(f"the kernel modules do not import here: {e}")
        # the nibble trellis types: tables of their own (rows of another layout)
        for tid, code in GGUF_MOE_VEC_NT_TYPES.items():
            t = T.BY_ID[tid]
            self.assertIn(tid, T.GGUF_NATIVE_IDS)
            self.assertIn(tid, GGUF_MOE_MMQ_NT_TYPES)
            self.assertEqual(code, T.NT_TYPES[t.name])
            for k in (256, 2304, 5120):
                self.assertEqual(
                    gguf_moe_vec_nt_row_bytes(tid, k), T.served_row_size(t, k)
                )
        for tid in T.GGUF_NATIVE_IDS - set(GGUF_MOE_VEC_NT_TYPES):
            self.assertIn(tid, GGUF_MOE_VEC_IK_TYPES)
            self.assertIn(tid, GGUF_MOE_MMQ_TYPES)

        def per_256_values(t):
            if t.name == "IQ3_KS_R16":  # 12.75 bytes a 32 values, type_size rounds up
                return T.row_size(t, 512) - T.row_size(t, 256)
            return t.type_size * (256 // t.blck_size)

        for tid, (meta, block, alignment) in GGUF_MOE_VEC_IK_TYPES.items():
            t = T.BY_ID[tid]
            per256 = per_256_values(t)
            self.assertEqual((t.row_meta, per256), (meta, block))
            for k in (
                256,
                2304,
                5120,
            ):  # every row starts on the address its kernel loads from
                self.assertEqual(T.row_size(t, k) % alignment, 0)
        for tid, row in GGUF_MOE_MMQ_TYPES.items():
            t = T.BY_ID[tid]
            self.assertEqual(row, (t.row_meta, per_256_values(t)))

    def test_switch(self):
        self.assertEqual(T.native_served_ids(), T.GGUF_NATIVE_IDS)
        with envs.SGLANG_GGUF_NATIVE_TYPES.override("none"):
            self.assertEqual(T.native_served_ids(), frozenset())
            # the loader's gate is the other switch: the types still load
            self.assertTrue(T.served_today(T.BY_NAME["IQ3_KS"]))
        with envs.SGLANG_GGUF_NATIVE_TYPES.override("iq3_ks, IQ2_K"):
            self.assertEqual(T.native_served_ids(), {156, 137})
        with envs.SGLANG_GGUF_NATIVE_TYPES.override("IQ3_K, iq6_k"):
            self.assertEqual(T.native_served_ids(), {138, 141})
        with envs.SGLANG_GGUF_NATIVE_TYPES.override("IQ3_KT"):
            self.assertEqual(T.native_served_ids(), {154})
        with envs.SGLANG_GGUF_NATIVE_TYPES.override("IQ4_KS, iq2_ks"):
            self.assertEqual(T.native_served_ids(), {144, 145})
        with envs.SGLANG_GGUF_NATIVE_TYPES.override("IQ4_KT,IQ5_KS,IQ4_KSS"):
            self.assertEqual(T.native_served_ids(), {155, 152, 146})
        with envs.SGLANG_GGUF_NATIVE_TYPES.override("Q6_0, q8_kv"):
            self.assertEqual(T.native_served_ids(), {133, 151})
        with envs.SGLANG_GGUF_NATIVE_TYPES.override("iq1_s_r4"):
            self.assertEqual(T.native_served_ids(), {219})
        with envs.SGLANG_GGUF_NATIVE_TYPES.override("IQ1_S_R4, iq1_m_r4"):
            self.assertEqual(T.native_served_ids(), {219, 229})
        with envs.SGLANG_GGUF_NATIVE_TYPES.override("q8_k_r8"):
            self.assertEqual(T.native_served_ids(), {399})
        with envs.SGLANG_GGUF_NATIVE_TYPES.override("Q8_K_R16, iq3_ks_r16"):
            self.assertEqual(T.native_served_ids(), {397, 346})
        with envs.SGLANG_GGUF_NATIVE_TYPES.override("iq2_bn, IQ1_BN"):
            self.assertEqual(T.native_served_ids(), {135, 134})
        with envs.SGLANG_GGUF_NATIVE_TYPES.override("IQ3_KS,Q4_K"):
            with self.assertRaisesRegex(
                T.GGMLTypeError, "'Q4_K' is not a type with matmul kernels"
            ):
                T.native_served_ids()


def kernel_form(name: str, row: np.ndarray, k: int):
    """One self-contained row as the matmul kernels multiply it (iqk_types.cuh): the
    int8 value of every weight and the fp32 scale it is multiplied by, [k] each."""
    grid = ref._grid("IQ1_S").astype(np.int64)
    if name == "IQ1_S_R4":
        d = f16(row[0:2])
        blk = row[2:].reshape(k // 32, 6).astype(np.int64)
        qh = blk[:, 4] | (blk[:, 5] << 8)
        idx = blk[:, 0:4] | (((qh[:, None] >> (3 * np.arange(4))) & 7) << 8)
        # 8 g + 1 or 8 g - 1 eighths, the eighth in the scale
        values = 8 * grid[idx] + np.where(qh & 0x8000, -1, 1)[:, None, None]
        scales = F32(0.125) * d * (2 * ((qh >> 12) & 7) + 1).astype(F32)
        return values.reshape(k), np.repeat(scales.astype(F32), 32)
    if name == "IQ1_M_R4":
        d = f16(row[0:2])
        blk = row[2:].reshape(k // 32, 7).astype(np.int64)
        qs = blk[:, 0:4].reshape(-1, 2, 2)  # [block, run of 16, group of 8]
        qh = blk[:, 4:6]  # [block, run]
        high = np.stack([(qh & 0x07) << 8, (qh & 0x70) << 4], -1)
        minus = np.stack([qh & 0x08, qh & 0x80], -1) != 0
        values = 8 * grid[qs | high] + np.where(minus, -1, 1)[..., None]
        nibble = np.stack([blk[:, 6] & 15, blk[:, 6] >> 4], -1)  # [block, run]
        scales = F32(0.125) * d * nibble.astype(F32)
        return values.reshape(k), np.repeat(scales.astype(F32).reshape(-1), 16)
    if name == "Q8_K_R8":
        blk = row.reshape(k // 256, 258)
        values = np.ascontiguousarray(blk[:, 2:]).view(np.int8).astype(np.int64)
        return values.reshape(k), np.repeat(f16(blk[:, 0:2]), 256)
    if name == "Q8_K_R16":  # the code minus 128: the byte with its top bit flipped
        blk = row.reshape(k // 256, 260)
        values = np.ascontiguousarray(blk[:, 4:] ^ 0x80).view(np.int8).astype(np.int64)
        d = np.ascontiguousarray(blk[:, 0:4]).view("<f4").reshape(-1)
        return values.reshape(k), np.repeat(d, 256)
    if name == "IQ3_KS_R16":  # a float, then IQ3_KS's blocks of 102 bytes
        d = np.ascontiguousarray(row[0:4]).view("<f4")[0]
        blk = row[4:].reshape(k // 256, 102).astype(np.int64)
        extra = blk[:, 0:1] | (blk[:, 1:2] << 8)
        sub = np.arange(8)  # the eight runs of 32 values
        low = (blk[:, 2 + sub % 4] >> (4 * (sub // 4))) & 15
        ls = (low | (((extra >> sub) & 1) << 4)) - 16
        page = (extra >> (8 + sub)) & 1
        ql = blk[:, 6:70].reshape(-1, 2, 32)[:, sub // 4] >> (2 * (sub % 4))[:, None]
        qh = blk[:, None, 70:102] >> sub[:, None]
        code = (ql & 3) | ((qh & 1) << 2) | (page[..., None] << 3)
        values = ref.IQ3NL[code].astype(np.int64)
        return values.reshape(k), np.repeat(
            (d * ls.astype(F32)).astype(F32).reshape(-1), 32
        )
    if name == "IQ2_BN":
        d = np.ascontiguousarray(row[0:4]).view("<f4")[0]
        blk = row[4:].reshape(k // 64, 16).astype(np.int64)
        # the four bit pairs of byte j are the values j, j + 16, j + 32 and j + 48
        values = np.stack([((blk >> (2 * q)) & 3) - 1 for q in range(4)], 1)
        return values.reshape(k), np.full(k, d, F32)
    if name == "IQ1_BN":
        d = f16(row[0:2])
        blk = row[2:].reshape(k // 64, 13).astype(np.int64)
        mult = np.array([81, 27, 9, 3, 1])
        t = (blk[:, :12, None] * mult) & 0xFF  # five digits a byte
        runs = (((t + (t >> 1)) >> 7) - 1).reshape(-1, 4, 15)
        e = (blk[:, 12:13] * mult[:4]) & 0xFF  # the 16th value of each run
        last = ((e + (e >> 1)) >> 7) - 1
        values = np.concatenate([runs, last[..., None]], -1)
        return values.reshape(k), np.full(k, d, F32)
    raise KeyError(name)


class TestKernelForm(CustomTestCase):
    """The matmul kernels of these types multiply an int8 value by an fp32 scale. That
    form, decoded here from the rows the loader hands on, is the reference's dequantised
    value of every weight bit for bit, and ik_llama.cpp's own when IK_LIBGGML names its
    library."""

    NAMES = ("IQ1_S_R4", "IQ1_M_R4", "Q8_K_R8", "IQ2_BN", "IQ1_BN")
    NAMES += ("Q8_K_R16", "IQ3_KS_R16")

    def test_scale_times_int8_is_the_dequantised_value(self):
        rng = np.random.default_rng(3)
        lib = ref.LibGGML() if os.environ.get(ref.LIB_ENV) else None
        for name in self.NAMES:
            t = T.BY_NAME[name]
            tid = int(t)
            for k in (256, 2304):
                stored = ref.random_rows(tid, 16, k, rng)
                want = ref.dequantize(tid, stored, k)
                if lib is not None:
                    # ik's functions return the ternary types' codes without the row scale
                    bn = name in ("IQ1_BN", "IQ2_BN")
                    ours = (
                        ref.dequantize(tid, stored, k, bn_unscaled=True) if bn else want
                    )
                    theirs = lib.dequant(tid, stored, k)
                    self.assertTrue(
                        np.array_equal(theirs.view(np.uint32), ours.view(np.uint32)),
                        f"{name} K={k} against libggml",
                    )
                rows = split_row_groups(t, stored) if name in T.ROW_GROUPS else stored
                for r in range(16):
                    values, scales = kernel_form(name, rows[r], k)
                    self.assertTrue(-128 <= values.min() and values.max() <= 127)
                    got = (scales * values.astype(F32)).astype(F32)
                    if name == "Q8_K_R16":  # ik's fused multiply-add gives +0 there
                        got = got + F32(0)
                    self.assertTrue(
                        np.array_equal(got.view(np.uint32), want[r].view(np.uint32)),
                        f"{name} K={k} row {r}",
                    )


if __name__ == "__main__":
    unittest.main()
