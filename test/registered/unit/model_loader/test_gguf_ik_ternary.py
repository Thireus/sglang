"""The 2-bit, 1-bit and base-3 ik_llama.cpp types: read, written again in a served type, exact.

Q2_0, PQ2_0, Q1_0_G128, PTQ1_0, their 8-row repacks and I2_S are decoded at load
and written as IQ2_BN / IQ1_BN (rows of one scale) or Q2_0 / PQ2_0 rows
(gguf_ik/ternary.py). Every weight must keep its value bit for bit: against a
plain per-value transcription of ik's CPU dequantisers here, and against ik's
library itself when IK_LIBGGML names it. Ids 142 and 143 are read after a size
check (they meant IQ2_TN / IQ1_TN in older ik trees), I2_S tensors are sized
with their trailing scale, and a file of Hadamard-rotated weights is refused
while SGLang has no code to undo the rotation.
"""

import ctypes
import os
import struct
import tempfile
import types as pytypes
import unittest

import numpy as np

from sglang.srt.model_loader.gguf_ik import (
    GGMLTypeError,
    IkGGUFReader,
    served_tensor,
    served_type,
)
from sglang.srt.model_loader.gguf_ik import ternary as TR
from sglang.srt.model_loader.gguf_ik import types as T
from sglang.srt.model_loader.weight_utils import gguf_quant_weights_iterator
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kernels import ggml_quant_reference as ref
from sglang.test.kernels import ggml_quant_reference_ternary as xr
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

F32 = np.float32
LIB = os.environ.get(ref.LIB_ENV)
SOURCES = ("Q2_0", "PQ2_0", "Q1_0_G128", "PTQ1_0")
SOURCES_R8 = ("Q2_0_R8", "PQ2_0_R8", "Q1_0_G128_R8", "PTQ1_0_R8")
ALIGN = 32


def bits(a):
    return np.ascontiguousarray(a, F32).view(np.uint32)


def f16(b):
    return float(np.frombuffer(bytes(b), "<f2")[0])


def trit(q: int, n: int) -> int:
    return ((((q * 3**n) & 0xFF) * 3) >> 8) - 1


# ------------------------------------------------------------------ ik's loops, one value at a time
def ik_row(name: str, rows: np.ndarray, r: int, k: int) -> np.ndarray:
    """Row r of a source tensor (rows uint8 [n, row_bytes]) as ik's CPU dequantiser writes it."""
    y = np.empty(k, F32)
    if name in ("Q2_0", "PQ2_0", "Q1_0_G128", "PTQ1_0"):
        size, blk = {"Q2_0": (18, 64), "PQ2_0": (34, 128), "Q1_0_G128": (18, 128), "PTQ1_0": (28, 128)}[name]  # fmt: skip
        for b in range(k // blk):
            x = rows[r, b * size : (b + 1) * size]
            if name == "PTQ1_0":
                d = F32(f16(x[26:28]))
                vals = []
                for j, c in ((0, 16), (16, 8)):
                    for n in range(5):
                        vals += [trit(int(x[j + m]), n) for m in range(c)]
                for n in range(4):
                    vals += [trit(int(x[24 + h]), n) for h in range(2)]
                y[b * blk : (b + 1) * blk] = [F32(v) * d for v in vals]
                continue
            d = F32(f16(x[0:2]))
            for j in range(blk):
                if name == "Q1_0_G128":
                    y[b * blk + j] = d if (x[2 + j // 8] >> (j % 8)) & 1 else -d
                else:
                    y[b * blk + j] = (
                        F32(((int(x[2 + j // 4]) >> (2 * (j % 4))) & 3) - 1) * d
                    )
        return y
    g, kk = divmod(r, 8)
    grp = rows[8 * g : 8 * g + 8].reshape(-1)
    size = {"Q2_0_R8": 144, "PQ2_0_R8": 272, "Q1_0_G128_R8": 144, "PTQ1_0_R8": 224}[
        name
    ]
    blk = 64 if name == "Q2_0_R8" else 128
    for b in range(k // blk):
        x = grp[b * size : (b + 1) * size]
        d = F32(f16(x[2 * kk : 2 * kk + 2]))
        qs = x[16:]
        o = b * blk
        if name == "Q2_0_R8":  # dequantize_row_q2_0_r8
            for p in range(2):
                for i in range(4):
                    b1, b2 = (
                        int(qs[64 * p + 4 * kk + i]),
                        int(qs[64 * p + 32 + 4 * kk + i]),
                    )
                    for t in range(4):
                        y[o + 32 * p + 4 * t + i] = d * F32(((b1 >> 2 * t) & 3) - 1)
                        y[o + 32 * p + 16 + 4 * t + i] = d * F32(
                            ((b2 >> 2 * t) & 3) - 1
                        )
        elif name == "PQ2_0_R8":  # dequantize_row_pq2_0_r8
            for ib32 in range(4):
                for l in (0, 4):
                    for i in range(4):
                        q = int(qs[64 * ib32 + 32 * (l // 4) + 4 * kk + i])
                        for s in range(4):
                            y[o + 32 * ib32 + 4 * l + i + 4 * s] = d * F32(
                                ((q >> 2 * s) & 3) - 1
                            )
        elif name == "Q1_0_G128_R8":  # dequantize_row_q1_0_g128_r8
            for l in range(4):
                for i in range(4):
                    for j in range(4):
                        q = int(qs[32 * l + 4 * kk + j])
                        y[o + 32 * l + 8 * i + j] = d if q & (1 << 2 * i) else -d
                        y[o + 32 * l + 8 * i + j + 4] = (
                            d if q & (1 << (2 * i + 1)) else -d
                        )
        else:  # dequantize_row_ptq1_0_r8: 16 IQ1_BN blocks, value 4 j + i of row k = code 32 j + 4 k + i
            mult = (81, 27, 9, 3, 1)
            codes = []
            for sub in range(16):
                q = qs[13 * sub : 13 * sub + 13]
                for gg in range(4):
                    for rr in range(16):
                        byte, m = (
                            (int(q[3 * gg + rr // 5]), mult[rr % 5])
                            if rr < 15
                            else (int(q[12]), mult[gg])
                        )
                        v = (byte * m) & 0xFF
                        codes.append(((v * 3) >> 8) - 1)
            for j in range(32):
                for i in range(4):
                    y[o + 4 * j + i] = d * F32(codes[32 * j + 4 * kk + i])
    return y


def tensor(tid, data, ne, name="blk.0.ffn_up.weight"):
    return pytypes.SimpleNamespace(
        name=name, tensor_type=T.BY_ID[tid], shape=np.array(ne), data=data,
        data_offset=0, n_bytes=data.size,
    )  # fmt: skip


def served_values(st, rows, k):
    return ref.dequantize(int(st), rows.reshape(-1, rows.shape[-1]), k)


class TestReencodeExact(CustomTestCase):
    def test_every_source_one_scale_and_mixed(self):
        rng = np.random.default_rng(42)
        n, k = 16, 256
        for name in SOURCES + SOURCES_R8:
            tid = int(T.BY_NAME[name])
            for one in (True, False):
                with self.subTest(name, one_scale=one):
                    rows = xr.random_source(name, n, k, rng, one)
                    st, out = TR.recode(T.BY_ID[tid], tensor(tid, rows, [k, n]))
                    want = "Q2_0" if name.startswith("Q2_0") else "PQ2_0"
                    if one:
                        want = "IQ1_BN" if name.startswith("PTQ1_0") else "IQ2_BN"
                    self.assertEqual(st.name, want)
                    self.assertEqual(out.shape, (n, T.served_row_size(st, k)))
                    got = served_values(st, out, k)
                    for r in range(n):
                        self.assertTrue(
                            np.array_equal(
                                bits(got[r]), bits(ik_row(name, rows, r, k))
                            ),
                            f"row {r}",
                        )

    def test_i2s(self):
        rng = np.random.default_rng(36)
        n, k = 4, 256
        data = xr.random_i2s(n * k, rng)
        st, out = TR.recode(T.BY_ID[36], tensor(36, data, [k, n]))
        self.assertEqual(st.name, "IQ2_BN")
        x = data[: n * k // 4].reshape(-1, 32)
        d = F32(np.frombuffer(data[n * k // 4 : n * k // 4 + 4].tobytes(), "<f4")[0])
        want = np.empty(n * k, F32)
        for ib in range(x.shape[0]):  # dequantize_row_ms_i2s
            for ig in range(4):
                for j in range(32):
                    want[128 * ib + 32 * ig + j] = d * F32(
                        ((int(x[ib, j]) >> (6 - 2 * ig)) & 3) - 1
                    )
        self.assertTrue(
            np.array_equal(bits(served_values(st, out, k)), bits(want.reshape(n, k)))
        )

    def test_signed_zero_scale_is_not_one_scale(self):
        rng = np.random.default_rng(0)
        rows = xr.random_source("Q2_0", 2, 128, rng, True)
        rows[0, 0:2] = [0, 0]
        rows[0, 18:20] = [0, 0x80]  # -0.0 beside +0.0: values differ in sign
        st, _ = TR.recode(T.BY_ID[42], tensor(42, rows, [128, 2]))
        self.assertEqual(st.name, "Q2_0")

    def test_refusals(self):
        rng = np.random.default_rng(1)
        rows = xr.random_source("PQ2_0_R8", 8, 256, rng, False)
        with self.assertRaisesRegex(GGMLTypeError, "whole groups of 8"):
            TR.recode(T.BY_ID[160], tensor(160, rows[:4], [256, 4]))
        data = xr.random_i2s(2 * 3 * 256, rng)
        with self.assertRaisesRegex(GGMLTypeError, "I2_S tensor is a matrix"):
            TR.recode(T.BY_ID[36], tensor(36, data, [256, 2, 3]))


@unittest.skipUnless(LIB, f"set {ref.LIB_ENV} to ik_llama.cpp's libggml.so")
class TestAgainstLibggml(CustomTestCase):
    """ik's own bytes (ggml_quantize_chunk, its repack functions) against its own to_float."""

    @classmethod
    def setUpClass(cls):
        cls.lib = ref.LibGGML(LIB)

    def _fn(self, name):
        f = getattr(self.lib.g, name)
        f.restype = None
        return f

    def _dequant(self, name, rows, k, group):
        rows = np.ascontiguousarray(rows)
        f = self._fn("dequantize_row_" + name)
        f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        y = np.empty((rows.shape[0], k), F32)
        for r in range(0, rows.shape[0], group):
            f(
                rows.ctypes.data + r * rows.shape[1],
                y.ctypes.data + r * k * 4,
                k * group,
            )
        return y

    def _ik_rows(self, name, x):
        base = name.replace("_R8", "")
        if name in ("Q2_0_R8",) or not name.endswith("_R8"):
            return self.lib.quantize(int(T.BY_NAME[name]), x)
        rows = self.lib.quantize(int(T.BY_NAME[base]), x)
        f = self._fn("repack_" + name.lower())
        f.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_bool,
        ]
        out = np.zeros_like(rows)
        f(x.shape[0], x.shape[1], rows.ctypes.data, out.ctypes.data, False)
        return out

    def test_quantiser_rows(self):
        rng = np.random.default_rng(145)
        n, k = 16, 2304
        for name in SOURCES + SOURCES_R8:
            for one in (True, False):
                with self.subTest(name, one_scale=one):
                    blk = 64 if name.startswith("Q2_0") else 128
                    a = np.exp(rng.normal(-4, 0.3, size=(n, 1))).astype(F32)
                    if (
                        one
                    ):  # values in {-a, 0, a} and a in every block: one scale a row
                        x = (rng.integers(-1, 2, size=(n, k)) * a).astype(F32)
                        x[:, ::blk] = a
                        if name.startswith("Q1_0"):
                            x = np.where(
                                rng.integers(0, 2, size=(n, k)) == 1, a, -a
                            ).astype(F32)
                    else:
                        x = (rng.standard_t(3, size=(n, k)) * a).astype(F32)
                    rows = self._ik_rows(name, x)
                    want = self._dequant(
                        name.lower(), rows, k, 8 if name.endswith("_R8") else 1
                    )
                    tid = int(T.BY_NAME[name])
                    st, out = TR.recode(T.BY_ID[tid], tensor(tid, rows, [k, n]))
                    self.assertEqual(st.name in ("Q2_0", "PQ2_0"), not one)
                    self.assertTrue(
                        np.array_equal(bits(served_values(st, out, k)), bits(want))
                    )

    def test_i2s(self):
        rng = np.random.default_rng(9)
        n, k = 32, 2304
        data = xr.random_i2s(n * k, rng)
        want = np.empty(n * k, F32)
        f = self._fn("dequantize_row_ms_i2s")
        f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        f(data.ctypes.data, want.ctypes.data, n * k)
        st, out = TR.recode(T.BY_ID[36], tensor(36, data, [k, n]))
        self.assertTrue(
            np.array_equal(bits(served_values(st, out, k)), bits(want.reshape(n, k)))
        )


# ------------------------------------------------------------------ GGUF files
def _s(x: str) -> bytes:
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, tensors, kv=None):
    """tensors: [(name, ne (ggml order), type id, bytes)]; kv: {key: int (u32)}."""
    kv = dict(kv or {})
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for key, v in kv.items():
        head += _s(key) + struct.pack("<I", 4) + struct.pack("<I", v)
    off, blobs = 0, []
    for name, ne, tid, data in tensors:
        head += (
            _s(name)
            + struct.pack("<I", len(ne))
            + b"".join(struct.pack("<Q", d) for d in ne)
        )
        head += struct.pack("<IQ", tid, off)
        blobs.append(data + b"\0" * (-len(data) % ALIGN))
        off += len(blobs[-1])
    head += b"\0" * (-len(head) % ALIGN)
    with open(path, "wb") as f:
        f.write(head + b"".join(blobs))


class TestFiles(CustomTestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.dir.cleanup()

    def p(self, name):
        return os.path.join(self.dir.name, name)

    def test_ids_142_143_by_size(self):
        rng = np.random.default_rng(3)
        pq = xr.random_source("PQ2_0", 16, 512, rng, False).tobytes()
        pt = xr.random_source("PTQ1_0", 16, 512, rng, True).tobytes()
        write_gguf(
            self.p("a.gguf"),
            [("a.weight", (512, 16), 142, pq), ("b.weight", (512, 16), 143, pt)],
        )
        a, b = IkGGUFReader(self.p("a.gguf")).tensors
        self.assertEqual(
            (served_type(a).name, served_type(b).name), ("PQ2_0", "IQ1_BN")
        )
        # the bytes of IQ2_TN rows (4 + K / 4 a row): the old meaning of 142
        old = bytes(16 * (4 + 512 // 4))
        write_gguf(
            self.p("b.gguf"),
            [("a.weight", (512, 16), 142, old), ("z.weight", (32,), 0, bytes(128))],
        )
        with self.assertRaisesRegex(GGMLTypeError, "a.weight: .*IQ2_TN"):
            IkGGUFReader(self.p("b.gguf"))
        # rows of 256 values: PQ2_0 and IQ2_TN take the same bytes
        same = xr.random_source("PQ2_0", 16, 256, rng, False).tobytes()
        write_gguf(self.p("c.gguf"), [("a.weight", (256, 16), 142, same)])
        with self.assertRaisesRegex(GGMLTypeError, "a.weight: .*same bytes as IQ2_TN"):
            IkGGUFReader(self.p("c.gguf"))

    def test_i2s_tensor_and_weight_iterator(self):
        rng = np.random.default_rng(4)
        n, k = 8, 256
        i2s = xr.random_i2s(n * k, rng)
        q1 = xr.random_source("Q1_0_G128", n, k, rng, True)
        r8 = xr.random_source("PTQ1_0_R8", n, k, rng, False)
        write_gguf(
            self.p("m.gguf"),
            [
                ("blk.0.attn_q.weight", (k, n), 36, i2s.tobytes()),
                ("blk.0.attn_k.weight", (k, n), 41, q1.tobytes()),
                ("blk.0.attn_v.weight", (k, n), 161, r8.tobytes()),
            ],
        )
        rd = IkGGUFReader(self.p("m.gguf"))
        self.assertEqual(rd.tensors[0].n_bytes, n * k // 4 + 32)
        names = {
            "blk.0.attn_q.weight": "q.weight",
            "blk.0.attn_k.weight": "k.weight",
            "blk.0.attn_v.weight": "v.weight",
        }
        got = dict(gguf_quant_weights_iterator(self.p("m.gguf"), names))
        self.assertEqual(
            [int(got[f"{x}.qweight_type"]) for x in "qkv"], [135, 135, 142]
        )
        for x, t in zip("qkv", rd.tensors):
            st, rows = served_tensor(t)
            np.testing.assert_array_equal(got[f"{x}.qweight"].numpy(), rows)

    def test_moe_experts(self):
        rng = np.random.default_rng(5)
        e, n, k = 2, 8, 256
        rows = xr.random_source("PQ2_0_R8", e * n, k, rng, True).reshape(e, n, -1)
        write_gguf(
            self.p("e.gguf"),
            [("blk.0.ffn_up_exps.weight", (k, n, e), 160, rows.tobytes())],
        )
        got = dict(gguf_quant_weights_iterator(self.p("e.gguf"), {}))
        (t,) = IkGGUFReader(self.p("e.gguf")).tensors
        st, served = served_tensor(t)
        self.assertEqual(st.name, "IQ2_BN")
        for x in range(e):
            base = f"model.layers.0.mlp.experts.{x}.up_proj"
            self.assertEqual(int(got[base + ".qweight_type"]), 135)
            np.testing.assert_array_equal(got[base + ".qweight"].numpy(), served[x])

    def test_16_row_groups_refused_by_name_before_any_weight(self):
        rs, rng = T.row_size, np.random.default_rng(7)

        def raw(n):
            return rng.integers(0, 256, n, dtype=np.uint8).tobytes()

        cases = [
            ("Q8_K_R16", (256, 8), 397, 8 * rs(397, 256), "8 rows of 256 values"),
            ("Q8_K_R16", (256, 24, 2), 397, 48 * rs(397, 256), "24 rows of 256"),
            ("IQ3_KS_R16", (256, 8), 346, 8 * rs(346, 256), "8 rows of 256 values"),
            ("IQ3_KS_R16", (288, 16), 346, 16 * rs(346, 288), "blocks of 256 values"),
        ]
        names = {
            "blk.0.attn_k.weight": "k.weight",
            "blk.0.attn_q.weight": "q.weight",
        }
        for tname, ne, tid, n, msg in cases:
            with self.subTest(tname=tname, ne=ne):
                write_gguf(
                    self.p("g.gguf"),
                    [
                        ("blk.0.attn_k.weight", (32, 2), 8, raw(2 * 34)),
                        ("blk.0.attn_q.weight", ne, tid, raw(n)),
                    ],
                )
                seen = []
                with self.assertRaisesRegex(
                    GGMLTypeError,
                    rf"blk\.0\.attn_q\.weight: type {tname} .*groups of 16,.*{msg}",
                ):
                    for name, _ in gguf_quant_weights_iterator(self.p("g.gguf"), names):
                        seen.append(name)
                # refused in the first pass, before any weight is handed over
                self.assertEqual(seen, ["k.qweight_type"])
        for ne in ((256, 16), (512, 32, 2)):
            for tid in (346, 397):
                n = int(np.prod(ne[1:])) * rs(tid, ne[0])
                write_gguf(self.p("ok.gguf"), [("a.weight", ne, tid, raw(n))])
                (a,) = IkGGUFReader(self.p("ok.gguf")).tensors
                self.assertIs(served_type(a), T.BY_ID[tid])
                self.assertEqual(served_tensor(a)[1].shape, a.data.shape)

    def test_prism_files_refused_without_the_rotations(self):
        import importlib.util

        if importlib.util.find_spec(TR.HADAMARD_MODULE) is not None:
            self.skipTest("this SGLang applies the Prism rotations")
        rng = np.random.default_rng(6)
        pq = xr.random_source("PQ2_0", 16, 512, rng, False).tobytes()
        write_gguf(
            self.p("p.gguf"), [("a.weight", (512, 16), 142, pq)], kv={TR.PRISM_KEY: 1}
        )
        with self.assertRaisesRegex(GGMLTypeError, "Hadamard-rotated"):
            IkGGUFReader(self.p("p.gguf"))


if __name__ == "__main__":
    unittest.main()
