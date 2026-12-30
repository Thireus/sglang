"""FP4 and FP8 tensors of GGUF files (gguf_ik/fp.py): MXFP4, MXFP4_R8, NVFP4, NVFP4_KS, F8_E4M3*.

The files are written byte by byte. MXFP4, NVFP4_KS, F8_E4M3_KS and F8_E4M3_B128
are served as stored; NVFP4 and F8_E4M3 rows are converted with their .scale
companions into NVFP4_KS / F8_E4M3_KS rows the way ik_llama.cpp's loader converts
them (read_nvfp4_rows); MXFP4_R8 is restored to MXFP4. With ik's libggml
(IK_LIBGGML) the restored and converted rows are checked against ik's CPU
dequantisers, and the numpy reference on the edge bytes of each format.
"""

import os
import unittest

import numpy as np

from sglang.srt.model_loader.gguf_ik import GGMLTypeError, IkGGUFReader
from sglang.srt.model_loader.gguf_ik import fp as FP
from sglang.srt.model_loader.gguf_ik import served_tensor, served_type
from sglang.srt.model_loader.gguf_ik import types as T
from sglang.srt.model_loader.weight_utils import gguf_quant_weights_iterator
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kernels import ggml_quant_reference as ref
from sglang.test.kernels import ggml_quant_reference_fp as rfp

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

from test_gguf_ik_reader import _Tmp, rand_bytes, write_gguf  # noqa: E402

LIB = os.environ.get(ref.LIB_ENV)


def f32(v):
    return np.asarray(v, "<f4").tobytes()


def nvfp4_rows(n, k, seed):
    """Valid NVFP4 rows (UE4M3 bytes below 0x7f)."""
    a = np.frombuffer(rand_bytes(n * k // 64 * 36, seed), np.uint8).copy()
    b = a.reshape(n, k // 64, 36)
    b[..., :4] &= 0x7F
    b[..., :4][b[..., :4] == 0x7F] = 0x7E
    return a.reshape(n, -1)


def e4m3_rows(n, k, seed):
    a = np.frombuffer(rand_bytes(n * k, seed), np.uint8).copy().reshape(n, k)
    a[(a & 0x7F) == 0x7F] ^= 1
    return a


class TestFpTypes(_Tmp):
    def test_mxfp4_and_its_r8_repack(self):
        k, n = 256, 16
        rows = ref.random_rows(39, n, k, np.random.default_rng(3))
        r8 = rfp.mxfp4_r8_rows(rows)
        write_gguf(
            self.p("m.gguf"),
            [
                ("a.weight", (k, n), 39, rows.tobytes()),
                ("b.weight", (k, n), 353, r8.tobytes()),
            ],
        )
        a, b = IkGGUFReader(self.p("m.gguf")).tensors
        st, data = served_tensor(a)
        self.assertEqual(int(st), 39)
        np.testing.assert_array_equal(data, rows)
        self.assertEqual(int(served_type(b)), 39)
        st, data = served_tensor(b)
        self.assertEqual(int(st), 39)
        np.testing.assert_array_equal(data, rows)
        if LIB:
            lib = ref.LibGGML(LIB)
            want = np.empty((n, k), np.float32)
            import ctypes

            g = lib.g.dequantize_row_mxfp4_r8
            g.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
            g.restype = None
            r8c = np.ascontiguousarray(r8)
            for r in range(0, n, 8):
                g(
                    r8c.ctypes.data + r * r8.shape[1],
                    want.ctypes.data + r * k * 4,
                    8 * k,
                )
            got = lib.dequant(39, data, k)
            self.assertTrue(np.array_equal(got.view(np.uint32), want.view(np.uint32)))

    def test_gguf_py_ids_go_through_the_ik_table(self):
        # the venv's gguf-py knows 39 and 40: they must not pass as classic types
        k, n = 128, 2
        write_gguf(
            self.p("g.gguf"),
            [
                ("a.weight", (k, n), 40, nvfp4_rows(n, k, 1).tobytes()),
                ("a.scale", (1,), 0, f32([0.5])),
            ],
        )
        (a, s) = IkGGUFReader(self.p("g.gguf")).tensors
        self.assertIsInstance(served_type(a), T.GGMLType)
        self.assertEqual(served_type(a).name, "NVFP4_KS")

    def test_nvfp4_converted_with_its_scale(self):
        k, n, E = 128, 3, 4
        dense = nvfp4_rows(n, k, 5)
        moe = nvfp4_rows(E * n, k, 6)
        sc = np.array([0.25, 2.0, 3.0, 0.125], np.float32)
        write_gguf(
            self.p("n.gguf"),
            [
                ("blk.0.attn_q.weight", (k, n), 40, dense.tobytes()),
                ("blk.0.attn_q.scale", (1,), 0, f32([0.75])),
                ("blk.0.attn_q.input_scale", (1,), 0, f32([0.01])),
                ("blk.0.attn_k.weight", (k, n), 40, dense.tobytes()),
                ("blk.0.ffn_up_exps.weight", (k, n, E), 40, moe.tobytes()),
                ("blk.0.ffn_up_exps.scale", (E,), 0, f32(sc)),
                ("blk.0.attn_v.weight", (k, n), 40, dense.tobytes()),
                ("blk.0.attn_v.scale", (2,), 0, f32([1.0, 2.0])),
            ],
        )
        by = {x.name: x for x in IkGGUFReader(self.p("n.gguf")).tensors}
        found = {x: by[x] for x in by if FP.is_companion(x)}
        rb = T.row_size(T.BY_NAME["NVFP4_KS"], k)
        st, q = served_tensor(
            by["blk.0.attn_q.weight"],
            FP.companions_of(by["blk.0.attn_q.weight"], found),
        )
        self.assertEqual(st.name, "NVFP4_KS")
        self.assertEqual(q.shape, (n, rb))
        np.testing.assert_array_equal(q[:, 4:], dense)
        np.testing.assert_array_equal(q[:, :4].copy().view("<f4")[:, 0], 0.75)
        st, kk = served_tensor(
            by["blk.0.attn_k.weight"],
            FP.companions_of(by["blk.0.attn_k.weight"], found),
        )
        np.testing.assert_array_equal(kk[:, :4].copy().view("<f4")[:, 0], 1.0)
        st, e = served_tensor(
            by["blk.0.ffn_up_exps.weight"],
            FP.companions_of(by["blk.0.ffn_up_exps.weight"], found),
        )
        self.assertEqual(e.shape, (E, n, rb))
        np.testing.assert_array_equal(
            e[..., :4].copy().view("<f4")[..., 0], np.repeat(sc[:, None], n, 1)
        )
        np.testing.assert_array_equal(e[..., 4:].reshape(E * n, -1), moe)
        with self.assertRaisesRegex(
            GGMLTypeError, "blk.0.attn_v.weight: its .scale has 2 values"
        ):
            served_tensor(
                by["blk.0.attn_v.weight"],
                FP.companions_of(by["blk.0.attn_v.weight"], found),
            )
        # through the weight iterator: the companions are found by name and not yielded
        names = {"blk.0.attn_q.weight": "q.weight", "blk.0.attn_q.scale": "q.scale"}
        got = dict(gguf_quant_weights_iterator(self.p("n.gguf"), names))
        self.assertEqual(int(got["q.qweight_type"]), 168)
        np.testing.assert_array_equal(got["q.qweight"].numpy(), q)
        if LIB:
            lib = ref.LibGGML(LIB)
            y = lib.dequant(168, q, k)
            self.assertTrue(
                np.array_equal(
                    y.view(np.uint32), ref.dequantize(168, q, k).view(np.uint32)
                )
            )

    def test_moe_experts_through_the_iterator(self):
        k, n, E = 64, 2, 3
        moe = nvfp4_rows(E * n, k, 8)
        write_gguf(
            self.p("e.gguf"),
            [
                ("blk.1.ffn_up_exps.weight", (k, n, E), 40, moe.tobytes()),
                ("blk.1.ffn_up_exps.scale", (E,), 0, f32([1.0, 0.5, 4.0])),
                ("blk.1.ffn_up_exps.input_scale", (E,), 0, f32([0.1, 0.2, 0.3])),
            ],
        )
        got = dict(gguf_quant_weights_iterator(self.p("e.gguf"), {}))
        for e, s in enumerate((1.0, 0.5, 4.0)):
            w = got[f"model.layers.1.mlp.experts.{e}.up_proj.qweight"].numpy()
            self.assertEqual(
                int(got[f"model.layers.1.mlp.experts.{e}.up_proj.qweight_type"]), 168
            )
            np.testing.assert_array_equal(w[:, :4].copy().view("<f4")[:, 0], s)
            np.testing.assert_array_equal(w[:, 4:], moe[e * n : (e + 1) * n])
        self.assertFalse(any("scale" in x for x in got))

    def test_f8_e4m3_converted_with_its_scale(self):
        k, n, E = 64, 4, 2
        x = e4m3_rows(n, k, 9)
        xe = e4m3_rows(E * n, k, 10)
        rows_sc = np.arange(1, E * n + 1, dtype=np.float32) / 8
        write_gguf(
            self.p("f.gguf"),
            [
                ("a.weight", (k, n), 43, x.tobytes()),
                ("a.scale", (1,), 0, f32([0.5])),
                ("b.weight", (k, n, E), 43, xe.tobytes()),
                ("b.scale", (E,), 1, np.array([2, 3], "<f2").tobytes()),
                ("c.weight", (k, n, E), 43, xe.tobytes()),
                ("c.scale", (1, E * n), 0, f32(rows_sc)),
                ("d.weight", (k, n), 43, x.tobytes()),
                ("d.scale", (1,), 0, f32([np.inf])),
                ("e.weight", (k, n), 43, x.tobytes()),
            ],
        )
        by = {t.name: t for t in IkGGUFReader(self.p("f.gguf")).tensors}
        found = {x: by[x] for x in by if FP.is_companion(x)}

        def serve(name):
            return served_tensor(by[name], FP.companions_of(by[name], found))

        st, a = serve("a.weight")
        self.assertEqual(st.name, "F8_E4M3_KS")
        self.assertEqual(a.shape, (n, 16 + k))
        np.testing.assert_array_equal(a[:, 16:], x)
        np.testing.assert_array_equal(a[:, 4:16], 0)
        np.testing.assert_array_equal(a[:, :4].copy().view("<f4")[:, 0], 0.5)
        _, b = serve("b.weight")
        np.testing.assert_array_equal(
            b[..., :4].copy().view("<f4")[..., 0], [[2] * n, [3] * n]
        )
        _, c = serve("c.weight")
        np.testing.assert_array_equal(
            c[..., :4].copy().view("<f4").reshape(-1), rows_sc
        )
        with self.assertRaisesRegex(
            GGMLTypeError, "d.weight: its .scale is not finite"
        ):
            serve("d.weight")
        _, e = serve("e.weight")
        np.testing.assert_array_equal(e[:, :4].copy().view("<f4")[:, 0], 1.0)
        if LIB:
            lib = ref.LibGGML(LIB)
            for rows, kk in ((a, k), (c.reshape(E * n, -1), k)):
                y = lib.dequant(169, rows, kk)
                self.assertTrue(
                    np.array_equal(
                        y.view(np.uint32), ref.dequantize(169, rows, kk).view(np.uint32)
                    )
                )

    def test_refusals(self):
        k, n = 128, 2
        ks = np.zeros((n, 16 + k), np.uint8)
        ks[:, :4] = np.array([1.0], "<f4").view(np.uint8)
        ks[1, 20] = 0x7F
        b128 = np.zeros((n, 132), np.uint8)
        b128[0, 4 + 7] = 0xFF
        f8 = e4m3_rows(n, k, 11)
        f8[0, 3] = 0xFF
        write_gguf(
            self.p("r.gguf"),
            [
                ("a.weight", (k, n), 169, ks.tobytes()),
                ("b.weight", (k, n), 170, b128.tobytes()),
                ("c.weight", (k, n), 43, f8.tobytes()),
                ("d.weight", (k, n), 168, rand_bytes(n * T.row_size(168, k), 12)),
                ("d.scale", (1,), 0, f32([2.0])),
            ],
        )
        by = {t.name: t for t in IkGGUFReader(self.p("r.gguf")).tensors}
        found = {x: by[x] for x in by if FP.is_companion(x)}
        for name, msg in (
            ("a.weight", "F8_E4M3_KS holds 1 E4M3 NaN"),
            ("b.weight", "F8_E4M3_B128 holds 1 E4M3 NaN"),
            ("c.weight", "F8_E4M3 holds 1 E4M3 NaN"),
            ("d.weight", "NVFP4_KS carries its own scales .*inkling2"),
        ):
            with self.assertRaisesRegex(GGMLTypeError, f"{name}: type {msg}"):
                served_tensor(by[name], FP.companions_of(by[name], found))

    def test_refusals_of_a_shape_name_the_tensor(self):
        r8 = rand_bytes(12 * T.row_size(T.BY_NAME["MXFP4"], 256), 13)
        ks = np.zeros((4, 16 + 12), np.uint8)
        ks[:, :4] = np.array([1.0], "<f4").view(np.uint8)
        for i, (tid, ne, data, msg) in enumerate(
            (
                (353, (256, 12), r8, "MXFP4_R8 holds groups of 8 rows"),
                (169, (12, 4), ks.tobytes(), "a F8_E4M3_KS row of 12 values"),
                (43, (12, 4), bytes(48), "a F8_E4M3 row of 12 values"),
                (39, (48, 2), bytes(64), "a row of 48 values"),
                (40, (96, 2), bytes(128), "a row of 96 values"),
            )
        ):
            path = self.p(f"s{i}.gguf")
            write_gguf(path, [("w.weight", ne, tid, data)])
            with self.assertRaisesRegex(GGMLTypeError, f"w.weight: .*{msg}"):
                next(gguf_quant_weights_iterator(path, {"w.weight": "w.weight"}))

    def test_every_scale_tensor_is_accounted_for(self):
        k, n = 128, 2
        nv = nvfp4_rows(n, k, 14).tobytes()
        mx = ref.random_rows(39, n, k, np.random.default_rng(15)).tobytes()
        f16 = np.zeros((n, k), "<f2").tobytes()
        one = f32([0.5])
        log = "sglang.srt.model_loader.gguf_ik.fp"

        def load(tensors, names):
            path = self.p("c.gguf")
            write_gguf(path, tensors)
            return dict(gguf_quant_weights_iterator(path, {x: x for x in names}))

        # used, and the activation scales counted once a file
        tensors = [
            ("a.weight", (k, n), 40, nv),
            ("a.scale", (1,), 0, one),
            ("a.input_scale", (1,), 0, one),
            ("b.weight", (k, n), 39, mx),
            ("b.input_scale", (1,), 0, one),
        ]
        with self.assertLogs(log, "INFO") as got:
            w = load(tensors, ["a.weight", "b.weight"])
        self.assertEqual(len(got.output), 1)
        self.assertIn("2 .input_scale tensors", got.output[0])
        self.assertEqual(sorted(w), sorted(["a.qweight_type", "b.qweight_type", "a.qweight", "b.qweight"]))  # fmt: skip
        # a scale of a weight the model does not take, of no weight, and an activation
        # scale of a weight of another type: named
        more = tensors + [
            ("v.weight", (k, n), 40, nv),
            ("v.scale", (1,), 0, one),
            ("x.scale", (1,), 0, one),
            ("c.weight", (k, n), 1, f16),
            ("c.input_scale", (1,), 0, one),
        ]
        with self.assertLogs(log, "WARNING") as got:
            load(more, ["a.weight", "b.weight", "c.weight"])
        self.assertEqual(len(got.output), 1)
        self.assertIn("3 scale tensors", got.output[0])
        self.assertIn("c.input_scale, v.scale, x.scale", got.output[0])
        # a scale the model takes as a tensor of its own is not a companion
        with self.assertLogs(log, "INFO") as got:
            load(more, ["a.weight", "c.weight", "x.scale", "v.weight"])
        self.assertNotIn("x.scale", " ".join(got.output))
        # a weight whose type is served without its scale: refused before any weight
        for tid, data in ((1, f16), (39, mx)):
            with self.assertRaisesRegex(GGMLTypeError, "c.scale|c.weight"):
                load(
                    [("c.weight", (k, n), tid, data), ("c.scale", (1,), 0, one)],
                    ["c.weight"],
                )
        # a companion of a type that is no scale: named by its own name
        with self.assertRaisesRegex(GGMLTypeError, "GGUF tensor a.scale: a scale of"):
            load(
                [("a.weight", (k, n), 40, nv), ("a.scale", (1,), 26, bytes(4))],
                ["a.weight"],
            )

    @unittest.skipUnless(LIB, f"set {ref.LIB_ENV} to ik_llama.cpp's libggml.so")
    def test_edge_bytes_against_libggml(self):
        lib = ref.LibGGML(LIB)
        rng = np.random.default_rng(13)
        # MXFP4: every exponent (0, 1 subnormal; 255 is 2^127, inf at 12) with every nibble
        k = 256 * 32
        a = rng.integers(0, 256, (1, k // 32 * 17), dtype=np.uint8)
        b = a.reshape(1, k // 32, 17)
        b[0, :, 0] = np.arange(256)
        b[0, :, 1:] = (np.arange(16) * 17).astype(
            np.uint8
        )  # every nibble, low and high
        for tid, rows, kk in (
            (39, a, k),
            (168, ref.random_rows(168, 4, 4096, rng), 4096),
            (169, ref.random_rows(169, 4, 4096, rng), 4096),
            (170, ref.random_rows(170, 4, 4096, rng), 4096),
        ):
            want = lib.dequant(tid, rows, kk)
            got = ref.dequantize(tid, rows, kk)
            self.assertTrue(
                np.array_equal(got.view(np.uint32), want.view(np.uint32)), tid
            )
        # every E4M3 byte but the NaN codes, as F8_E4M3_KS and F8_E4M3_B128 rows
        codes = np.array([c for c in range(256) if (c & 0x7F) != 0x7F] * 2, np.uint8)[
            :256
        ]
        ks = np.zeros((1, 16 + 256), np.uint8)
        ks[0, :4] = np.array([1.0], "<f4").view(np.uint8)
        ks[0, 16:] = codes
        bb = np.zeros((1, 264), np.uint8)
        bb[0, 0:4] = bb[0, 132:136] = np.array([-3.0], "<f4").view(np.uint8)
        bb[0, 4:132], bb[0, 136:] = codes[:128], codes[128:]
        for tid, rows in ((169, ks), (170, bb)):
            want = lib.dequant(tid, rows, 256)
            got = ref.dequantize(tid, rows, 256)
            self.assertTrue(
                np.array_equal(got.view(np.uint32), want.view(np.uint32)), tid
            )


if __name__ == "__main__":
    unittest.main()
