"""The limits of IQ4_NT / IQ3_NT exact columns, and K splits of rows with a header.

Each limit is refused by name: rows of more than 65,536 values with exact
columns (a column is 16 bits in the row trailer), companions of other shapes
than ik_llama.cpp's create_nt_companions accepts, and a row-parallel layer
under tensor parallelism whose rows start with a row header.
"""

import os
import struct
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from sglang.srt.model_loader.gguf_ik import GGMLTypeError, IkGGUFReader, served_tensor
from sglang.srt.model_loader.gguf_ik import types as T
from sglang.srt.model_loader.weight_utils import gguf_quant_weights_iterator
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ALIGN = 32


def _s(x: str) -> bytes:
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, tensors):
    """tensors: [(name, ne (ggml order), type id, bytes)]."""
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 0)
    off, blobs = 0, []
    for name, ne, tid, data in tensors:
        head += _s(name) + struct.pack("<I", len(ne))
        head += b"".join(struct.pack("<Q", d) for d in ne)
        head += struct.pack("<IQ", tid, off)
        blobs.append(data + b"\0" * (-len(data) % ALIGN))
        off += len(blobs[-1])
    head += b"\0" * (-len(head) % ALIGN)
    with open(path, "wb") as f:
        f.write(head + b"".join(blobs))


def rand_bytes(n, seed=0):
    return np.random.default_rng(seed).integers(0, 256, n, dtype=np.uint8).tobytes()


def bf16(n, seed):
    v = np.random.default_rng(seed).standard_normal(n).astype(np.float32) * 1e-3
    return (v.view(np.uint32) >> 16).astype("<u2")


class _Tmp(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def read(self, tensors):
        path = os.path.join(self.dir, "t.gguf")
        write_gguf(path, tensors)
        return {x.name: x for x in IkGGUFReader(path).tensors}, path


class TestWideRows(_Tmp):
    """A column of the trailer is 16 bits: rows over 65,536 values are refused."""

    def test_column_past_16_bits_is_refused(self):
        for name in ("IQ4_NT", "IQ3_NT"):
            t = T.BY_NAME[name]
            k, rows = 65664, 2
            rb = T.row_size(t, k)
            by, _ = self.read(
                [
                    ("w.weight", (k, rows), int(t), rand_bytes(rows * rb)),
                    (
                        "w.nt_cols",
                        (4,),
                        26,
                        np.array([65600, 1, 2, 3], "<i4").tobytes(),
                    ),
                    ("w.nt_vals", (rows, 4), 30, bf16(4 * rows, 1).tobytes()),
                    ("p.weight", (k, rows), int(t), rand_bytes(rows * rb)),
                ]
            )
            with self.assertRaisesRegex(GGMLTypeError, r"^w\.weight: rows of 65664"):
                served_tensor(by["w.weight"], (by["w.nt_cols"], by["w.nt_vals"]))
            # without companions the trailer is zeros: any width is served
            st, plain = served_tensor(by["p.weight"])
            self.assertEqual(plain.shape, (rows, rb + T.NT_EXACT_BYTES))
            self.assertFalse(plain[:, rb:].any())

    def test_largest_width_keeps_its_last_column(self):
        t = T.BY_NAME["IQ3_NT"]
        k, rows = 65536, 2
        rb = T.row_size(t, k)
        cols = np.array([65535, 0, 32768, 7], "<i4")
        by, _ = self.read(
            [
                ("w.weight", (k, rows), int(t), rand_bytes(rows * rb)),
                ("w.nt_cols", (4,), 26, cols.tobytes()),
                ("w.nt_vals", (rows, 4), 30, bf16(4 * rows, 2).tobytes()),
            ]
        )
        _, full = served_tensor(by["w.weight"], (by["w.nt_cols"], by["w.nt_vals"]))
        tr = np.ascontiguousarray(full[:, rb:]).view("<u2")
        np.testing.assert_array_equal(tr[:, :4], np.broadcast_to(cols, (rows, 4)))


class TestCompanionShapes(_Tmp):
    """Shapes as ik_llama.cpp requires them: cols [n, matrices], vals [rows, n, matrices]."""

    def test_shapes_ik_refuses_are_refused_by_name(self):
        t = T.BY_NAME["IQ4_NT"]
        k, rows, E = 256, 3, 2  # rows != 4: swapped value axes differ in shape
        rb = T.row_size(t, k)
        cols = np.array([10, 20, 30, 40], "<i4").tobytes()
        vals = bf16(4 * rows, 3).tobytes()
        cases = [
            # one set of columns for two experts (sizes add up)
            ("blk.0.ffn_up_exps", (k, rows, E), E, (4,), (rows, 4)),
            # a matrix with columns [2, 2] (four columns in two matrices)
            ("w", (k, rows), 1, (2, 2), (rows, 2, 2)),
            # values with the axes swapped
            ("w", (k, rows), 1, (4,), (4, rows)),
        ]
        for base, ne, mats, cne, vne in cases:
            with self.subTest(base=base, cols=cne, vals=vne):
                by, _ = self.read(
                    [
                        (base + ".weight", ne, int(t), rand_bytes(mats * rows * rb)),
                        (base + ".nt_cols", cne, 26, cols),
                        (base + ".nt_vals", vne, 30, vals),
                    ]
                )
                w = by[base + ".weight"]
                with self.assertRaisesRegex(
                    GGMLTypeError,
                    rf"^{base}\.weight: exact-column companions of unexpected "
                    rf"shapes: {base}\.nt_cols ",
                ):
                    served_tensor(w, (by[base + ".nt_cols"], by[base + ".nt_vals"]))

    def test_shapes_ik_accepts_are_served(self):
        t = T.BY_NAME["IQ3_NT"]
        k, rows = 256, 3
        rb = T.row_size(t, k)
        cols = np.array([5, 9], "<i4")
        vals = bf16(2 * rows, 4)
        for cne, vne in (((2,), (rows, 2)), ((2, 1), (rows, 2, 1))):
            with self.subTest(cols=cne, vals=vne):
                by, _ = self.read(
                    [
                        ("w.weight", (k, rows), int(t), rand_bytes(rows * rb)),
                        ("w.nt_cols", cne, 26, cols.tobytes()),
                        ("w.nt_vals", vne, 30, vals.tobytes()),
                    ]
                )
                _, full = served_tensor(
                    by["w.weight"], (by["w.nt_cols"], by["w.nt_vals"])
                )
                tr = np.ascontiguousarray(full[:, rb:]).view("<u2")
                np.testing.assert_array_equal(
                    tr[:, :2], np.broadcast_to(cols, (rows, 2))
                )
                np.testing.assert_array_equal(tr[:, 4:6], vals.reshape(2, rows).T)
                self.assertFalse(tr[:, 2:4].any() or tr[:, 6:].any())

    def test_messages_name_the_companion_itself(self):
        t = T.BY_NAME["IQ4_NT"]
        k, rows = 256, 2
        rb = T.row_size(t, k)
        by, path = self.read(
            [
                ("w.weight", (k, rows), int(t), rand_bytes(rows * rb)),
                ("w.nt_cols", (4,), 26, np.array([0, 1, 2, 256], "<i4").tobytes()),
                ("w.nt_vals", (rows, 4), 30, bf16(4 * rows, 5).tobytes()),
                ("v.weight", (k, rows), int(t), rand_bytes(rows * rb)),
                ("v.nt_vals", (rows, 4), 30, bf16(4 * rows, 6).tobytes()),
            ]
        )
        w = by["w.weight"]
        with self.assertRaisesRegex(GGMLTypeError, r"^w\.nt_cols: a column outside"):
            served_tensor(w, (by["w.nt_cols"], by["w.nt_vals"]))
        with self.assertRaisesRegex(
            GGMLTypeError,
            r"^w\.weight: IQ4_NT has only one of its exact-column companions: "
            r"w\.nt_cols, not w\.nt_vals$",
        ):
            served_tensor(w, (by["w.nt_cols"], None))
        # through the weight iterator: a lone .nt_vals is named as itself
        with self.assertRaisesRegex(
            GGMLTypeError,
            r"^v\.weight: IQ4_NT has only one of its exact-column companions: "
            r"v\.nt_vals, not v\.nt_cols$",
        ):
            list(gguf_quant_weights_iterator(path, {"v.weight": "x.weight"}))


class TestRowParallelSplit(CustomTestCase):
    """A K split of rows with a row header is refused at load with the layer's name."""

    @staticmethod
    def _load_type(type_id, tp_size, presharded=False):
        from sglang.srt.layers import linear

        layer = SimpleNamespace(
            prefix="model.layers.3.mlp.down_proj",
            tp_group=None,
            use_presharded_weights=presharded,
        )
        param = torch.nn.Parameter(
            torch.empty(1, dtype=torch.uint8), requires_grad=False
        )
        param.is_gguf_weight_type = True
        with mock.patch.object(
            linear, "get_group_rank_size", return_value=(0, tp_size)
        ):
            linear.RowParallelLinear.weight_loader(
                layer, param, torch.tensor(type_id, dtype=torch.uint8)
            )
        return param

    def test_header_rows_are_refused_under_tp(self):
        for name in ("IQ4_NT", "IQ3_NT", "IQ4_KS", "IQ3_KS", "IQ2_KT"):
            tid = int(T.BY_NAME[name])
            with self.subTest(type=name):
                with self.assertRaisesRegex(
                    GGMLTypeError,
                    r"^model\.layers\.3\.mlp\.down_proj: cannot split GGUF rows "
                    rf"along K into 2 tensor-parallel shards: {name} rows",
                ):
                    self._load_type(tid, 2)
                # one rank, or weights that come pre-sharded: loaded as before
                self.assertEqual(self._load_type(tid, 1).weight_type, tid)
                self.assertEqual(self._load_type(tid, 2, True).weight_type, tid)

    def test_whole_block_rows_still_split(self):
        for name in ("Q4_K", "Q8_0", "IQ4_K", "BF16"):
            tid = int(T.BY_NAME[name])
            with self.subTest(type=name):
                self.assertEqual(self._load_type(tid, 4).weight_type, tid)

    def test_the_old_cut_is_not_a_row_for_any_header_type(self):
        """Why the header types that load today are refused as well: the loader
        gives each rank row_bytes // tp bytes of every row, which for a row with
        a header is never a row of the shard's width (and the ranks after the
        first have no header at all)."""
        header_types = [
            t
            for t in T.BY_ID.values()
            if t.row_meta > 0 and (T.served_today(t) or t.name in T.NT_TYPES)
        ]
        self.assertTrue(any(t.name == "IQ4_KS" for t in header_types))
        for t in header_types:
            k = 8 * T.QK_K
            for tp in (2, 4):
                with self.subTest(type=t.name, tp=tp):
                    self.assertNotEqual(
                        T.served_row_size(t, k) // tp,
                        T.served_row_size(t, k // tp),
                    )


if __name__ == "__main__":
    unittest.main()
