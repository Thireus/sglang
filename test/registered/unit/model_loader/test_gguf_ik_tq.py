"""GGUF files of ik_llama.cpp's Gyro trellis types (gguf_ik/tq.py) and their numpy reference.

The files are written here byte by byte. Such a file holds the ids 144 to 149 and the
key agention.trellis.state_bits, and must read as TQ2_T, TQK6, TQK7, TQP5, TQP6 and
TQP7; the same ids without the key keep their ik meaning. With IK_LIBGGML set to ik's
libggml.so, ik's own reader opens the same files (gguf_init_from_file) and its
dequantisers decode the same blocks.
"""

import ctypes
import os
import struct
import tempfile
import types
import unittest

import numpy as np

from sglang.srt.model_loader.gguf_ik import (
    GGMLTypeError,
    IkGGUFReader,
    open_gguf,
    served_tensor,
    served_type,
)
from sglang.srt.model_loader.gguf_ik import types as T
from sglang.srt.model_loader.weight_utils import gguf_quant_weights_iterator
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kernels import ggml_quant_reference as ref
from sglang.test.kernels import ggml_quant_reference_tq as tqref
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

LIB = os.environ.get(ref.LIB_ENV)
KEY = "agention.trellis.state_bits"
ALIGN = 32
U32, I32, STR = 4, 5, 8
# id in the file -> (type with the key, type without it)
IDS = {
    144: ("TQ2_T", "IQ4_KS"),
    145: ("TQK6", "IQ2_KS"),
    146: ("TQK7", "IQ4_KSS"),
    147: ("TQP5", "Q8_K16"),
    148: ("TQP6", "Q8_K32"),
    149: ("TQP7", "Q8_KR8"),
}


def _s(x: str) -> bytes:
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, tensors, kv=()):
    """tensors: [(name, ne in ggml order, type id, bytes)]; kv: [(key, value type, value)]."""
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for key, vtype, v in kv:
        head += _s(key) + struct.pack("<I", vtype)
        head += (
            _s(v) if vtype == STR else struct.pack("<i" if vtype == I32 else "<I", v)
        )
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


def tensors_of(which: int, ne=(768, 6), seed=0):
    """One tensor an id of IDS, holding rows of the type of column ``which``."""
    rng = np.random.default_rng(seed)
    out = []
    for tid, names in IDS.items():
        n = int(np.prod(ne[1:])) * T.row_size(T.BY_NAME[names[which]], ne[0])
        data = rng.integers(0, 256, n, dtype=np.uint8).tobytes()
        out.append((f"blk.{tid - 144}.ffn_up.weight", ne, tid, data))
    return out


class _Tmp(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmp.cleanup()

    def p(self, name):
        return os.path.join(self._tmp.name, name)


class IkFile:
    """ik's own GGUF reader on a file: None where it refuses the file."""

    class Params(ctypes.Structure):
        _fields_ = [("no_alloc", ctypes.c_bool), ("ctx", ctypes.c_void_p)]

    @classmethod
    def tensors(cls, path):
        g = ref.LibGGML(LIB).g
        g.gguf_init_from_file.restype = ctypes.c_void_p
        g.gguf_init_from_file.argtypes = [ctypes.c_char_p, cls.Params]
        for f, res in (
            ("gguf_get_n_tensors", ctypes.c_int),
            ("gguf_get_tensor_name", ctypes.c_char_p),
            ("gguf_get_tensor_type", ctypes.c_int),
        ):
            getattr(g, f).restype = res
            getattr(g, f).argtypes = [ctypes.c_void_p, ctypes.c_int]
        g.gguf_get_n_tensors.argtypes = [ctypes.c_void_p]
        ctx = g.gguf_init_from_file(path.encode(), cls.Params(True, None))
        if not ctx:
            return None
        n = g.gguf_get_n_tensors(ctx)
        return [
            (g.gguf_get_tensor_name(ctx, i).decode(), g.gguf_get_tensor_type(ctx, i))
            for i in range(n)
        ]


class TestRenumbering(_Tmp):
    def _check(self, reader, tensors, which):
        self.assertEqual(len(reader.tensors), len(tensors))
        for t, (name, ne, tid, data) in zip(reader.tensors, tensors):
            want = T.BY_NAME[IDS[tid][which]]
            rb = T.row_size(want, ne[0])
            self.assertEqual(t.name, name)
            self.assertIs(t.tensor_type, want)
            self.assertEqual(t.tensor_type.name, IDS[tid][which])
            self.assertEqual((t.n_bytes, t.data.shape), (len(data), (ne[1], rb)))
            self.assertEqual(t.data.tobytes(), data)
        self.assertEqual(
            [(i.name, i.tensor_type) for i in reader.tensor_infos()],
            [(t.name, t.tensor_type) for t in reader.tensors],
        )

    def test_with_the_key(self):
        tensors = tensors_of(0)
        write_gguf(self.p("g.gguf"), tensors, [(KEY, U32, 15)])
        r = IkGGUFReader(self.p("g.gguf"))
        self._check(r, tensors, 0)
        self.assertEqual(
            [int(t.tensor_type) for t in r.tensors], [164, 162, 163, 165, 166, 167]
        )
        for t in r.tensors:
            self.assertIs(served_type(t), t.tensor_type)
            st, rows = served_tensor(t)
            self.assertIs(st, t.tensor_type)
            np.testing.assert_array_equal(rows, t.data)
        # what the layers get: the renumbered ids and the rows of the file
        names = {
            n: f"model.layers.{i}.mlp.up_proj.weight"
            for i, (n, *_) in enumerate(tensors)
        }
        got = dict(gguf_quant_weights_iterator(self.p("g.gguf"), names))
        for i, t in enumerate(r.tensors):
            pre = f"model.layers.{i}.mlp.up_proj"
            self.assertEqual(int(got[pre + ".qweight_type"]), int(t.tensor_type))
            np.testing.assert_array_equal(got[pre + ".qweight"].numpy(), t.data)

    def test_without_the_key(self):
        tensors = tensors_of(1)
        write_gguf(self.p("i.gguf"), tensors)
        r = IkGGUFReader(self.p("i.gguf"))
        self._check(r, tensors, 1)
        for t in r.tensors[:3]:
            self.assertIs(served_type(t), t.tensor_type)
        for t in r.tensors[3:]:  # activation formats of ik: read, never served
            with self.assertRaisesRegex(
                GGMLTypeError, t.name + ".*" + t.tensor_type.name
            ):
                served_type(t)

    def test_ik_ids_need_no_key(self):
        """A file ik itself wrote holds the ids 162 to 167, with or without the key."""
        tensors = [
            (n, ne, int(T.BY_NAME[IDS[tid][0]]), data)
            for n, ne, tid, data in tensors_of(0, seed=3)
        ]
        for kv in ([], [(KEY, U32, 15)]):
            write_gguf(self.p("n.gguf"), tensors, kv)
            r = IkGGUFReader(self.p("n.gguf"))
            for t, (name, _ne, tid, data) in zip(r.tensors, tensors):
                self.assertEqual((t.name, int(t.tensor_type)), (name, tid))
                self.assertEqual(t.data.tobytes(), data)

    @unittest.skipUnless(LIB, f"set {ref.LIB_ENV} to ik_llama.cpp's libggml.so")
    def test_as_ik_reads_them(self):
        for which, kv in ((0, [(KEY, U32, 15)]), (1, [])):
            write_gguf(self.p("k.gguf"), tensors_of(which), kv)
            r = IkGGUFReader(self.p("k.gguf"))
            self.assertEqual(
                IkFile.tensors(self.p("k.gguf")),
                [(t.name, int(t.tensor_type)) for t in r.tensors],
            )
        for bits in (0, 14, 16):
            write_gguf(self.p("k.gguf"), tensors_of(0), [(KEY, U32, bits)])
            self.assertIsNone(IkFile.tensors(self.p("k.gguf")))
            with self.assertRaises(GGMLTypeError):
                IkGGUFReader(self.p("k.gguf"))

    def test_other_widths_are_refused(self):
        for vtype, v in ((U32, 14), (U32, 16), (U32, 0), (I32, 15), (STR, "15")):
            write_gguf(self.p("w.gguf"), tensors_of(0), [(KEY, vtype, v)])
            with self.assertRaisesRegex(GGMLTypeError, r"w\.gguf: agention.*15 bits"):
                IkGGUFReader(self.p("w.gguf"))

    def test_row_lengths(self):
        """Blocks of 128 values, an odd number of them included; no other length."""
        tensors = tensors_of(0, ne=(384, 3))
        write_gguf(self.p("o.gguf"), tensors, [(KEY, U32, 15)])
        self._check(IkGGUFReader(self.p("o.gguf")), tensors, 0)
        write_gguf(
            self.p("o.gguf"),
            [("w.weight", (320, 2), 144, bytes(170))],
            [(KEY, U32, 15)],
        )
        with self.assertRaisesRegex(
            GGMLTypeError, "w.weight: TQ2_T: a row of 320 values"
        ):
            IkGGUFReader(self.p("o.gguf"))

    def test_a_key_the_tensors_do_not_follow(self):
        """llama-quantize keeps the key of a Gyro file it wrote again as IQ4_KS: every id is
        told apart by the bytes of its tensor, alone in the file or not."""
        for tensors in [tensors_of(1)] + [[t] for t in tensors_of(1)]:
            write_gguf(self.p("s.gguf"), tensors, [(KEY, U32, 15)])
            with self.assertRaisesRegex(
                GGMLTypeError, "ffn_up.weight: ggml type id 14.*takes"
            ):
                IkGGUFReader(self.p("s.gguf"))

    def test_split_set(self):
        """The key is in the first shard only, which holds the metadata of the set."""
        tensors = tensors_of(0, seed=7)
        for i, t in enumerate(tensors):
            kv = [("split.no", U32, i), ("split.count", U32, len(tensors))]
            kv += [(KEY, U32, 15)] if i == 0 else []
            write_gguf(self.p(f"g-{i + 1:05d}-of-{len(tensors):05d}.gguf"), [t], kv)
        s = open_gguf(self.p("g-00003-of-00006.gguf"))
        want = [(n, IDS[tid][0]) for n, _ne, tid, _d in tensors]
        self.assertEqual([(t.name, t.tensor_type.name) for t in s.tensor_infos()], want)
        for t, (name, _ne, tid, data) in zip(s.tensors(), tensors):
            self.assertEqual((t.name, t.tensor_type.name), (name, IDS[tid][0]))
            self.assertEqual(t.data.tobytes(), data)
        self.assertEqual(s.read(tensors[4][0]).tensor_type.name, "TQP6")


class TestArchitecture(_Tmp):
    def test_qwen4exp_is_refused(self):
        """The architecture of the Gyro files has a model here but no GGUF path."""
        why = r"g\.gguf declares the architecture 'qwen4exp': .*Hugging Face"
        arch = ("general.architecture", STR, "qwen4exp")
        for kv in ([arch], [arch, (KEY, U32, 15)]):
            write_gguf(self.p("g.gguf"), tensors_of(0 if len(kv) == 2 else 1), kv)
            with self.assertRaisesRegex(GGMLTypeError, why):
                open_gguf(self.p("g.gguf"))
        # a lone file stops at its config, one with a config.json at its name map
        from sglang.srt.configs.load_config import LoadConfig
        from sglang.srt.hf_transformers.config import get_config
        from sglang.srt.model_loader.loader import GGUFModelLoader

        with self.assertRaisesRegex(GGMLTypeError, why):
            get_config(self.p("g.gguf"), trust_remote_code=False)
        model_config = types.SimpleNamespace(
            hf_config=types.SimpleNamespace(model_type="qwen4_exp"),
            model_path=self.p("g.gguf"),
        )
        loader = GGUFModelLoader(LoadConfig(load_format="gguf"))
        with self.assertRaisesRegex(GGMLTypeError, why):
            loader._get_gguf_weights_map(model_config)

    def test_other_architectures_read(self):
        tensors = tensors_of(0)
        kv = [("general.architecture", STR, "qwen35"), (KEY, U32, 15)]
        write_gguf(self.p("g.gguf"), tensors, kv)
        names = [t.tensor_type.name for t in open_gguf(self.p("g.gguf")).tensors()]
        self.assertEqual(names, [IDS[tid][0] for *_, tid, _d in tensors])


class TestReference(CustomTestCase):
    def test_codebook_is_iks(self):
        self.assertEqual(tqref.codebook().shape, (4096,))
        self.assertEqual(tqref.codebook_sha256(), tqref.CODEBOOK_SHA256)

    def test_constructed_codes_hold_their_states(self):
        rng = np.random.default_rng(2)
        for tid in tqref.TQ_TYPE_IDS:
            steps = tqref.STREAMS[tid][1]
            for step in range(steps):
                v = rng.integers(0, 1 << 16, 4)
                got = tqref.states(tid, tqref.state_codes(tid, step, v, step & 1))
                np.testing.assert_array_equal(got[:, step], v)

    @unittest.skipUnless(LIB, f"set {ref.LIB_ENV} to ik_llama.cpp's libggml.so")
    def test_constructed_rows_equal_ik(self):
        lib = ref.LibGGML(LIB)
        for tid in tqref.TQ_TYPE_IDS:
            with self.subTest(ref.TYPES[tid].name):
                blocks = tqref.constructed_rows(tid)
                got = ref.dequantize(tid, blocks, 128)
                want = lib.dequant(tid, blocks, 128)
                self.assertTrue(
                    np.array_equal(got.view(np.uint32), want.view(np.uint32))
                )
                # with the scale 1 the first 32768 blocks hold every point of the codebook
                seen = want[: 1 << 15].astype(np.float16).view(np.uint32)
                self.assertEqual(
                    set(tqref.codebook().view("<u4")) - set(seen.ravel()), set()
                )


if __name__ == "__main__":
    unittest.main()
