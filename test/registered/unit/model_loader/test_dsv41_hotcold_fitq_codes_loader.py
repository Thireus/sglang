# The digests of the test vectors and matrices are of data FITQ by Morrowmake
# (https://github.com/Morrowmake/fitq, v2.0.3) makes, Apache-2.0, Copyright 2026 Morrowmake.
"""Cold experts in the codes of FITQ 2.0, 0.5 to 6 bits, in a hot/cold checkpoint, on CPU.

* The format: FITQ's 19 test vectors and its fifteen 256 x 512 test matrices, bit for bit
  as its own independent reader gives them; the packed matrix there and back; the matrix
  itself against a product with dense Hadamard matrices, for every input rotation.
* The checks: every malformed matrix is refused with what is wrong with it.
* The manifest: groups in many codes beside ggml types, and what is refused.
* A toy layer with four FITQ groups beside IQ2_S: DeepseekV2MoE holds every byte, the CPU
  reference multiplies with the dequantised matrices, gate and up matrices that cannot
  share one rotated input are refused across the groups.
* FITQ 1.0's 2-bit code (type 1020) keeps its bytes and its kernels' modules.
"""

import os
import tempfile
import types
import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.quantization import hotcold as hc
from sglang.srt.layers.quantization import hotcold_fitq_codes
from sglang.srt.model_loader import fitq
from sglang.srt.model_loader import fitq_matrix as fm
from sglang.srt.model_loader.fitq import FITQ_2BIT, FitqError
from sglang.srt.model_loader.fitq_codes import FITQ_CODE_IDS, FITQ_CODES
from sglang.srt.model_loader.hotcold_manifest import (
    HotColdManifestError,
    cold_row_bytes,
    parse_manifest,
)
from sglang.test import hotcold_fixture as fx
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kernels import fitq_matrix_reference as ref
from sglang.test.kernels.fitq_reference import swiglu
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

N, HID, INTER = 8, 256, 256
IQ2_S, IQ1_KT, IQ3_NT = 22, 158, 172
FQ1P5, FQ3 = FITQ_CODE_IDS["fq1p5"], FITQ_CODE_IDS["fq3"]
FQ0P75 = FITQ_CODE_IDS["fq0p75"]
GROUPS = {
    "iq2s": IQ2_S,
    "fitq2": FITQ_2BIT,
    "fq1p5": FQ1P5,
    "fq3": FQ3,
    "fq0p75": FQ0P75,
}
HOT = {0: [0, 2], 1: [2, 6]}
GROUP_OF = {
    0: {1: "fq3", 3: "iq2s", 4: "fitq2", 5: "fq1p5", 6: "fq1p5", 7: "fq0p75"},
    1: {0: "fq3", 1: "fq3", 3: "fq3", 4: "fq3", 5: "fq3", 7: "fq3"},
}


def as_bytes(t):
    return t.contiguous().view(torch.uint8).numpy().tobytes()


def hadamard(block, k):
    """A dense orthonormal Hadamard matrix of blocks of ``block``."""
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < block:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)]) / 2**0.5
    return torch.block_diag(*[h] * (k // block))


class TestFormat(CustomTestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(1228)

    def test_vectors(self):
        self.assertEqual(list(ref.DIGESTS), list(FITQ_CODE_IDS))
        for t, code in FITQ_CODES.items():
            q = fm.decode_words(t, torch.tensor(ref.vector(code)))
            self.assertEqual(ref.digest(q.tolist()), ref.DIGESTS[code.name][0])
        for (name, count), want in ref.SHORT_RINGS.items():
            code = fm.code_of(name)
            words = ref.vector(code, count)
            q, found = ref.ring_values(code, words, count)
            self.assertEqual((found, ref.digest(q)), (count, want), name)

    def test_matrices(self):
        for t, code in FITQ_CODES.items():
            with self.subTest(code=code.name):
                packed = ref.golden_matrix(code)
                fm.check(t, packed[None], code.name)
                stored = fm.dequantize(t, packed, stored=True)
                whole = fm.dequantize(t, packed)
                got = [ref.digest(as_bytes(w)) for w in (stored, whole)]
                self.assertEqual(got, list(ref.DIGESTS[code.name][1:]))

    def test_there_and_back(self):
        for t, code in FITQ_CODES.items():
            for n, k, block in ((128, 256, None), (256, 768, 128), (384, 4096, 512)):
                with self.subTest(code=code.name, shape=(n, k)):
                    packed = ref.random_matrices(t, 2, n, k, self.gen, None, block)
                    size = k * code.bits_per_value / 8 + 12
                    self.assertEqual(tuple(packed.shape), (2, n, size))
                    self.assertEqual(size, cold_row_bytes(t, k))
                    self.assertEqual(fm.columns(t, packed.shape[-1]), k)
                    fm.check(t, packed, "w")
                    self.assertEqual(fm.input_block(t, packed), block or 256)
                    m = fm.unpack(t, packed)
                    for i in range(2):
                        again = fm.pack(
                            t, *(p[i] for p in m[:2]), *(p[i] for p in m[3:])
                        )
                        self.assertTrue(torch.equal(again, packed[i]))

    def test_the_matrix_itself(self):
        # stored = Hout D(out) W D(in) Hin
        n, k = 256, 2048
        out = hadamard(128, n)
        for t, block in zip((1102, 1107, 1120, 1124), fm.INPUT_BLOCKS):
            packed = ref.random_matrices(t, 1, n, k, self.gen, None, block)[0]
            m = fm.unpack(t, packed)
            w = (
                out
                @ fm.dequantize(t, packed, stored=True).double()
                @ hadamard(block, k)
            )
            left, right = (torch.where(f, -1.0, 1.0) for f in (m.out_signs, m.in_signs))
            w = left[:, None] * w * right
            got = fm.dequantize(t, packed).double()
            self.assertTrue(torch.allclose(got, w, atol=1e-7))

    def test_the_kernels_reference(self):
        # a code's sums in the kernels' order of operations against the matrix itself
        x = torch.randn(3, 1024, generator=self.gen)
        for t in fm.FITQ_COLD_TYPES:
            packed = ref.random_matrices(t, 1, 256, 1024, self.gen)[0]
            signs = fm.unpack(t, packed).in_signs
            act = ref.activations(x, signs, 1024)
            y = ref.rows(t, ref.rotated_rows(t, act, packed), packed).float()
            want = x @ fm.dequantize(t, packed).T
            self.assertLess(float((y - want).norm() / want.norm()), 0.02, t)

    def test_refusals(self):
        n, k = 256, 768
        for t, code in FITQ_CODES.items():
            good = ref.random_matrices(t, 2, n, k, self.gen)
            at = fm._Parts(code, n, k)

            def refused(text, change, good=good, t=t):
                bad = good.clone()
                change(bad.view(2, -1))
                with self.assertRaisesRegex(FitqError, text):
                    fm.check(t, bad, "w")

            def put(expert, start, value, dtype):
                def change(flat):
                    data = torch.tensor([value], dtype=dtype).view(torch.uint8)
                    flat[expert, start : start + data.numel()] = data

                return change

            def blocks(value):
                def change(flat):
                    for e in range(2):
                        put(e, at.header + 8, value, torch.int32)(flat)

                return change

            refused("magic", put(1, at.header, 0, torch.int32))
            other = 1102 if t != 1102 else 1103
            refused(
                rf"the type {other} \(FITQ .*under the type {t} \({code.name}\)",
                put(1, at.header + 12, other, torch.int32),
            )
            refused("the type 7 .unknown", put(0, at.header + 12, 7, torch.int32))
            refused(
                "different rotation",
                put(1, at.header + 8, 128 | 128 << 16, torch.int32),
            )
            refused("output rotation of 256", blocks(256 | 256 << 16))
            refused("input rotation of 512", blocks(512 | 128 << 16))
            refused("input rotation of 64", blocks(64 | 128 << 16))
            refused("not zero", put(0, at.used + 5, 1, torch.uint8))
            for value in (0.0, -1.0, float("nan"), float("inf")):
                refused("expert 1: the unit", put(1, at.header + 4, value, torch.float))
            for value in (0.0, 1e-40, float("nan"), float("inf")):
                refused(
                    "expert 0: a row scale", put(0, at.scales + 4, value, torch.float)
                )
            # numbers, but their product, which the kernels multiply with, is not
            refused("expert 1: a row scale", put(1, at.header + 4, 1e-37, torch.float))
            refused("expert 1: a row sum", put(1, at.sums + 4 * 200, 5, torch.int32))

            def flip(flat, last=at.scales - 1):
                flat[0, last] ^= 8  # the last word's high byte

            refused("expert 0: a row sum", flip)
            with self.assertRaisesRegex(FitqError, "bytes a row"):
                fm.check(t, good[..., :-1], "w")
            for shape, text in (
                ((200, 768), "ties 128 rows"),
                ((256, 640), "multiple of 256"),
                ((2304, 33024), "at most 32768"),
                ((128, 5120), "too few"),
            ):
                with self.assertRaisesRegex(FitqError, text):
                    fm.check_shape(t, *shape)

    def test_packing_refusals(self):
        code = fm.code_of("fq2p5")
        words = torch.zeros(16, 16, code.words, dtype=torch.int64)
        scale, none = torch.ones(256), torch.zeros(256, dtype=torch.bool)
        for text, args in (
            ("20 words, got 16", (words[..., :16], scale, none, none, 1.0)),
            ("scales must be fp32", (words, scale.half(), none, none, 1.0)),
            ("signs must be", (words, scale, none[:128], none, 1.0)),
            ("input rotation of 512", (words, scale, none, none, 1.0, 512)),
        ):
            with self.assertRaisesRegex(FitqError, text):
                fm.pack(code.type_id, *args)

    def test_codes_by_name(self):
        self.assertIs(fm.code_of("fq2"), fm.code_of(1108))
        for name in fm.OLD_NAMES:
            with self.assertRaisesRegex(FitqError, "a code of FITQ 1.0"):
                fm.code_of(name)
        for other in (1109, 1100, FITQ_2BIT, "fq7", "fitq2"):
            with self.assertRaisesRegex(FitqError, "no FITQ 2.0 code is"):
                fm.code_of(other)


class TestOldTwoBitCode(CustomTestCase):
    """What a checkpoint with FITQ 1.0's 2-bit code depends on."""

    def test_bytes(self):
        gen = torch.Generator().manual_seed(20)
        packed = ref.random_matrices(FITQ_2BIT, 2, 256, 1024, gen)
        weights = fitq.dequantize(packed)
        self.assertEqual(tuple(packed.shape), (2, 256, 264))
        self.assertEqual(ref.digest(as_bytes(packed)), "090cbf93d71544de")
        self.assertEqual(ref.digest(as_bytes(weights)), "f84ac5729d5ba4fc")
        # through the functions that take a type
        self.assertTrue(torch.equal(fm.dequantize(FITQ_2BIT, packed), weights))
        m, old = fm.unpack(FITQ_2BIT, packed), fitq.unpack(packed)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(m, old)))
        again = fm.pack(FITQ_2BIT, *(p[1] for p in m[:2]), *(p[1] for p in m[3:]))
        self.assertTrue(torch.equal(again, packed[1]))
        fm.check(FITQ_2BIT, packed, "w")
        self.assertEqual(fm.input_block(FITQ_2BIT, packed), 1024)
        with self.assertRaisesRegex(
            FitqError, "1024 of 1024 columns together, not 128"
        ):
            fm.pack(FITQ_2BIT, *(p[1] for p in m[:2]), *(p[1] for p in m[3:6]), 128)

    def test_modules(self):
        from sglang.kernels.ops.moe import fitq_moe

        built = []

        def load(name, *args, cuda_files, cuda_wrappers, **flags):
            made = [w for _, w in cuda_wrappers]
            built.append((name, ", ".join(map(str, args)), *cuda_files, *made))

        with patch.object(fitq_moe, "load_jit", load):
            fitq_moe._load_fitq_moe_vec_module.__wrapped__(0, (IQ3_NT, IQ1_KT))
            fitq_moe._load_fitq_moe_vec_module.__wrapped__(4, (IQ3_NT, IQ1_KT))
            fitq_moe._jit_fitq_moe_mmq_module.__wrapped__(64)
            fitq_moe._load_fitq_moe_staged_module.__wrapped__(64, (IQ3_NT, IQ1_KT))
        vec, mmq = "moe/fitq_moe_vec.cuh", "moe/fitq_moe_mmq.cuh"
        staged = "moe/fitq_moe_staged.cuh"
        self.assertEqual(
            built,
            [
                ("fitq_moe_vec", "172, 158", vec, "FitqMoeVec<172, 158>::run"),
                (
                    "fitq_moe_vec_multi",
                    "4, 172, 158",
                    vec,
                    "FitqMoeVecMulti<4, 172, 158>::run",
                ),
                ("fitq_moe_mmq", "64", mmq, "fitq_moe_mmq<64>"),
                (
                    "fitq_moe_staged",
                    "64, 172, 158",
                    staged,
                    "FitqMoeStaged<64, 172, 158>::run",
                ),
            ],
        )


class TestManifest(CustomTestCase):
    def _parse(self, raw, n=N, hidden=HID, inter=INTER):
        return parse_manifest(
            raw,
            n_routed_experts=n,
            hidden_size=hidden,
            moe_intermediate_size=inter,
            num_hidden_layers=2,
        )

    def _raw(self, groups=None, n=N, hot=None, group_of=None, **shape):
        shape = {"hidden": HID, "inter": INTER, **shape}
        return fx.manifest_dict_v2(
            hot or HOT, n, *shape.values(), groups or GROUPS, group_of or GROUP_OF
        )

    def test_every_type_in_one_layer(self):
        groups = {"iq3nt": IQ3_NT, "iq1kt": IQ1_KT, "fitq2": FITQ_2BIT, **FITQ_CODE_IDS}
        self.assertEqual(len(groups), 18)
        group_of = {0: {e + 1: g for e, g in enumerate(groups)}}
        raw = self._raw(groups, 19, {0: [0]}, group_of, hidden=5120, inter=2304)
        m = self._parse(raw, 19, 5120, 2304)
        self.assertEqual(
            [(g.name, g.w13_type, g.lo, g.hi) for g in m.groups_of(0)],
            [(name, t, i, i + 1) for i, (name, t) in enumerate(groups.items())],
        )
        for g in m.groups[3:]:
            bits = FITQ_CODES[g.w13_type].bits_per_value
            size = {"w1": 640 * bits + 12, "w3": 640 * bits + 12, "w2": 288 * bits + 12}
            self.assertEqual(g.row_bytes, size)
            whole = 2 * 2304 * g.row_bytes["w1"] + 5120 * g.row_bytes["w2"]
            self.assertEqual(whole, 3 * 2304 * 5120 * bits / 8 + 116736)

    def test_refusals(self):
        def refused(text, change, **shape):
            raw = self._raw(**shape)
            change(raw["cold_groups"])
            sizes = [shape.get("hidden", HID), shape.get("inter", INTER)]
            with self.assertRaisesRegex(HotColdManifestError, text):
                self._parse(raw, N, *sizes)

        def set_type(index, t, *projections):
            def change(groups):
                for p in projections or ("w1", "w3", "w2"):
                    groups[index]["ggml_type"][p] = t
                    if isinstance(t, int) and t != 1109:
                        groups[index]["row_bytes"][p] = cold_row_bytes(t, 256)

            return change

        def rename(index, name):
            return lambda groups: groups[index].update(name=name)

        self._parse(self._raw())
        refused("must be one of .*1124.*, got 1109", set_type(2, 1109))
        refused("got 'fq2' .fq2 is the type 1108.", set_type(2, "fq2"))
        refused("got 't3p5' .t3p5 is a code of FITQ 1.0", set_type(2, "t3p5"))
        refused(
            "holds w1, w3 and w2 of an expert or none, got w1 1106, w3 1106, w2 1112",
            set_type(2, FQ3, "w2"),
        )
        refused("got w1 1106, w3 1106, w2 22", set_type(2, IQ2_S, "w2"))
        refused("one group at most in one FITQ code", set_type(1, FQ3))
        refused("a group named fitq2 holds .* type 1020, got .1108", set_type(1, 1108))
        refused("a group named fq2 holds .* type 1108, got .1020", rename(1, "fq2"))
        refused("side data", lambda g: g[3]["row_bytes"].update(w2=96))
        # 320 rows of a gate matrix
        one = {layer: {e: "fq3" for e in of} for layer, of in GROUP_OF.items()}
        with self.assertRaisesRegex(HotColdManifestError, "w1: 320 rows; .* ties 128"):
            self._parse(self._raw({"fq3": FQ3}, group_of=one), inter=320)


class TestLayer(CustomTestCase):
    def setUp(self):
        self.enterContext(fx.cpu_moe_context())
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        plain = fx.random_cold_rows
        self.signs = torch.rand(HID, generator=torch.Generator().manual_seed(3)) < 0.5

        def rows(gen, shape, k, t):
            if t not in fm.FITQ_COLD_TYPES:
                return plain(gen, shape, k, t)
            return ref.random_matrices(t, *shape, k, gen, in_signs=self.signs)

        with patch.object(fx, "random_cold_rows", rows):
            self.ckpt = fx.build_toy_checkpoint_v2(
                os.path.join(self.tmp.name, "ckpt"),
                hot_sets=HOT,
                group_types=GROUPS,
                cold_group_of=GROUP_OF,
            )

    def _layer(self, layer_id):
        from sglang.srt.models import deepseek_v2

        mlp = deepseek_v2.DeepseekV2MoE(
            config=fx.toy_hf_config(self.ckpt.path),
            layer_id=layer_id,
            quant_config=fx.fp4_quant_config(),
            prefix=f"model.layers.{layer_id}.mlp",
            is_deepseek_v4=True,
        )
        fx.load_toy_layer(mlp, self.ckpt, layer_id)
        return mlp.experts.cold

    def test_load(self):
        cold = self._layer(0)
        self.assertEqual([g.name for g in cold.groups], list(GROUPS))
        for name, t in GROUPS.items():
            w13 = getattr(cold, f"w13_qweight_{name}").data
            w2 = getattr(cold, f"w2_qweight_{name}").data
            for part, p in ((w13[:, :INTER], "w1"), (w13[:, INTER:], "w3"), (w2, "w2")):
                self.assertTrue(torch.equal(part, self.ckpt.cold[(0, name, p)]))
        one = self._layer(1)
        self.assertIsNone(one.groups)
        self.assertEqual((one.w13_type, one.w2_type), (FQ3, FQ3))

    def test_the_cpu_reference(self):
        cold = self._layer(0)
        gen = torch.Generator().manual_seed(9)
        x = torch.randn(6, HID, generator=gen).bfloat16()
        ids = torch.tensor([[2, 0], [-1, 3], [3, 4], [-1, -1], [1, 5], [5, 2]]).int()
        weights = torch.rand(6, 2, generator=gen).bfloat16()
        got = cold(x, weights, ids)
        want = torch.zeros(6, HID)
        slots = [(g.name, i) for g in cold.groups for i in range(g.count)]
        for t in range(6):
            for r, slot in enumerate(ids[t].tolist()):
                if slot < 0:
                    continue
                group, at = slots[slot]
                gate, up, down = (
                    hc.dequantize_cold_rows(rows[at : at + 1], GROUPS[group])[0]
                    for rows in (
                        self.ckpt.cold[(0, group, p)] for p in ("w1", "w3", "w2")
                    )
                )
                h = torch.cat([gate @ x[t].float(), up @ x[t].float()])[None]
                a = swiglu(h, cold.swiglu_limit).float()[0]
                want[t] += float(weights[t, r]) * (down @ a)
        self.assertLess(float((got.float() - want).norm() / want.norm()), 0.02)

    def _refused(self, text, name, projection, *args):
        rows = self.ckpt.cold[(0, name, projection)]
        kept = rows.clone()
        gen = torch.Generator().manual_seed(5)
        rows.copy_(ref.random_matrices(args[0], *rows.shape[:2], 256, gen, *args[1:]))
        with self.assertRaisesRegex(HotColdManifestError, text):
            self._layer(0)
        rows.copy_(kept)

    def test_refused_at_load(self):
        # one rotated input a layer: across the groups, the 2-bit code of 1.0 included
        own = ~self.signs
        for name in ("fitq2", "fq1p5", "fq0p75"):
            self._refused("input signs of their own", name, "w3", GROUPS[name], own)
        text = "an input rotation of 128 columns, and 256 in the layer's matrices"
        self._refused(text, "fq3", "w1", FQ3, self.signs, 128)
        # a down matrix has an input of its own
        rows = self.ckpt.cold[(0, "fq3", "w2")]
        gen = torch.Generator().manual_seed(5)
        rows.copy_(ref.random_matrices(FQ3, 1, HID, INTER, gen, own, 128))
        self._layer(0)
        rows[0, 5, 6] ^= 1
        text = "cold tensor w2 of layer 0, cold group fq3: expert 0: a row sum"
        with self.assertRaisesRegex(HotColdManifestError, text):
            self._layer(0)

    def test_kernels_are_built_on_the_gpu_only(self):
        cold, built = self._layer(0), []
        cold.check_kernels()  # nothing to build off the GPU
        on_gpu = types.SimpleNamespace(is_cuda=True)
        with (
            patch.object(cold, "group_weights", lambda: ((on_gpu, on_gpu),) * 5),
            patch.object(cold, "_check_kernels_of", lambda *a, **k: None),
            patch.object(
                hotcold_fitq_codes, "build_kernels", lambda *a: built.append(a)
            ),
        ):
            cold.check_kernels()
        ((groups, shapes, _, weights),) = built
        self.assertEqual((groups, len(weights)), (cold.groups, 5))
        self.assertEqual(shapes, (2 * INTER, HID))


if __name__ == "__main__":
    unittest.main()
