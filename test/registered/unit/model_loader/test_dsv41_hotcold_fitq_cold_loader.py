# The test vector is from FITQ by Morrowmake (https://github.com/Morrowmake/fitq),
# FORMAT.md section 6.8, CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/),
# Copyright 2026 Morrowmake.
"""Cold experts in FITQ's 2-bit code in a hot/cold checkpoint, on CPU.

* The format: the test vector of the code, the packed matrix there and back, the stored
  values bit for bit in the format's order of operations, the matrix itself against a
  product with dense Hadamard matrices.
* The checks: every malformed matrix is refused with what is wrong with it.
* The manifest: the row bytes, one group at most, all three projections or none, shapes
  the code or the kernels do not take.
* A format 2 toy whose layer 0 has an IQ2_S group and a 2-bit group: production's
  DeepseekV2MoE holds every byte, the CPU reference multiplies with the dequantised
  matrices, a matrix or a sign vector that does not belong is refused at load.
"""

import os
import tempfile
import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.quantization import hotcold as hc
from sglang.srt.model_loader import fitq
from sglang.srt.model_loader import hotcold_manifest as hm
from sglang.srt.model_loader.fitq import FITQ_2BIT, FitqError
from sglang.srt.model_loader.hotcold_manifest import (
    HotColdManifestError,
    attach_hotcold_manifest,
    cold_row_bytes,
    parse_manifest,
)
from sglang.test import hotcold_fixture as fx
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kernels import fitq_reference as ref
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

N, HID, INTER = 8, 256, 256
IQ2_S = 22
GROUPS = {"iq2s": IQ2_S, "fitq2": FITQ_2BIT}
GROUP_OF = {
    0: {1: "fitq2", 3: "iq2s", 4: "fitq2", 6: "iq2s"},
    1: {0: "fitq2", 4: "fitq2", 5: "fitq2", 7: "fitq2"},
}
WORDS = """87985AA5 155B24A3 4820F4C4 81B3AC98 703A0788 29A8E24D 89CA4F1D C5186E29
D37862A7 3AB14B11 69BF3DF8 4E0F25F8 FCBE64A0 3565EA15 8CC6CEC6 F6DAAD69"""
VALUES = """18 167 117 147 24 207 108 84 92 96 125 129 82 183 223 66
54 76 73 41 142 204 104 135 168 135 16 89 222 27 166 134
120 120 85 160 32 40 111 57 120 105 44 59 184 162 184 105
174 0 65 115 102 133 77 121 176 99 91 170 56 9 66 40"""
WEIGHTS = "BF2DADD8 3E824B99 BD6FEDC0 3E045C8C BF240FD8 3F014321 BDEB5EDD BE87C7B6"


def bits(value, dtype, as_dtype):
    return torch.tensor([value], dtype=dtype).view(as_dtype)


def hadamard(k):
    """A dense orthonormal Hadamard matrix of blocks of ``input_block(k)``."""
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < fitq.input_block(k):
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)]) / 2**0.5
    return torch.block_diag(*[h] * (k // h.shape[0]))


class TestFitqFormat(CustomTestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(1223)

    def test_the_formats_vector(self):
        words = torch.tensor([int(w, 16) for w in WORDS.split()])
        q = fitq.decode_words(words)
        self.assertEqual(q[:64].tolist(), [int(v) for v in VALUES.split()])
        self.assertEqual(int(q.long().sum()), 32953)
        self.assertEqual(int((torch.arange(1, 257) * q.long()).sum()), 0x0043D88E)
        # the value arithmetic, through a packed matrix whose first tile this is
        n = k = 256
        every = torch.randint(0, 1 << 32, (n // 16, k // 16, 16), generator=self.gen)
        every[0, 0] = words
        scale = bits(0x3555, torch.int16, torch.float16).expand(n).contiguous()
        unit = float(bits(0x3C99E99B, torch.int32, torch.float32))
        none = torch.zeros(k, dtype=torch.bool)
        packed = fitq.pack(every, scale, none, none, unit)
        got = fitq.dequantize(packed, stored=True)[0, :8]
        want = torch.tensor([int(w, 16) for w in WEIGHTS.split()])
        got = got.contiguous().view(torch.int32).long() & 0xFFFFFFFF
        self.assertTrue(torch.equal(got, want))

    def test_there_and_back(self):
        for n, k in ((128, 256), (256, 512), (384, 768), (1024, 5120)):
            packed = ref.random_matrices(2, n, k, self.gen)
            self.assertEqual(tuple(packed.shape), (2, n, cold_row_bytes(FITQ_2BIT, k)))
            fitq.check(packed, "w")
            m = fitq.unpack(packed)
            for i in range(2):
                again = fitq.pack(
                    m.words[i],
                    m.row_scale[i],
                    m.out_signs[i],
                    m.in_signs[i],
                    float(m.unit[i]),
                )
                self.assertTrue(torch.equal(again, packed[i]))
        # the matrix itself: stored = Hout D(out) W D(in) Hin
        n, k = 384, 768
        packed = ref.random_matrices(1, n, k, self.gen)[0]
        m = fitq.unpack(packed)
        sign = lambda flags: torch.where(flags, -1.0, 1.0).double()
        out = torch.block_diag(*[hadamard(128)] * (n // 128))
        w = out @ fitq.dequantize(packed, stored=True).double() @ hadamard(k)
        w = sign(m.out_signs)[:, None] * w * sign(m.in_signs)
        self.assertTrue(torch.allclose(fitq.dequantize(packed).double(), w, atol=1e-8))

    def test_refusals(self):
        n, k = 256, 768
        good = ref.random_matrices(2, n, k, self.gen)
        at = fitq._Parts(n, k)

        def refused(text, change):
            bad = good.clone()
            change(bad.view(2, -1))
            with self.assertRaisesRegex(FitqError, text):
                fitq.check(bad, "w")

        def put(expert, start, value, dtype):
            def change(flat):
                data = torch.tensor([value], dtype=dtype).view(torch.uint8)
                flat[expert, start : start + data.numel()] = data

            return change

        nan, inf = float("nan"), float("inf")
        refused("magic", put(1, at.header, 0, torch.int32))
        refused("rotation blocks", put(0, at.header + 8, 512 | 128 << 16, torch.int32))
        refused("rotation blocks", put(1, at.header + 12, 1, torch.int32))
        refused("not zero", put(0, at.used + 5, 1, torch.uint8))
        for value in (0.0, -1.0, nan, inf):
            refused("expert 1: the unit", put(1, at.header + 4, value, torch.float32))
        for value in (0.0, nan, inf):
            refused("expert 0: a row scale", put(0, at.scales + 6, value, torch.half))
        # a number, but the product the kernels multiply with is zero
        refused("expert 1: a row scale", put(1, at.header + 4, 1e-44, torch.float32))
        refused("expert 1: a row sum", put(1, at.sums + 4 * 200, 5, torch.int32))

        def flip(flat):
            flat[0, 1000] ^= 4  # a code

        refused("expert 0: a row sum", flip)
        for shape, text in (
            ((200, 768), "ties 128 rows"),
            ((256, 640), "input blocks of 256"),
            ((256, 4096), "input blocks of 256"),
            ((2304, 33792), "at most 32768"),
            ((128, 5120), "too few"),
        ):
            with self.assertRaisesRegex(FitqError, text):
                fitq.check_shape(*shape)


class TestColdFitqManifest(CustomTestCase):
    def _parse(self, raw, hidden=HID, inter=INTER):
        return parse_manifest(
            raw,
            n_routed_experts=N,
            hidden_size=hidden,
            moe_intermediate_size=inter,
            num_hidden_layers=2,
        )

    def _raw(self, groups=GROUPS, hidden=HID, inter=INTER, group_of=GROUP_OF):
        return fx.manifest_dict_v2(fx.DEFAULT_HOT, N, hidden, inter, groups, group_of)

    def test_a_group(self):
        m = self._parse(self._raw(hidden=5120, inter=2304), 5120, 2304)
        self.assertEqual(
            [(g.name, g.w13_type, g.lo, g.hi) for g in m.groups_of(0)],
            [("iq2s", IQ2_S, 0, 2), ("fitq2", FITQ_2BIT, 2, 4)],
        )
        group = m.groups[1]
        self.assertEqual(group.row_bytes, {"w1": 1288, "w3": 1288, "w2": 584})
        whole = 2 * 2304 * 1288 + 5120 * 584
        self.assertEqual(whole, 8925184)  # an expert, everything counted

    def test_refusals(self):
        raw = self._raw()
        raw["cold_groups"][1]["row_bytes"]["w2"] -= 8  # the codes alone
        with self.assertRaisesRegex(HotColdManifestError, "side data"):
            self._parse(raw)
        raw = self._raw()
        raw["cold_groups"][1]["ggml_type"]["w2"] = IQ2_S
        raw["cold_groups"][1]["row_bytes"]["w2"] = cold_row_bytes(IQ2_S, INTER)
        with self.assertRaisesRegex(HotColdManifestError, "w1, w3 and w2 of an expert"):
            self._parse(raw)
        two = {
            0: {1: "fitq2", 3: "again", 4: "fitq2", 6: "again"},
            1: {0: "fitq2", 4: "fitq2", 5: "fitq2", 7: "fitq2"},
        }
        raw = self._raw({"again": FITQ_2BIT, "fitq2": FITQ_2BIT}, group_of=two)
        with self.assertRaisesRegex(HotColdManifestError, "one group at most"):
            self._parse(raw)
        raw = self._raw(hidden=5120, inter=2048)
        with self.assertRaisesRegex(HotColdManifestError, "input blocks of 256"):
            self._parse(raw, 5120, 2048)


class TestColdFitqLayer(CustomTestCase):
    def setUp(self):
        self.enterContext(fx.cpu_moe_context())
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        plain = fx.random_cold_rows
        signs = torch.rand(HID, generator=torch.Generator().manual_seed(3)) < 0.5

        def rows(gen, shape, k, ggml_type):
            if ggml_type != FITQ_2BIT:
                return plain(gen, shape, k, ggml_type)
            return ref.random_matrices(*shape, k, gen, in_signs=signs)

        with patch.object(fx, "random_cold_rows", rows):
            self.ckpt = fx.build_toy_checkpoint_v2(
                os.path.join(self.tmp.name, "ckpt"),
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

    def test_index_and_load(self):
        config = fx.toy_hf_config()
        config.hotcold = {"manifest": "hotcold.json"}
        with self.assertLogs(hm.logger, "INFO") as logs:
            attach_hotcold_manifest([config], self.ckpt.path)
        self.assertIn("fitq2 (1020/1020, 72/72 B) 6 experts", "\n".join(logs.output))
        cold = self._layer(0)
        self.assertEqual([g.name for g in cold.groups], ["iq2s", "fitq2"])
        w13, w2 = cold.w13_qweight_fitq2.data, cold.w2_qweight_fitq2.data
        for part, name in ((w13[:, :INTER], "w1"), (w13[:, INTER:], "w3"), (w2, "w2")):
            self.assertTrue(torch.equal(part, self.ckpt.cold[(0, "fitq2", name)]), name)
        one = self._layer(1)
        self.assertIsNone(one.groups)
        self.assertEqual((one.w13_type, one.w2_type), (FITQ_2BIT, FITQ_2BIT))

    def test_the_cpu_reference(self):
        cold = self._layer(0)
        gen = torch.Generator().manual_seed(9)
        x = torch.randn(5, HID, generator=gen).bfloat16()
        ids = torch.tensor([[2, 0], [-1, 3], [3, 2], [-1, -1], [1, 2]]).int()
        weights = torch.rand(5, 2, generator=gen).bfloat16()
        got = cold(x, weights, ids)
        limit = cold.swiglu_limit
        want = torch.zeros(5, HID)
        name = {0: ("iq2s", 0), 1: ("iq2s", 1), 2: ("fitq2", 0), 3: ("fitq2", 1)}
        for t in range(5):
            for r, slot in enumerate(ids[t].tolist()):
                if slot < 0:
                    continue
                group, at = name[slot]
                gate, up, down = (
                    hc.dequantize_cold_rows(rows[at : at + 1], GROUPS[group])[0]
                    for rows in (
                        self.ckpt.cold[(0, group, p)] for p in ("w1", "w3", "w2")
                    )
                )
                h = torch.cat([gate @ x[t].float(), up @ x[t].float()])[None]
                a = ref.swiglu(h, limit).float()[0]
                want[t] += float(weights[t, r]) * (down @ a)
        error = (got.float() - want).norm() / want.norm()
        self.assertLess(float(error), 0.02)
        self.assertEqual(float(got[3].abs().sum()), 0.0)

    def test_a_bad_matrix_is_refused_at_load(self):
        rows = self.ckpt.cold[(0, "fitq2", "w3")]
        rows[1, 5, 6] ^= 1  # a code
        with self.assertRaisesRegex(
            HotColdManifestError,
            "cold tensor w13 of layer 0, cold group fitq2: expert 1: a row sum",
        ):
            self._layer(0)

    def test_input_signs_of_its_own_are_refused(self):
        for name, expert in (("w3", 1), ("w1", 0)):
            rows = self.ckpt.cold[(0, "fitq2", name)]
            kept = rows.clone()
            at = fitq._Parts(INTER, HID).in_signs
            rows.view(2, -1)[expert, at + 3] ^= 16
            with self.assertRaisesRegex(
                HotColdManifestError, "input signs of their own"
            ):
                self._layer(0)
            rows.copy_(kept)
        self._layer(0)


if __name__ == "__main__":
    unittest.main()
