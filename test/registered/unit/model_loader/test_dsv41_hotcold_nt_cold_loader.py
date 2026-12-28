"""Cold experts of ik_llama.cpp's nibble trellis types IQ4_NT and IQ3_NT in a hot/cold
checkpoint, on CPU: a row is stored as the kernels read it, the quantiser's row and the 16
bytes of its exact columns.

* The row bytes of the manifest are the served ones; a manifest with the quantiser's own
  row size (a checkpoint without the exact columns) is refused with the reason.
* A format 2 toy whose layer 0 has an IQ2_S group and an IQ3_NT group: the index check,
  production's DeepseekV2MoE, every byte of the rows in the parameters, and the exact
  columns of each expert (llama-quantize's companion tensors) in every row of its slot.
* Rows the kernels would read wrong are refused at load.
"""

import os
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch

from sglang.srt.model_loader import hotcold_manifest as hm
from sglang.srt.model_loader.gguf_ik import types as T
from sglang.srt.model_loader.gguf_ik.nt import with_exact_columns
from sglang.srt.model_loader.hotcold_manifest import (
    HotColdManifestError,
    attach_hotcold_manifest,
    check_cold_nt_rows,
    cold_row_bytes,
    parse_manifest,
)
from sglang.test import hotcold_fixture as fx
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kernels.ggml_quant_reference import random_rows
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

N, HID, INTER = 8, 256, 256
IQ2_S, IQ4_NT, IQ3_NT = 22, 171, 172
GROUPS = {"iq2s": IQ2_S, "iq3nt": IQ3_NT}
GROUP_OF = {
    0: {1: "iq3nt", 3: "iq2s", 4: "iq3nt", 6: "iq2s"},
    1: {0: "iq3nt", 4: "iq3nt", 5: "iq3nt", 7: "iq3nt"},
}


def companion(name, tensor_type, data, ne):
    return types.SimpleNamespace(
        name=name, tensor_type=tensor_type, data=data, shape=np.array(ne)
    )


def expert_rows(qtype, experts, n, k, rng):
    """(rows uint8 [experts, n, row bytes], columns [experts, 4], values [experts, 4, n]):
    the quantiser's rows and companions through the loader's own trailer."""
    t = T.by_id(qtype)
    cols = np.stack([rng.choice(k, 4, replace=False) for _ in range(experts)])
    vals = rng.integers(1, 0x7F80, (experts, 4, n)).astype("<u2")
    rows = with_exact_columns(
        t,
        "blk.0.ffn_gate_exps.weight",
        random_rows(qtype, experts * n, k, rng).reshape(experts, n, -1),
        companion("blk.0.ffn_gate_exps.nt_cols", 26, cols, (4, experts)),
        companion("blk.0.ffn_gate_exps.nt_vals", 30, vals, (n, 4, experts)),
    )
    return torch.from_numpy(rows), cols, vals


class TestColdNibbleTrellisRows(CustomTestCase):
    def test_row_bytes(self):
        self.assertEqual(cold_row_bytes(IQ3_NT, 5120), 48 + 40 * 48 + 16)
        self.assertEqual(cold_row_bytes(IQ3_NT, 2304), 24 + 18 * 48 + 16)
        self.assertEqual(cold_row_bytes(IQ4_NT, 5120), 48 + 40 * 64 + 16)
        self.assertEqual(cold_row_bytes(IQ4_NT, 2304), 24 + 18 * 64 + 16)
        for qtype, code in hm.COLD_NT_TYPES.items():
            t = T.by_id(qtype)
            self.assertEqual(code, T.NT_TYPES[t.name])
            for k in range(256, 256 * 40, 256):
                self.assertEqual(cold_row_bytes(qtype, k), T.served_row_size(t, k))
        with self.assertRaisesRegex(HotColdManifestError, "K % 256"):
            cold_row_bytes(IQ3_NT, 384)

    def test_a_manifest_without_the_exact_columns_is_refused(self):
        def parse(raw):
            return parse_manifest(
                raw,
                n_routed_experts=N,
                hidden_size=HID,
                moe_intermediate_size=INTER,
                num_hidden_layers=2,
            )

        raw = fx.manifest_dict_v2(fx.DEFAULT_HOT, N, HID, INTER, GROUPS, GROUP_OF)
        m = parse(raw)
        self.assertEqual(
            [(g.name, g.w13_type, g.lo, g.hi) for g in m.groups_of(0)],
            [("iq2s", IQ2_S, 0, 2), ("iq3nt", IQ3_NT, 2, 4)],
        )
        plain = T.row_size(T.by_id(IQ3_NT), HID)
        raw["cold_groups"][1]["row_bytes"] = {"w1": plain, "w3": plain, "w2": plain}
        with self.assertRaisesRegex(
            HotColdManifestError, "16 bytes of the row's exact columns"
        ):
            parse(raw)

    def test_rows_the_kernels_would_misread(self):
        rng = np.random.default_rng(5)
        for qtype, k in ((IQ3_NT, 2304), (IQ4_NT, 5120)):
            good, cols, _ = expert_rows(qtype, 3, 7, k, rng)
            check_cold_nt_rows(good, k, "w")
            none = good.clone()
            none[1, :, -16:] = 0  # an expert without exact columns
            check_cold_nt_rows(none, k, "w")
            header = good.clone()
            header[2, 4, 4 + k // 128] = 1  # the start of the row's symbol stream
            with self.assertRaisesRegex(HotColdManifestError, "are not zero"):
                check_cold_nt_rows(header, k, "w")
            outside = good.clone()
            outside[0, :, -16:-14] = torch.tensor([k % 256, k // 256])
            mixed = good.clone()
            mixed[0, 3, -16] ^= 1
            for bad in (outside, mixed):
                with self.assertRaisesRegex(HotColdManifestError, "exact columns"):
                    check_cold_nt_rows(bad, k, "w")


class TestColdNibbleTrellisLayer(CustomTestCase):
    def setUp(self):
        self.enterContext(fx.cpu_moe_context())
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        rng = np.random.default_rng(11)
        plain, self.exact = fx.random_cold_rows, []

        def rows(gen, shape, k, ggml_type):
            if ggml_type != IQ3_NT:
                return plain(gen, shape, k, ggml_type)
            out, cols, vals = expert_rows(ggml_type, *shape, k, rng)
            self.exact.append((out, cols, vals))
            return out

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
        self.assertIn("iq3nt (172/172, 120/120 B) 6 experts", "\n".join(logs.output))
        cold = self._layer(0)
        self.assertEqual([g.name for g in cold.groups], ["iq2s", "iq3nt"])
        w13, w2 = cold.w13_qweight_iq3nt.data, cold.w2_qweight_iq3nt.data
        self.assertEqual(tuple(w13.shape), (2, 2 * INTER, 120))
        for part, name in ((w13[:, :INTER], "w1"), (w13[:, INTER:], "w3"), (w2, "w2")):
            rows = self.ckpt.cold[(0, "iq3nt", name)]
            self.assertTrue(torch.equal(part, rows), name)
            (_, cols, vals) = next(e for e in self.exact if e[0] is rows)
            words = part[..., -16:].numpy().view("<u2")
            for slot in range(2):
                self.assertTrue((words[slot, :, :4] == cols[slot]).all())
                self.assertTrue((words[slot, :, 4:] == vals[slot].T).all())
        # a layer of one group keeps the names of a one-type layer
        one = self._layer(1)
        self.assertIsNone(one.groups)
        self.assertEqual((one.w13_type, one.w2_type), (IQ3_NT, IQ3_NT))
        self.assertTrue(
            torch.equal(one.w2_qweight.data, self.ckpt.cold[(1, "iq3nt", "w2")])
        )

    def test_a_bad_row_is_refused_at_load(self):
        rows = self.ckpt.cold[(0, "iq3nt", "w3")]
        rows[1, 5, 6] = 7  # 4 + 2 scale bytes, then the start of the stream
        with self.assertRaisesRegex(
            HotColdManifestError, "cold tensor w13 of layer 0, cold group iq3nt"
        ):
            self._layer(0)


if __name__ == "__main__":
    unittest.main()
