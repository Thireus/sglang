"""Hot/cold checkpoints of format dsv41-hotcold/2: cold experts in groups of their own
ggml types, on CPU.

* The manifest: a format 1 manifest reads as one group g0 with the slots it always had;
  a format 2 manifest's groups, their group-major slot ranges, the remap round trip,
  the parameter names (a layer with one group keeps the format 1 names) and every
  refusal (a type outside the cold types, w1 and w3 of two types, a cold_group list of
  the wrong length or naming an unknown group, a group name the tensor names cannot
  carry, an expert listed twice, cold_quant in format 2, groups in format 1).
* The checkpoint index: the type tag, shape and presence of every group's tensors, and
  no cold tensor the manifest does not name.
* The layer: production's DeepseekV2MoE built from a format 2 toy (layer 0 two groups,
  IQ2_S and Q8_0, interleaved by expert id; layer 1 one group), loaded through
  HotColdWeightMap.take, against the float reference of the checkpoint's own tensors;
  the cold tier's output against the one-group layers of each group on the same
  routes; the imatrix collector counting the layer's slots.

Q8_0 stands for a second cold type here because gguf-py dequantises it (the CPU
reference); it is added to the cold types for these tests where the table lacks it.
The kernels (bit equality of each route's row with a one-type layer, CUDA graphs) are
GPU tests: test_dsv41_hotcold_cold_groups_gpu.py.
"""

import copy
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization import hotcold as hc
from sglang.srt.model_loader import hotcold_manifest as hm
from sglang.srt.model_loader.hotcold_manifest import (
    HotColdManifestError,
    HotColdWeightMap,
    attach_hotcold_manifest,
    parse_manifest,
)
from sglang.test import hotcold_fixture as fx
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

N, HID, INTER = 8, 256, 256
LIMIT = 10.0


def _q8_cold_type():
    """Q8_0 as a cold type for a test when the table lacks it."""
    return patch.dict(hm.COLD_GGML_TYPES, {fx.Q8_0: (0, 272)})


class _Base(CustomTestCase):
    def setUp(self):
        if fx.Q8_0 not in hm.COLD_GGML_TYPES:
            self.enterContext(_q8_cold_type())


def parse(raw, layers=2):
    return parse_manifest(
        raw,
        n_routed_experts=N,
        hidden_size=HID,
        moe_intermediate_size=INTER,
        num_hidden_layers=layers,
    )


def v2_manifest():
    return fx.manifest_dict_v2(
        fx.DEFAULT_HOT, N, HID, INTER, fx.DEFAULT_GROUPS, fx.DEFAULT_COLD_GROUP_OF
    )


class TestManifestV2(_Base):
    def test_format_1_is_one_group_with_its_slots(self):
        m = parse(fx.manifest_dict(fx.DEFAULT_HOT, N, HID, INTER))
        self.assertEqual((m.version, m.format), (1, "dsv41-hotcold/1"))
        self.assertEqual([g.name for g in m.groups], ["g0"])
        for layer in (0, 1):
            entry = m.layer(layer)
            self.assertEqual(entry.cold_slot, {e: s for s, e in enumerate(entry.cold)})
            (g,) = m.groups_of(layer)
            self.assertEqual(
                (g.name, g.w13_type, g.w2_type, g.lo, g.hi), ("g0", 22, 22, 0, 4)
            )
            self.assertEqual(m.cold_param_suffix(layer, "g0"), "")
            self.assertEqual(
                [n for _, _, n in m.cold_tensors(layer)],
                [
                    f"layers.{layer}.ffn.experts_cold.{p}.qweight"
                    for p in ("w1", "w3", "w2")
                ],
            )
        self.assertEqual((m.w13_type, m.w2_type), (22, 22))

    def test_groups_slots_and_names(self):
        m = parse(v2_manifest())
        self.assertEqual((m.version, m.format), (2, "dsv41-hotcold/2"))
        self.assertEqual([g.name for g in m.groups], ["iq2s", "q8"])
        # layer 0: cold [1, 3, 4, 6], groups q8 iq2s q8 iq2s -> slots iq2s 3, 6 then q8 1, 4
        entry = m.layer(0)
        self.assertEqual(entry.cold_slot, {3: 0, 6: 1, 1: 2, 4: 3})
        self.assertEqual(m.slot_experts(0), (3, 6, 1, 4))
        self.assertEqual(
            [(g.name, g.w13_type, g.w2_type, g.lo, g.hi) for g in m.groups_of(0)],
            [("iq2s", 22, 22, 0, 2), ("q8", 8, 8, 2, 4)],
        )
        self.assertEqual(m.cold_param_suffix(0, "q8"), "_q8")
        # layer 1: one group in use -> the one-type names, the q8 group absent
        self.assertEqual([g.name for g in m.groups_of(1)], ["iq2s"])
        self.assertEqual(m.cold_param_suffix(1, "iq2s"), "")
        self.assertEqual(
            [n for _, _, n in m.cold_tensors(1)],
            [f"layers.1.ffn.experts_cold.iq2s.{p}.qweight" for p in ("w1", "w3", "w2")],
        )
        # the remap tables send each expert to its group-major slot
        for layer in (0, 1):
            _, remap_cold = m.remap_tables(layer)
            experts = m.slot_experts(layer)
            for e in range(N):
                s = int(remap_cold[e + 1])
                if e in m.layer(layer).cold_slot:
                    self.assertEqual(experts[s], e)
                else:
                    self.assertEqual(s, -1)
        self.assertEqual(m.ggml_type, {})
        with self.assertRaisesRegex(HotColdManifestError, "groups_of"):
            m.w13_type

    def test_one_group_v2_reads_its_types(self):
        raw = fx.manifest_dict_v2(
            fx.DEFAULT_HOT,
            N,
            HID,
            INTER,
            {"iq2s": 22},
            {
                0: {e: "iq2s" for e in (1, 3, 4, 6)},
                1: {e: "iq2s" for e in (0, 4, 5, 7)},
            },
        )
        m = parse(raw)
        self.assertEqual((m.w13_type, m.w2_type), (22, 22))
        self.assertEqual(m.layer(0).cold_slot, {1: 0, 3: 1, 4: 2, 6: 3})

    def test_refusals(self):
        def refused(mutate, needle):
            raw = v2_manifest()
            mutate(raw)
            with self.assertRaises(HotColdManifestError) as ctx:
                parse(raw)
            self.assertIn(needle, str(ctx.exception))

        def set_type(raw, proj, t):
            raw["cold_groups"][1]["ggml_type"][proj] = t

        refused(
            lambda r: set_type(r, "w2", 999),
            "cold_groups[1].ggml_type.w2 must be one of",
        )
        refused(lambda r: set_type(r, "w3", 22), "w1 and w3 must share one ggml type")
        refused(
            lambda r: r["cold_groups"][0]["row_bytes"].update(w1=1),
            "cold_groups[0].row_bytes.w1 1 differs",
        )
        refused(
            lambda r: r["layers"]["0"]["cold_group"].pop(),
            "layers[0]: cold_group must list one group a cold expert (4)",
        )
        refused(lambda r: r["layers"]["1"].pop("cold_group"), "layers[1]: cold_group")
        refused(
            lambda r: r["layers"]["0"]["cold_group"].__setitem__(0, "nope"),
            "names groups not in cold_groups: ['nope']",
        )
        for bad in ("w1", "Bad", "a.b", "", "experts_cold", 3):
            refused(
                lambda r, bad=bad: r["cold_groups"][0].__setitem__("name", bad),
                "cold_groups[0].name",
            )
        refused(
            lambda r: r["cold_groups"].append(copy.deepcopy(r["cold_groups"][0])),
            "group 'iq2s' named twice",
        )
        refused(
            lambda r: r.__setitem__("cold_groups", []),
            "cold_groups must be a non-empty",
        )
        refused(
            lambda r: r.__setitem__(
                "cold_quant",
                fx.manifest_dict(fx.DEFAULT_HOT, N, HID, INTER)["cold_quant"],
            ),
            "not cold_quant",
        )

        def twice(r):  # an expert in two groups: listed twice in cold
            layer = r["layers"]["0"]
            layer["cold"] = [1, 3, 3, 6]
            layer["hot"] = [0, 2, 4, 5, 7]

        refused(twice, "cold is not strictly ascending")
        v1 = fx.manifest_dict(fx.DEFAULT_HOT, N, HID, INTER)
        v1["cold_groups"] = v2_manifest()["cold_groups"]
        with self.assertRaisesRegex(HotColdManifestError, "cold_groups needs format"):
            parse(v1)
        v1 = fx.manifest_dict(fx.DEFAULT_HOT, N, HID, INTER)
        v1["layers"]["0"]["cold_group"] = ["g0"] * 4
        with self.assertRaisesRegex(HotColdManifestError, "cold_group needs format"):
            parse(v1)


class TestCheckpointIndexV2(_Base):
    def setUp(self):
        super().setUp()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _build(self, name="ckpt", **kw):
        return fx.build_toy_checkpoint_v2(os.path.join(self.tmp.name, name), **kw)

    def _attach(self, ckpt):
        config = fx.toy_hf_config()
        config.hotcold = {"manifest": "hotcold.json"}
        return attach_hotcold_manifest([config], ckpt.path)

    def test_good_index_attaches(self):
        ckpt = self._build()
        with self.assertLogs(hm.logger, "INFO") as logs:
            m = self._attach(ckpt)
        self.assertEqual(m.version, 2)
        line = "\n".join(logs.output)
        self.assertIn("format dsv41-hotcold/2", line)
        self.assertIn("cold groups iq2s (22/22, 82/82 B) 6 experts in 2 layers", line)
        self.assertIn("q8 (8/8, 272/272 B) 2 experts in 1 layers", line)

    def test_refusals(self):
        cases = {
            "untagged": (dict(tag_types=False), "shard type tag None differs"),
            "a format 1 name": (
                dict(extra_index={"layers.0.ffn.experts_cold.w1.qweight": "x"}),
                "a cold tensor the manifest does not name",
            ),
            "a group not in this layer": (
                dict(extra_index={"layers.1.ffn.experts_cold.q8.w1.qweight": "x"}),
                "layers.1.ffn.experts_cold.q8.w1.qweight: a cold tensor the manifest",
            ),
        }
        for label, (kw, needle) in cases.items():
            with self.subTest(label):
                ckpt = self._build(label.replace(" ", "-"), **kw)
                with self.assertRaises(HotColdManifestError) as ctx:
                    self._attach(ckpt)
                self.assertIn(needle, str(ctx.exception))

    def test_wrong_type_tag_and_shape(self):
        ckpt = self._build()
        manifest = json.load(open(os.path.join(ckpt.path, "hotcold.json")))
        # the shard holds q8 rows of layer 0 but the manifest says the group is IQ2_S
        manifest["cold_groups"][1]["ggml_type"] = {"w1": 22, "w3": 22, "w2": 22}
        manifest["cold_groups"][1]["row_bytes"] = {"w1": 82, "w3": 82, "w2": 82}
        with open(os.path.join(ckpt.path, "hotcold.json"), "w") as f:
            json.dump(manifest, f)
        hm._CACHE.clear()
        with self.assertRaises(HotColdManifestError) as ctx:
            self._attach(ckpt)
        text = str(ctx.exception)
        self.assertIn(
            "layers.0.ffn.experts_cold.q8.w1.qweight: shard type tag '8'", text
        )
        self.assertIn("needs [2, *, 82]", text)

    def test_missing_group_tensor(self):
        ckpt = self._build()
        index_path = os.path.join(ckpt.path, "model.safetensors.index.json")
        index = json.load(open(index_path))
        del index["weight_map"]["layers.0.ffn.experts_cold.q8.w2.qweight"]
        json.dump(index, open(index_path, "w"))
        with self.assertRaisesRegex(HotColdManifestError, "q8.w2.qweight: missing"):
            self._attach(ckpt)


class TestColdGroupsLayer(_Base):
    """Production's DeepseekV2MoE from the format 2 toy."""

    def setUp(self):
        super().setUp()
        self.stack = self.enterContext(fx.cpu_moe_context())
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ckpt = fx.build_toy_checkpoint_v2(os.path.join(self.tmp.name, "ckpt"))
        self.gen = torch.Generator().manual_seed(7)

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
        experts = mlp.experts
        experts.hot.forward = fx.hot_reference_forward(experts.hot)
        return experts

    def _routes(self, pool, tokens=9, top_k=3):
        ids = torch.stack(
            [
                torch.tensor(pool)[
                    torch.randperm(len(pool), generator=self.gen)[:top_k]
                ]
                for _ in range(tokens)
            ]
        )
        return ids.to(torch.int32), torch.rand(tokens, top_k, generator=self.gen) + 0.1

    def test_parameters_and_load(self):
        experts = self._layer(0)
        cold = experts.cold
        self.assertEqual([g.name for g in cold.groups], ["iq2s", "q8"])
        names = {n: tuple(p.shape) for n, p in cold.named_parameters()}
        self.assertEqual(
            names,
            {
                "w13_qweight_iq2s": (2, 2 * INTER, 82),
                "w2_qweight_iq2s": (2, HID, 82),
                "w13_qweight_q8": (2, 2 * INTER, 272),
                "w2_qweight_q8": (2, HID, 272),
            },
        )
        # the q8 group's slot 1 is expert 4 (layer 0 slots: 3, 6 | 1, 4)
        self.assertTrue(
            torch.equal(
                cold.w13_qweight_q8.data[1, :INTER], self.ckpt.cold[(0, "q8", "w1")][1]
            )
        )
        self.assertEqual(cold.decode_align_block(1), 0)
        self.assertEqual(len(cold.qweights()), 4)
        one = self._layer(1).cold
        self.assertIsNone(one.groups)
        self.assertEqual(
            sorted(n for n, _ in one.named_parameters()), ["w13_qweight", "w2_qweight"]
        )

    def test_matches_dense_reference(self):
        x = torch.randn(9, HID, generator=self.gen) * 1.5
        for layer in (0, 1):
            experts = self._layer(layer)
            cold = sorted(self.ckpt.cold_group_of[layer])
            for label, pool in {"all cold": cold, "mixed": list(range(N))}.items():
                with self.subTest(layer=layer, routes=label):
                    ids, w = self._routes(pool)
                    with torch.no_grad():
                        got = experts(x, StandardTopKOutput(w, ids, torch.zeros(9, N)))
                    ref, clamped = fx.dense_moe_reference(
                        self.ckpt, layer, x, ids, w, LIMIT
                    )
                    scale = ref.abs().max().item()
                    torch.testing.assert_close(
                        got.double(), ref, rtol=0, atol=1e-5 * scale
                    )

    def test_each_route_as_a_one_type_layer(self):
        """The cold tier of two groups against two one-type layers on the same routes:
        each route's row, and the sum over the merged rows."""
        experts = self._layer(0)
        cold = experts.cold
        x = torch.randn(9, HID, generator=self.gen)
        ids, w = self._routes([1, 3, 4, 6, 0, 2], top_k=3)
        _, cold_ids = experts.split_routes(ids)
        rows = []
        for g, (w13, w2) in zip(cold.groups, cold.group_weights()):
            one = hc.ColdGGUFExperts(
                num_cold=g.count,
                hidden_size=HID,
                intermediate_size=INTER,
                w13_type=g.w13_type,
                w2_type=g.w2_type,
                swiglu_limit=LIMIT,
                layer_id=0,
            )
            one.w13_qweight.data.copy_(w13.data)
            one.w2_qweight.data.copy_(w2.data)
            local = torch.where(
                (cold_ids >= g.lo) & (cold_ids < g.hi), cold_ids - g.lo, -1
            )
            y = hc.cold_moe(
                x,
                one.w13_qweight,
                one.w2_qweight,
                w,
                local,
                g.w13_type,
                g.w2_type,
                LIMIT,
                reference_weights=one.reference_weights(),
                rows_only=True,
            )
            rows.append((local, y))
        merged = torch.zeros_like(rows[0][1])
        for local, y in rows:
            mask = (local >= 0).view(-1, 1)
            merged = torch.where(mask, y, merged)
        with torch.no_grad():
            got = cold(x, w, cold_ids)
        want = hc._reference_weight_and_sum(merged, w, cold_ids, 9, 3)
        self.assertTrue(torch.equal(got, want))

    def test_imatrix_counts_the_layers_slots(self):
        experts = self._layer(0)
        x = torch.randn(9, HID, generator=self.gen)
        ids, w = self._routes([1, 3, 4, 6], top_k=3)
        _, cold_ids = experts.split_routes(ids)
        cold = experts.cold
        collector = hc.HotColdImatrixCollector(self.tmp.name)
        collector.set_num_slots(0, 4, HID, INTER, "cpu")
        with torch.no_grad():
            hc.cold_moe_groups(
                x,
                cold.groups,
                cold.group_weights(),
                tuple(getattr(cold, f"slot_table_{g.name}") for g in cold.groups),
                w,
                cold_ids,
                LIMIT,
                layer_id=0,
                reference_weights=cold.reference_weights(),
                collector=collector,
            )
        counts = collector.count[0].tolist()
        flat = cold_ids.reshape(-1)
        self.assertEqual(counts, [int((flat == s).sum()) for s in range(4)])
        self.assertEqual(sum(counts), 27)
        # the gate/up inputs counted on the slot of each route's expert
        x2 = torch.zeros(4, HID, dtype=torch.float64)
        for t in range(9):
            for k in range(3):
                x2[int(cold_ids[t, k])] += x[t].double() ** 2
        torch.testing.assert_close(collector.sum_x2[0], x2)


class TestWeightMapV2Refusals(_Base):
    def test_names_of_the_wrong_format(self):
        m = parse(v2_manifest())
        wm = HotColdWeightMap(m, (0, 2))
        with self.assertRaisesRegex(HotColdManifestError, "a format 1 cold tensor"):
            wm.take(
                "model.layers.0.mlp.experts_cold.gate_proj.qweight", torch.zeros(1), {}
            )
        with self.assertRaisesRegex(
            HotColdManifestError, "holds no cold expert of layer 1"
        ):
            wm.take(
                "model.layers.1.mlp.experts_cold.q8.gate_proj.qweight",
                torch.zeros(1),
                {},
            )
        v1 = HotColdWeightMap(parse(fx.manifest_dict(fx.DEFAULT_HOT, N, HID, INTER)))
        with self.assertRaisesRegex(HotColdManifestError, "a cold group's tensor"):
            v1.take(
                "model.layers.0.mlp.experts_cold.iq2s.gate_proj.qweight",
                torch.zeros(1),
                {},
            )


if __name__ == "__main__":
    unittest.main()
