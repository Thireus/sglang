"""prism.hadamard: GGUF files that store Hadamard-rotated weights (CPU tests).

- the transform is ik_llama.cpp's fast_ht bit for bit (numpy port and torch
  path), and it is the normalised Walsh-Hadamard matrix;
- the metadata is read as ik reads it, and every case the fork does not serve
  is refused;
- a rotated layer, embedding table and Gated-DeltaNet out_proj (both value-head
  orders) give the unrotated model's products through GGUFLinearMethod;
- the plan finds the fused module of every listed tensor, refuses a fused
  module rotated in part, gives a tied output head the rotation, and slices the
  signs of a tensor-parallel shard;
- a rotated matrix the file stores unquantised is never built as a dense layer
  that would not rotate its input.
"""

import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.layers.quantization import gguf_hadamard as R
from sglang.srt.layers.quantization.gguf import (
    GGUFConfig,
    GGUFEmbeddingMethod,
    GGUFLinearMethod,
)
from sglang.srt.layers.quantization.gguf_dense import GGUFFileMatrices
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.model_loader import gguf_hadamard as P
from sglang.srt.model_loader.gguf_ik import TensorInfo, open_gguf
from sglang.srt.model_loader.gguf_name_maps import Qwen3_5GGUFWeightTransform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

N_K, N_V, D_K, D_V, HIDDEN = 2, 6, 128, 128, 256


def sylvester(n):
    h = np.ones((1, 1))
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(n)


class Field:
    def __init__(self, v):
        self.v = v

    def contents(self):
        return self.v


def fields(**kv):
    out = {"general.architecture": Field(kv.pop("arch", "qwen35"))}
    for k, v in kv.items():
        out[P.KEY + k] = Field(v)
    return out


def rotate_rows(w, block, signs):
    """The file's rows of a rotated weight: H D w for every row (the Prism layout)."""
    w = np.asarray(w, np.float32)
    if signs is not None:
        w = w * signs
    return R.block_hadamard_reference(w, block)


class TestTransform(CustomTestCase):
    def test_scale_is_ik_fp32_product(self):
        self.assertEqual(R.ik_hadamard_scale(2), float(np.float32(0.707106781)))
        s = np.float32(1)
        for _ in range(7):
            s = np.float32(s * np.float32(0.707106781))
        self.assertEqual(R.ik_hadamard_scale(128), float(s))

    def test_reference_is_the_normalised_matrix(self):
        rng = np.random.default_rng(1)
        for b in (2, 8, 64, 512):
            x = rng.standard_normal((3, 4 * b)).astype(np.float32)
            got = R.block_hadamard_reference(x, b).astype(np.float64)
            want = (x.astype(np.float64).reshape(-1, b) @ sylvester(b)).reshape(x.shape)
            self.assertLess(np.max(np.abs(got - want)), 1e-5 * np.sqrt(b))
            back = R.block_hadamard_reference(got.astype(np.float32), b)
            self.assertLess(np.max(np.abs(back - x)), 1e-5 * np.sqrt(b))

    def test_torch_path_equals_reference_bit_for_bit(self):
        rng = np.random.default_rng(2)
        for b in (2, 4, 8, 16, 128, 1024, 4096):
            x = (rng.standard_normal((5, 2 * b)) * 10).astype(np.float32)
            got = R.block_hadamard(torch.from_numpy(x), b).numpy()
            self.assertTrue(np.array_equal(got, R.block_hadamard_reference(x, b)), b)

    def test_rotation_object(self):
        rng = np.random.default_rng(3)
        b, w = 64, 256
        signs = rng.choice([-1.0, 1.0], size=w).astype(np.float32)
        rot = R.HadamardRotation(b, torch.from_numpy(signs))
        x = rng.standard_normal((4, w)).astype(np.float32)
        fwd = rot.rotate_input(torch.from_numpy(x)).numpy()
        self.assertTrue(np.array_equal(fwd, R.block_hadamard_reference(x * signs, b)))
        inv = rot.unrotate_rows(torch.from_numpy(x)).numpy()
        self.assertTrue(np.array_equal(inv, R.block_hadamard_reference(x, b) * signs))
        bf = rot.rotate_input(torch.from_numpy(x).bfloat16())
        self.assertEqual(bf.dtype, torch.bfloat16)
        with self.assertRaises(ValueError):
            rot.rotate_input(torch.zeros(2, 128))
        with self.assertRaises(ValueError):
            R.HadamardRotation(48, None)


class TestMetadata(CustomTestCase):
    NE0 = {"blk.0.attn_q.weight": 256, "blk.0.ffn_down.weight": 512}

    def good(self, **over):
        kv = dict(
            version=1,
            block_size=128,
            weight_names=["blk.0.attn_q.weight", "blk.0.gone.weight"],
            inverse_weight_names=["blk.0.ffn_down.weight"],
            sign_widths=[256, 512],
            sign_values=[1, -1] * 128 + [-1] * 512,
        )
        kv.update(over)
        return fields(**kv)

    def test_reads_as_ik(self):
        p = P.read_prism_hadamard(self.good(), self.NE0, "qwen35")
        self.assertEqual((p.version, p.block_size), (1, 128))
        self.assertEqual(sorted(p.tensors), sorted(self.NE0))
        self.assertEqual(p.absent, ["blk.0.gone.weight"])
        self.assertTrue(np.array_equal(p.signs[512], -np.ones(512, np.float32)))
        self.assertEqual(p.signs[256][:2].tolist(), [1.0, -1.0])
        self.assertIsNone(P.read_prism_hadamard(fields(), self.NE0, "qwen35"))
        none = self.good(weight_names=[], inverse_weight_names=[])
        self.assertIsNone(P.read_prism_hadamard(none, self.NE0, "qwen35"))
        nosigns = P.read_prism_hadamard(
            self.good(sign_widths=[], sign_values=[]), self.NE0, "qwen35"
        )
        self.assertIsNone(nosigns.signs_for(256))

    def test_refusals(self):
        bad = {
            "arch": (self.good(), "qwen35moe"),
            "qwen4exp": (self.good(), "qwen4exp"),
            "version": (self.good(version=3), "qwen35"),
            "block": (self.good(block_size=96), "qwen35"),
            "block0": (self.good(block_size=0), "qwen35"),
            "width": (self.good(sign_widths=[200]), "qwen35"),
            "short": (self.good(sign_widths=[256, 512, 256]), "qwen35"),
            "value": (self.good(sign_values=[2] * 768), "qwen35"),
            "no sign": (self.good(sign_widths=[256], sign_values=[1] * 256), "qwen35"),
        }
        for what, (f, arch) in bad.items():
            with self.assertRaises(P.PrismHadamardError, msg=what):
                P.read_prism_hadamard(f, self.NE0, arch)
        with self.assertRaises(P.PrismHadamardError):
            P.read_prism_hadamard(self.good(), {"blk.0.attn_q.weight": 200}, "qwen35")

    def test_gdn_reshape(self):
        f = fields(
            version=2,
            block_size=128,
            weight_names=["blk.0.ssm_out.weight"],
            gdn_v_grouped=True,
        )
        p = P.read_prism_hadamard(
            f, {"blk.0.ssm_out.weight": N_V * D_V}, "qwen35", (N_V, N_K)
        )
        t = p.tensors["blk.0.ssm_out.weight"]
        self.assertEqual(t.perm, (D_V, N_K, N_V // N_K))
        # ggml: reshape [hd, nk, rep] then permute(0, 2, 1, 3): out[i0, r, k] = in[i0, k, r]
        order = P.grouped_order(N_V * D_V, t.perm)
        hd, nk, rep = t.perm
        for k in range(nk):
            for r in range(rep):
                for i0 in (0, hd - 1):
                    self.assertEqual(
                        order[i0 + hd * (r + rep * k)], i0 + hd * (k + nk * r)
                    )
        # the file's order followed by ik's reshape is the model's (HF) order
        tr = Qwen3_5GGUFWeightTransform(make_config())
        cols = np.asarray(tr.out_proj_input_columns())
        self.assertTrue(np.array_equal(cols[order], np.arange(N_V * D_V)))


def make_config():
    return PretrainedConfig(
        linear_num_key_heads=N_K,
        linear_num_value_heads=N_V,
        linear_key_head_dim=D_K,
        linear_value_head_dim=D_V,
    )


class FakeLinear(nn.Module):
    def __init__(self, w, embedding=False, part=None):
        super().__init__()
        method = GGUFEmbeddingMethod if embedding else GGUFLinearMethod
        self.quant_method = method(GGUFConfig())
        self.quant_method.params_dtype = torch.float32
        self.input_size = w.shape[1]
        self.input_size_per_partition = part or w.shape[1]
        self.embedding_dim = w.shape[1]
        self.tp_group = None
        self.qweight = nn.Parameter(
            torch.from_numpy(np.ascontiguousarray(w)), requires_grad=False
        )
        self.qweight.shard_id = []
        self.qweight.tensor_shape = tuple(w.shape)
        self.qweight_type = nn.Parameter(
            torch.zeros(1, dtype=torch.uint8), requires_grad=False
        )
        self.qweight_type.weight_type = 0  # F32


def prism_of(names, block, width, grouped=False, signs=True, heads=(N_V, N_K)):
    rng = np.random.default_rng(width + block)
    s = rng.choice([-1, 1], size=width).tolist() if signs else []
    f = fields(
        version=1,
        block_size=block,
        weight_names=list(names),
        sign_widths=[width] if signs else [],
        sign_values=s,
        gdn_v_grouped=grouped,
    )
    return P.read_prism_hadamard(f, {n: width for n in names}, "qwen35", heads)


class TestLayers(CustomTestCase):
    def test_linear_gives_the_unrotated_product(self):
        rng = np.random.default_rng(4)
        w = rng.standard_normal((32, HIDDEN)).astype(np.float32)
        x = rng.standard_normal((5, HIDDEN)).astype(np.float32)
        p = prism_of(["blk.0.attn_q.weight"], 64, HIDDEN)
        t = p.tensors["blk.0.attn_q.weight"]
        layer = FakeLinear(rotate_rows(w, 64, p.signs[HIDDEN]))
        plain = layer.quant_method.apply(layer, torch.from_numpy(x)).numpy()
        P.attach_rotation(layer, "model.layers.0.qkv_proj", p, t, None, "cpu")
        got = layer.quant_method.apply(layer, torch.from_numpy(x)).numpy()
        want = x.astype(np.float64) @ w.T.astype(np.float64)
        self.assertLess(np.max(np.abs(got - want)), 1e-4)
        self.assertGreater(np.max(np.abs(plain - want)), 1.0)  # unrotated: wrong

    def test_embedding_rows_come_back(self):
        rng = np.random.default_rng(5)
        table = rng.standard_normal((50, HIDDEN)).astype(np.float32)
        p = prism_of(["token_embd.weight"], 128, HIDDEN)
        layer = FakeLinear(rotate_rows(table, 128, p.signs[HIDDEN]), embedding=True)
        P.attach_rotation(
            layer, "model.embed_tokens", p, p.tensors["token_embd.weight"], None, "cpu"
        )
        ids = torch.tensor([3, 0, 49, 3])
        got = layer.quant_method.embedding(layer, ids).numpy()
        self.assertLess(np.max(np.abs(got - table[[3, 0, 49, 3]])), 1e-5)
        # the same module as a tied output head: logits of the unrotated table
        h = rng.standard_normal((2, HIDDEN)).astype(np.float32)
        logits = layer.quant_method.apply(layer, torch.from_numpy(h)).numpy()
        self.assertLess(np.max(np.abs(logits - h @ table.T)), 1e-4)

    def gdn_case(self, grouped):
        rng = np.random.default_rng(6 + grouped)
        width = N_V * D_V
        tr = Qwen3_5GGUFWeightTransform(make_config())
        cols = np.asarray(tr.out_proj_input_columns())
        w_hf = rng.standard_normal((HIDDEN, width)).astype(np.float32)
        p = prism_of(["blk.0.ssm_out.weight"], 128, width, grouped=grouped)
        t = p.tensors["blk.0.ssm_out.weight"]
        # the file rotates ik's activation: grouped = HF order, else the file's
        w_ik = w_hf if grouped else w_hf[:, cols]
        w_file = rotate_rows(w_ik, 128, p.signs[width])
        name = "model.layers.0.linear_attn.out_proj.weight"
        tr.prism_out_proj = {name.rpartition(".")[0]}
        kept = tr(name, torch.from_numpy(w_file), None)
        self.assertTrue(np.array_equal(kept.numpy(), w_file))  # columns not moved
        layer = FakeLinear(kept.numpy())
        P.attach_rotation(layer, "model.layers.0.linear_attn.out_proj", p, t, tr, "cpu")
        self.assertEqual(getattr(layer, "gguf_input_index", None) is None, grouped)
        x = rng.standard_normal((3, width)).astype(np.float32)
        got = layer.quant_method.apply(layer, torch.from_numpy(x)).numpy()
        want = x.astype(np.float64) @ w_hf.T.astype(np.float64)
        self.assertLess(np.max(np.abs(got - want)), 1e-3)
        # tensor-parallel split: only the grouped file keeps the model's order
        split = FakeLinear(kept.numpy(), part=width // 2)
        if grouped:
            with mock.patch(
                "sglang.srt.distributed.utils.get_group_rank_size", return_value=(1, 2)
            ):
                P.attach_rotation(
                    split, "model.layers.0.linear_attn.out_proj", p, t, tr, "cpu"
                )
            self.assertTrue(
                torch.equal(
                    split.gguf_hadamard.signs,
                    torch.from_numpy(p.signs[width][width // 2 :]),
                )
            )
        else:
            with mock.patch(
                "sglang.srt.distributed.utils.get_group_rank_size", return_value=(1, 2)
            ):
                with self.assertRaises(P.PrismHadamardError):
                    P.attach_rotation(
                        split, "model.layers.0.linear_attn.out_proj", p, t, tr, "cpu"
                    )

    def test_gdn_out_proj_grouped(self):
        self.gdn_case(True)

    def test_gdn_out_proj_file_order(self):
        self.gdn_case(False)

    def test_row_parallel_shard(self):
        rng = np.random.default_rng(8)
        w = rng.standard_normal((16, HIDDEN)).astype(np.float32)
        p = prism_of(["blk.0.ffn_down.weight"], 64, HIDDEN)
        t = p.tensors["blk.0.ffn_down.weight"]
        w_file = rotate_rows(w, 64, p.signs[HIDDEN])
        x = rng.standard_normal((2, HIDDEN)).astype(np.float32)
        total = 0
        for rank in range(2):
            lo, hi = rank * HIDDEN // 2, (rank + 1) * HIDDEN // 2
            shard = FakeLinear(w_file[:, lo:hi], part=HIDDEN // 2)
            shard.input_size = HIDDEN
            with mock.patch(
                "sglang.srt.distributed.utils.get_group_rank_size",
                return_value=(rank, 2),
            ):
                P.attach_rotation(
                    shard, "model.layers.0.mlp.down_proj", p, t, None, "cpu"
                )
            total = (
                total
                + shard.quant_method.apply(shard, torch.from_numpy(x[:, lo:hi]))
                .double()
                .numpy()
            )
        self.assertLess(np.max(np.abs(total - x.astype(np.float64) @ w.T)), 1e-4)
        cut = FakeLinear(w_file[:, :96], part=96)
        cut.input_size = HIDDEN
        with mock.patch(
            "sglang.srt.distributed.utils.get_group_rank_size", return_value=(1, 3)
        ):
            with self.assertRaises(P.PrismHadamardError):
                P.attach_rotation(
                    cut, "model.layers.0.mlp.down_proj", p, t, None, "cpu"
                )

    def test_other_methods_refused(self):
        p = prism_of(["blk.0.attn_q.weight"], 64, HIDDEN)
        layer = FakeLinear(np.zeros((4, HIDDEN), np.float32))
        layer.quant_method = object()
        with self.assertRaises(P.PrismHadamardError):
            P.attach_rotation(
                layer, "x", p, p.tensors["blk.0.attn_q.weight"], None, "cpu"
            )


GGUF_TO_HF = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output.weight": "lm_head.weight",
    "blk.0.attn_q.weight": "model.layers.0.self_attn.q_proj.weight",
    "blk.0.attn_k.weight": "model.layers.0.self_attn.k_proj.weight",
    "blk.0.attn_v.weight": "model.layers.0.self_attn.v_proj.weight",
    "blk.0.ffn_gate.weight": "model.layers.0.mlp.gate_proj.weight",
    "blk.0.ffn_up.weight": "model.layers.0.mlp.up_proj.weight",
    "blk.1.attn_qkv.weight": "model.layers.1.linear_attn.in_proj_qkv.weight",
    "blk.1.attn_gate.weight": "model.layers.1.linear_attn.in_proj_z.weight",
    "blk.1.ssm_out.weight": "model.layers.1.linear_attn.out_proj.weight",
    "blk.5.ffn_down.weight": "model.layers.5.mlp.down_proj.weight",
}


def fake_qwen(tied_same=False):
    root = nn.Module()
    root.model = nn.Module()
    root.model.embed_tokens = nn.Linear(1, 1)
    root.model.layers = nn.ModuleList([nn.Module(), nn.Module()])
    l0, l1 = root.model.layers
    l0.qkv_proj = nn.Linear(1, 1)
    l0.mlp = nn.Module()
    l0.mlp.gate_up_proj = nn.Linear(1, 1)
    l1.linear_attn = nn.Module()
    l1.linear_attn.in_proj_qkvz = nn.Linear(1, 1)
    l1.linear_attn.out_proj = nn.Linear(1, 1)
    root.model.start_layer, root.model.end_layer = 0, 2
    root.lm_head = root.model.embed_tokens if tied_same else nn.Linear(1, 1)
    return root


class TestPlan(CustomTestCase):
    def plan(self, names, present, tied=False, model=None):
        f = fields(version=1, block_size=8, weight_names=names)
        p = P.read_prism_hadamard(f, {n: 64 for n in present}, "qwen35")
        return P.plan_modules(p, model or fake_qwen(), GGUF_TO_HF, present, tied)

    def test_fused_modules(self):
        present = [
            n for n in GGUF_TO_HF if n not in ("output.weight", "blk.5.ffn_down.weight")
        ]
        names = [
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.1.attn_qkv.weight",
            "blk.1.attn_gate.weight",
            "blk.1.ssm_out.weight",
        ]
        paths = sorted(t.path for t in self.plan(names, present))
        self.assertEqual(
            paths,
            [
                "model.layers.0.qkv_proj",
                "model.layers.1.linear_attn.in_proj_qkvz",
                "model.layers.1.linear_attn.out_proj",
            ],
        )
        with self.assertRaises(P.PrismHadamardError):
            self.plan(["blk.0.attn_q.weight", "blk.0.attn_k.weight"], present)
        with self.assertRaises(P.PrismHadamardError):
            self.plan(["blk.0.ffn_gate.weight"], present)

    def test_tied_head_and_stages(self):
        present = ["token_embd.weight", "blk.5.ffn_down.weight"]
        paths = sorted(
            t.path for t in self.plan(["token_embd.weight"], present, tied=True)
        )
        self.assertEqual(paths, ["lm_head", "model.embed_tokens"])
        same = self.plan(
            ["token_embd.weight"], present, tied=True, model=fake_qwen(True)
        )
        self.assertEqual([t.path for t in same], ["model.embed_tokens"])
        untied = self.plan(
            ["token_embd.weight"], present + ["output.weight"], tied=False
        )
        self.assertEqual([t.path for t in untied], ["model.embed_tokens"])
        # layer 5 is on another pipeline stage: skipped, not refused
        self.assertEqual(self.plan(["blk.5.ffn_down.weight"], present), [])


class TestDraftHandOver(CustomTestCase):
    """A draft model is handed the target's embedding table and output head
    without the module that carries the rotation: refused, except where no
    table is handed over."""

    PRESENT = ["token_embd.weight", "blk.0.attn_q.weight", "blk.0.attn_k.weight"]

    def targets(self, names, present, tied):
        f = fields(version=1, block_size=8, weight_names=names)
        p = P.read_prism_hadamard(f, {n: 64 for n in present}, "qwen35")
        return P.plan_modules(p, fake_qwen(), GGUF_TO_HF, present, tied), p

    def cases(self):
        tied, _ = self.targets(["token_embd.weight"], self.PRESENT, True)
        head, _ = self.targets(
            ["output.weight"], self.PRESENT + ["output.weight"], False
        )
        return {"tied table and head": tied, "own output head": head}

    def test_every_algorithm(self):
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm as A

        own = {A.NONE, A.NGRAM, A.STANDALONE}
        inner, _ = self.targets(
            ["blk.0.attn_q.weight", "blk.0.attn_k.weight"], self.PRESENT, False
        )
        for algo in A:
            for label, targets in self.cases().items():
                with self.subTest(algo=algo.name, case=label):
                    if algo in own:
                        P.refuse_shared_rotation(targets, algo.name)
                    else:
                        with self.assertRaisesRegex(
                            P.PrismHadamardError,
                            rf"speculative decoding \({algo.name}\)",
                        ):
                            P.refuse_shared_rotation(targets, algo.name)
            # rotations inside the layers are the draft's business only
            P.refuse_shared_rotation(inner, algo.name)
        for label, targets in self.cases().items():
            P.refuse_shared_rotation(targets, None)
            with self.assertRaisesRegex(P.PrismHadamardError, r"\(EAGLE\)"):
                P.refuse_shared_rotation(targets, "nextn")  # an alias of EAGLE

    def test_a_handed_over_table_reads_rotated_rows(self):
        # why: set_embed_and_head moves the tensor, not the module's rotation
        rng = np.random.default_rng(8)
        table = rng.standard_normal((20, HIDDEN)).astype(np.float32)
        p = prism_of(["token_embd.weight"], 128, HIDDEN)
        target = FakeLinear(rotate_rows(table, 128, p.signs[HIDDEN]), embedding=True)
        P.attach_rotation(
            target, "model.embed_tokens", p, p.tensors["token_embd.weight"], None, "cpu"
        )
        draft = FakeLinear(np.zeros_like(table), embedding=True)
        draft.qweight = target.qweight
        ids = torch.tensor([1, 7, 19])
        own = target.quant_method.embedding(target, ids).numpy()
        handed = draft.quant_method.embedding(draft, ids).numpy()
        self.assertLess(np.max(np.abs(own - table[[1, 7, 19]])), 1e-5)
        self.assertGreater(np.max(np.abs(handed - table[[1, 7, 19]])), 0.5)

    def test_loader_hook_refuses_before_any_rotation_moves(self):
        _, p = self.targets(["token_embd.weight"], self.PRESENT, True)
        prep = P._Prepared(p, GGUF_TO_HF, self.PRESENT, True, None)
        with mock.patch.object(P, "attach_rotation") as attach:
            with mock.patch.object(P, "_speculative_algorithm", return_value="EAGLE"):
                with self.assertRaisesRegex(P.PrismHadamardError, "draft model"):
                    prep.attach(fake_qwen(), "cpu")
            attach.assert_not_called()
            with mock.patch.object(P, "_speculative_algorithm", return_value="NGRAM"):
                self.assertEqual(prep.attach(fake_qwen(), "cpu"), 2)
            self.assertEqual(attach.call_count, 2)  # the table and the tied head


class TestUnquantisedMatrices(CustomTestCase):
    """The packed method rotates its input, a dense layer does not: a rotated F16
    or BF16 matrix keeps the packed method, everything else unquantised goes dense."""

    def test_rotated_matrices_are_not_built_dense(self):
        import gguf

        T = gguf.GGMLQuantizationType
        names = {
            f"blk.0.{g}.weight": f"model.layers.0.{h}.weight"
            for g, h in (
                ("ffn_down", "mlp.down_proj"),
                ("ssm_out", "linear_attn.out_proj"),
                ("attn_output", "self_attn.o_proj"),
                ("ssm_beta", "linear_attn.in_proj_b"),
                ("ssm_alpha", "linear_attn.in_proj_a"),
            )
        }
        kinds = dict.fromkeys(names, T.F32)
        kinds["blk.0.ffn_down.weight"] = T.BF16
        kinds["blk.0.ssm_out.weight"] = T.F16
        infos = [TensorInfo(n, t, (64, 64), 0) for n, t in kinds.items()]
        m = GGUFFileMatrices(infos, names)
        m.keep_packed(
            [
                "blk.0.ffn_down.weight",
                "blk.0.ssm_out.weight",
                "blk.0.attn_output.weight",
            ]
        )
        self.assertFalse(m.build_dense("model.layers.0.mlp.down_proj"))
        self.assertFalse(m.build_dense("model.layers.0.linear_attn.out_proj"))
        self.assertTrue(m.build_dense("model.layers.0.linear_attn.in_proj_ba"))
        # a rotated F32 matrix: its layer is dense, and refused by name
        self.assertTrue(m.build_dense("model.layers.0.self_attn.o_proj"))
        dense = FakeLinear(np.zeros((8, 64), np.float32))
        dense.quant_method = UnquantizedLinearMethod()
        p = prism_of(["blk.0.attn_output.weight"], 64, 64)
        with self.assertRaisesRegex(P.PrismHadamardError, "UnquantizedLinearMethod"):
            P.attach_rotation(
                dense,
                "model.layers.0.self_attn.o_proj",
                p,
                p.tensors["blk.0.attn_output.weight"],
                None,
                "cpu",
            )

    def test_file_and_model_dtypes_may_differ(self):
        rng = np.random.default_rng(144)
        # eighths: exact in fp16 and bf16
        w = rng.integers(-16, 17, (16, 64)).astype(np.float32) / 8
        x = torch.from_numpy(rng.integers(-16, 17, (3, 64)).astype(np.float32) / 8)
        signs = torch.from_numpy(rng.choice([-1.0, 1.0], 64).astype(np.float32))
        for kind, stored in ((1, torch.float16), (30, torch.bfloat16)):
            for model in (torch.float16, torch.bfloat16):
                with self.subTest(stored=stored, model=model):
                    layer = FakeLinear(w)
                    layer.quant_method.params_dtype = model
                    layer.qweight.data = layer.qweight.data.to(stored)
                    layer.qweight_type.weight_type = kind
                    layer.gguf_hadamard = R.HadamardRotation(64, signs)
                    out = layer.quant_method.apply(layer, x.to(model))
                    self.assertEqual(out.dtype, model)
                    rotated = layer.gguf_hadamard.rotate_input(x.to(model))
                    want = rotated.float() @ torch.from_numpy(w).T
                    err = (out.float() - want).abs().max() / want.abs().max()
                    self.assertLess(float(err), 2.0**-7)


class TestPrepareReadsAFile(CustomTestCase):
    """The loader's first hook on a real GGUF file (gguf-py writes it)."""

    def write(self, path, arch="qwen35", keys=True):
        import gguf

        w = gguf.GGUFWriter(path, arch)
        if keys:
            w.add_uint32(P.KEY + "version", 2)
            w.add_uint32(P.KEY + "block_size", 128)
            w.add_array(
                P.KEY + "weight_names", ["blk.1.ssm_out.weight", "blk.0.attn_q.weight"]
            )
            w.add_array(P.KEY + "sign_widths", [N_V * D_V, HIDDEN])
            w.add_array(P.KEY + "sign_values", [1] * (N_V * D_V) + [-1] * HIDDEN)
            w.add_bool(P.KEY + "gdn_v_grouped", True)
        w.add_tensor("blk.1.ssm_out.weight", np.zeros((HIDDEN, N_V * D_V), np.float32))
        w.add_tensor("blk.0.attn_q.weight", np.zeros((64, HIDDEN), np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()

    def test_prepare(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.gguf")
            self.write(path)
            tr = Qwen3_5GGUFWeightTransform(make_config())
            cfg = PretrainedConfig(tie_word_embeddings=False)
            prep = P.prepare(path, cfg, GGUF_TO_HF, tr)
            p = prep.prism
            self.assertEqual((p.version, p.block_size, p.gdn_v_grouped), (2, 128, True))
            self.assertEqual(p.tensors["blk.1.ssm_out.weight"].width, N_V * D_V)
            self.assertEqual(
                p.tensors["blk.1.ssm_out.weight"].perm, (D_V, N_K, N_V // N_K)
            )
            self.assertEqual(p.tensors["blk.0.attn_q.weight"].width, HIDDEN)
            self.assertEqual(float(p.signs[HIDDEN][0]), -1.0)
            self.assertEqual(tr.prism_out_proj, {"model.layers.1.linear_attn.out_proj"})
            self.assertEqual(P.rotated_tensors(open_gguf(path).fields), set(p.tensors))
            other = os.path.join(d, "o.gguf")
            self.write(other, arch="qwen35moe")
            with self.assertRaises(P.PrismHadamardError):
                P.prepare(other, cfg, GGUF_TO_HF, tr)
            plain = os.path.join(d, "p.gguf")
            self.write(plain, keys=False)
            self.assertEqual(P.rotated_tensors(open_gguf(plain).fields), set())
            self.assertIsNone(
                P.prepare(
                    plain, cfg, GGUF_TO_HF, Qwen3_5GGUFWeightTransform(make_config())
                )
            )


if __name__ == "__main__":
    unittest.main()
