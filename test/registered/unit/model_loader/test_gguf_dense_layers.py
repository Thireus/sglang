"""The unquantised matrices of a GGUF file: their layers are built dense.

A tiny Qwen3.5 (Gated-DeltaNet and attention layers) is written as a GGUF file
and loaded through GGUFModelLoader on the CPU:

- a merged layer whose parts are all F32, F16 or BF16 is a dense layer with the
  file's values, beside packed layers (llama.cpp keeps ssm_alpha / ssm_beta in F32);
- a file without one packed matrix is served dense throughout;
- a merged layer with one part unquantised and one packed is refused, naming the
  tensors and their types;
- a file without unquantised matrices builds the layers it built before.
"""

import json
import os
import tempfile
import unittest
from unittest import mock

import gguf
import numpy as np
import torch

from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.linear import LinearBase, MergedColumnParallelLinear
from sglang.srt.layers.quantization.gguf import GGUFConfig
from sglang.srt.layers.quantization.gguf_dense import GGUFFileMatrices
from sglang.srt.layers.quantization.unquant import (
    UnquantizedEmbeddingMethod,
    UnquantizedLinearMethod,
)
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.model_loader.gguf_ik import TensorInfo, resolve_type
from sglang.srt.model_loader.gguf_name_maps import build_qwen3_5_name_map
from sglang.srt.model_loader.loader import GGUFModelLoader
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.layer_ut_utils import setup_single_process_dist
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

T = gguf.GGMLQuantizationType
HIDDEN, LAYERS = 64, 2
CONFIG = dict(
    architectures=["Qwen3_5ForCausalLM"],
    model_type="qwen3_5_text",
    hidden_size=HIDDEN,
    intermediate_size=96,
    num_hidden_layers=LAYERS,
    num_attention_heads=2,
    num_key_value_heads=2,
    head_dim=32,
    vocab_size=128,
    pad_token_id=0,
    max_position_embeddings=64,
    full_attention_interval=2,
    layer_types=["linear_attention", "full_attention"],
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=32,
    linear_value_head_dim=32,
    linear_conv_kernel_dim=4,
    mtp_num_hidden_layers=0,
    partial_rotary_factor=0.25,
    rope_parameters=dict(
        rope_type="default", rope_theta=10000.0, partial_rotary_factor=0.25
    ),
    tie_word_embeddings=False,
    dtype="bfloat16",
)
# the parts of each merged layer: the model's module -> GGUF names
MERGED = {
    "model.layers.0.linear_attn.in_proj_ba": ["blk.0.ssm_beta", "blk.0.ssm_alpha"],
    "model.layers.0.linear_attn.in_proj_qkvz": ["blk.0.attn_qkv", "blk.0.attn_gate"],
    "model.layers.1.qkv_proj": ["blk.1.attn_q", "blk.1.attn_k", "blk.1.attn_v"],
    "model.layers.1.mlp.gate_up_proj": ["blk.1.ffn_gate", "blk.1.ffn_up"],
}
SINGLE = {
    "model.embed_tokens": "token_embd",
    "lm_head": "output",
    "model.layers.0.mlp.down_proj": "blk.0.ffn_down",
    "model.layers.1.o_proj": "blk.1.attn_output",
}


def write_model(path, types, default=T.Q8_0, tied=False):
    """The model as a GGUF file; ``types``: {GGUF name: type} for its matrices, the
    others in ``default``. Returns the values written, by GGUF name."""
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.for_model(
        **{k: v for k, v in CONFIG.items() if k != "architectures"}
    )
    with torch.device("meta"):
        shapes = {
            k: tuple(v.shape)
            for k, v in AutoModelForCausalLM.from_config(config).state_dict().items()
        }
    writer = gguf.GGUFWriter(path, "qwen35")
    rng = np.random.default_rng(5)
    values = {}
    for name, hf_name in sorted(build_qwen3_5_name_map(config).items()):
        if tied and name == "output.weight":
            continue
        shape = shapes[hf_name]
        # multiples of 1/8 below 8: exact in F16 and BF16
        value = rng.integers(-63, 64, shape).astype(np.float32) / 8
        if name.endswith(".ssm_a"):
            value = -np.abs(value) - 1
        if "ssm_conv1d" in name:
            value = value.reshape(shape[0], shape[-1])
        values[name.removesuffix(".weight")] = value
        kind = T.F32
        if len(shape) == 2:
            kind = types.get(name.removesuffix(".weight"), default)
        data = value
        if kind == T.BF16:
            data = torch.from_numpy(value).bfloat16().view(torch.uint8).numpy()
        elif kind != T.F32:
            data = gguf.quants.quantize(value, kind)
        writer.add_tensor(name, data, raw_dtype=kind)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return values


class TestDenseLayersOfAFile(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        setup_single_process_dist(cls)
        # the rotary kernels need a GPU; nothing here runs attention
        rope = mock.patch(
            "sglang.srt.models.qwen3_5.get_rope", lambda *a, **k: torch.nn.Identity()
        )
        rope.start()
        cls.addClassCleanup(rope.stop)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name

    def load(self, types, default=T.Q8_0, tied=False):
        path = os.path.join(self.dir, "model.gguf")
        values = write_model(path, types, default, tied)
        with open(os.path.join(self.dir, "config.json"), "w") as f:
            json.dump(dict(CONFIG, tie_word_embeddings=tied), f)
        model_config = ModelConfig(
            model_path=path, quantization="gguf", dtype="bfloat16"
        )
        model = GGUFModelLoader(LoadConfig(load_format="gguf")).load_model(
            model_config=model_config, device_config=DeviceConfig("cpu")
        )
        return model, values

    def assert_dense(self, model, module, parts, values):
        layer = model.get_submodule(module)
        self.assertIsInstance(
            layer.quant_method, (UnquantizedLinearMethod, UnquantizedEmbeddingMethod)
        )
        self.assertFalse(hasattr(layer, "qweight"))
        self.assertEqual(layer.weight.dtype, torch.bfloat16)
        rows = torch.from_numpy(
            np.concatenate([in_model_order(part, values[part]) for part in parts])
        )
        # the table and the head are padded to a multiple of 64 rows
        torch.testing.assert_close(
            layer.weight[: rows.shape[0]].float(), rows, rtol=0, atol=0
        )
        return rows

    def test_merged_layer_beside_packed_ones(self):
        """llama.cpp's own mix: ssm_alpha and ssm_beta in F32, the rest packed."""
        types = {"blk.0.ssm_alpha": T.F32, "blk.0.ssm_beta": T.F32}
        model, values = self.load(types)
        ba = "model.layers.0.linear_attn.in_proj_ba"
        rows = self.assert_dense(model, ba, MERGED[ba], values)
        x = torch.arange(3 * HIDDEN).reshape(3, HIDDEN).remainder(7).bfloat16()
        out, _ = model.get_submodule(ba)(x)
        torch.testing.assert_close(out, x @ rows.bfloat16().T, rtol=0, atol=0)
        for name, kind in kinds(model).items():
            if name != ba and not name.endswith("conv1d"):
                self.assertIn(kind, ("GGUFLinearMethod", "GGUFEmbeddingMethod"), name)

    def test_every_merged_layer_and_type(self):
        for dense in (T.F32, T.F16, T.BF16):
            for module, parts in MERGED.items():
                with self.subTest(type=dense.name, layer=module):
                    model, values = self.load({part: dense for part in parts})
                    self.assert_dense(model, module, parts, values)
                    rest = kinds(model)
                    del rest[module], rest["model.layers.0.linear_attn.conv1d"]
                    self.assertEqual(
                        set(rest.values()), {"GGUFLinearMethod", "GGUFEmbeddingMethod"}
                    )

    def test_unquantised_parts_of_several_types(self):
        types = {"blk.1.attn_q": T.F32, "blk.1.attn_k": T.F16, "blk.1.attn_v": T.BF16}
        model, values = self.load(types)
        qkv = "model.layers.1.qkv_proj"
        self.assert_dense(model, qkv, MERGED[qkv], values)

    def test_file_without_a_packed_matrix(self):
        for dense in (T.F32, T.F16, T.BF16):
            with self.subTest(type=dense.name):
                model, values = self.load({}, default=dense)
                for module, parts in MERGED.items():
                    self.assert_dense(model, module, parts, values)
                for module, part in SINGLE.items():
                    self.assert_dense(model, module, [part], values)
        # and without an output head: the table is the head
        model, values = self.load({}, default=T.F32, tied=True)
        self.assertIs(model.lm_head, model.model.embed_tokens)
        self.assert_dense(model, "lm_head", ["token_embd"], values)

    def test_mixed_merged_layer_is_refused_by_name(self):
        for dense in (T.F32, T.F16, T.BF16):
            for module, parts in MERGED.items():
                with self.subTest(type=dense.name, layer=module):
                    with self.assertRaises(ValueError) as caught:
                        self.load({parts[-1]: dense})
                    message = str(caught.exception)
                    self.assertIn(module.rpartition(".")[2], message)
                    self.assertIn(f"{parts[-1]}.weight ({dense.name})", message)
                    for part in parts[:-1]:
                        self.assertIn(f"{part}.weight (Q8_0)", message)

    def test_packed_files_build_what_they_built(self):
        types = {"blk.0.ssm_alpha": T.Q4_0, "blk.1.attn_v": T.Q4_0}
        model, _ = self.load(types)
        with mock.patch.object(GGUFFileMatrices, "build_dense", return_value=False):
            before, _ = self.load(types)
        self.assertEqual(kinds(model), kinds(before))
        after, before = dict(model.named_parameters()), dict(before.named_parameters())
        self.assertEqual(list(after), list(before))
        for name, param in after.items():
            self.assertTrue(torch.equal(param, before[name]), name)
        # a merged layer still holds parts of several packed types
        ba = model.get_submodule("model.layers.0.linear_attn.in_proj_ba")
        self.assertEqual(
            ba.qweight_type.shard_weight_type, {0: int(T.Q8_0), 1: int(T.Q4_0)}
        )


class TestFileMatrices(CustomTestCase):
    NAMES = {
        "token_embd.weight": "model.embed_tokens.weight",
        "blk.0.attn_q.weight": "model.layers.0.self_attn.q_proj.weight",
        "blk.0.attn_k.weight": "model.layers.0.self_attn.k_proj.weight",
        "blk.0.attn_q.bias": "model.layers.0.self_attn.q_proj.bias",
        "blk.0.attn_qkv.weight": "model.layers.0.attn.qkv_proj.weight",
    }

    def matrices(self, **types):
        infos = [
            TensorInfo(name, types.get(name.split(".")[-2], T.Q8_0), (64, 64), 0)
            for name in self.NAMES
        ]
        return GGUFFileMatrices(infos, self.NAMES)

    def test_layers_by_name(self):
        m = self.matrices(attn_q=T.F32, attn_k=T.F32, attn_qkv=T.F16)
        # the file has no attn_v here: the parts it has decide
        self.assertTrue(m.build_dense("model.layers.0.self_attn.qkv_proj"))
        self.assertTrue(m.build_dense("model.language_model.layers.0.self_attn.q_proj"))
        self.assertTrue(m.build_dense("model.layers.0.attn.qkv_proj"))  # merged there
        repack = self.matrices(attn_qkv=resolve_type(230))  # BF16_R16 loads as BF16
        self.assertTrue(repack.build_dense("model.layers.0.attn.qkv_proj"))
        # a layer the file does not name stays packed
        for prefix in ("", "visual.blocks.0.attn.qkv_proj", "model.layers.1.q_proj"):
            self.assertFalse(m.build_dense(prefix), prefix)
        self.assertFalse(m.build_dense("lm_head"))  # the packed table
        table = self.matrices(token_embd=T.BF16)
        self.assertTrue(table.build_dense("lm_head"))
        self.assertEqual(table.built_dense, {"model.embed_tokens"})

    def test_hand_over_names_dense_layers_only(self):
        m = self.matrices(attn_q=T.F16, attn_k=T.F16)
        m.build_dense("model.layers.0.self_attn.qkv_proj")
        q, table = "model.layers.0.self_attn.q_proj", "model.embed_tokens"
        given = [
            (f"{q}.qweight_type", 1),
            (f"{table}.qweight_type", 8),
            (f"{q}.qweight", 2),
            (f"{q}.bias", 3),
            (f"{table}.qweight", 4),
        ]
        self.assertEqual(
            list(m.hand_over(given)),
            [
                (f"{table}.qweight_type", 8),
                (f"{q}.weight", 2),
                (f"{q}.bias", 3),
                (f"{table}.qweight", 4),
            ],
        )


class TestMergedLayerTypes(CustomTestCase):
    """What the packed method itself refuses, whatever built the layer."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        setup_single_process_dist(cls)

    def load(self, parts):
        layer = MergedColumnParallelLinear(
            256,
            [8, 8],
            bias=False,
            quant_config=GGUFConfig(),
            prefix="model.layers.0.mlp.gate_up_proj",
        )
        for idx, (kind, data) in enumerate(parts):
            layer.weight_loader(layer.qweight_type, torch.tensor(int(kind)), idx)
            layer.weight_loader(layer.qweight, data, idx)
        layer.quant_method.process_weights_after_loading(layer)
        return layer

    def test_refusals_name_the_layer_and_the_types(self):
        q8 = (T.Q8_0, torch.zeros(8, 272, dtype=torch.uint8))
        self.load([q8, (T.Q4_0, torch.zeros(8, 144, dtype=torch.uint8))])
        for part, words in (
            ((T.TQ2_0, torch.zeros(8, 66, dtype=torch.uint8)), "no kernel for TQ2_0"),
            ((T.F16, torch.zeros(8, 256, dtype=torch.float16)), "not a mix"),
        ):
            with self.subTest(type=part[0].name):
                with self.assertRaises(ValueError) as caught:
                    self.load([q8, part])
                message = str(caught.exception)
                self.assertIn(
                    "the parts of model.layers.0.mlp.gate_up_proj are Q8_0, "
                    + part[0].name,
                    message,
                )
                self.assertIn(words, message)


def in_model_order(part, value):
    """The file's rows of ``part`` in the model's order of the value heads."""
    if not part.startswith("blk.0.") or ".ffn_" in part:
        return value
    keys, heads = 2, 4  # linear_num_key_heads, linear_num_value_heads
    dim = 1 if ".ssm_" in part else 32
    split = 2 * keys * 32 if part.endswith("attn_qkv") else 0  # q and k first
    # llama.cpp stores value head h at (h % (heads / keys)) * keys + h // (heads / keys)
    order = [(h % 2) * keys + h // 2 for h in range(heads)]
    body = value[split:].reshape(heads, dim, -1)[order].reshape(heads * dim, -1)
    return np.concatenate([value[:split], body])


def kinds(model):
    return {
        name: type(module.quant_method).__name__
        for name, module in model.named_modules()
        if isinstance(module, (LinearBase, VocabParallelEmbedding))
    }


if __name__ == "__main__":
    unittest.main()
