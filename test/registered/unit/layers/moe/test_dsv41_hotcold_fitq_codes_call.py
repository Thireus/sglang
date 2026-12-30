"""The cold call of a layer with FITQ 2.0's codes (quantization/hotcold_fitq_codes.py) without
a GPU: which launches a list of groups takes at every batch size, and that check_kernels
builds the module of each one."""

import types
import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.moe import fitq_codes_moe as op
from sglang.srt.environ import envs
from sglang.srt.layers.quantization import hotcold as hc
from sglang.srt.layers.quantization import hotcold_fitq as hf
from sglang.srt.layers.quantization import hotcold_fitq_codes as hx
from sglang.srt.model_loader.fitq import FITQ_2BIT
from sglang.srt.model_loader.fitq_codes import FITQ_CODE_IDS as FQ
from sglang.srt.model_loader.fitq_matrix import FITQ_COLD_TYPES
from sglang.srt.model_loader.hotcold_manifest import ColdGroupSlots
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kernels import fitq_matrix_reference as ref
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

IQ4_KS, IQ1_KT, IQ3_NT = 144, 158, 172
FQ1P5, FQ3 = FQ["fq1p5"], FQ["fq3"]
SHAPES, LIMIT = (4608, 5120), 10.0


def groups_of(*types_):
    return tuple(
        ColdGroupSlots(f"g{i}", t, t, 4 * i, 4 * i + 4) for i, t in enumerate(types_)
    )


def modules_of(*types_):
    with patch.object(hc, "_classic_cold_mmq_types", frozenset):
        modules, paths = hx.call_modules(groups_of(*types_), SHAPES, LIMIT)
    names = ("fitq_codes_vec", "fitq_codes_mmq", "fitq_moe_mmq")
    chosen = {}
    for key in modules:
        for name in names:
            if name in key[0]:
                chosen.setdefault(name, set()).add(key[1:])
    return chosen, paths, {key[0]: key[1:] for key in modules}


class TestCodesCall(CustomTestCase):
    def test_every_code_takes_the_same_paths(self):
        for tokens, want in (
            (1, ("vec", 0)),
            (2, ("vec", 0)),
            (3, ("vecm", 4)),
            (64, ("vecm", 4)),
            (65, ("staged", 64)),
            (2048, ("staged", 64)),
        ):
            for t in FITQ_COLD_TYPES:
                self.assertEqual(hc._group_path(tokens, t, t), want, f"{t} {tokens}")
        with envs.SGLANG_HOTCOLD_MMQ_STAGED.override(0):
            for t in FITQ_COLD_TYPES:
                self.assertEqual(hc._group_path(65, t, t), ("mmq", 16))

    def test_one_launch_for_codes_and_ggml_types(self):
        chosen, paths, all_of = modules_of(FQ1P5, IQ3_NT, FQ3, IQ1_KT)
        lists = (FQ1P5, FQ3), (IQ3_NT, IQ1_KT)
        self.assertEqual(chosen["fitq_codes_vec"], {(0, *lists), (4, *lists)})
        # the tensor-core launch lists all tensors in the order of their slots
        order = (FQ1P5, IQ3_NT, FQ3, IQ1_KT)
        self.assertEqual(chosen["fitq_codes_mmq"], {(64, order, 256)})
        self.assertNotIn("fitq_moe_mmq", chosen)
        self.assertEqual(all_of["_jit_fitq_codes_act_module"], (2,))
        self.assertIn("_jit_fitq_codes_split_module", all_of)
        self.assertEqual(all_of["_jit_fitq_codes_sum_module"], (6, 2))
        self.assertTrue(all("with the other groups" in p for p in paths.values()))

    def test_the_1_0_code_beside_a_new_one(self):
        chosen, _, _ = modules_of(IQ3_NT, FITQ_2BIT, FQ3)
        lists = (FITQ_2BIT, FQ3), (IQ3_NT,)
        self.assertEqual(chosen["fitq_codes_vec"], {(0, *lists), (4, *lists)})
        self.assertEqual(chosen["fitq_codes_mmq"], {(64, (IQ3_NT, FQ3), 256)})
        self.assertEqual(chosen["fitq_moe_mmq"], {(64,)})

    def test_a_ggml_type_no_launch_takes(self):
        chosen, paths, all_of = modules_of(IQ4_KS, FQ3)
        self.assertIn("_jit_silu_and_mul_clamp_module", all_of)
        self.assertEqual(chosen["fitq_codes_vec"], {(0, (FQ3,), ()), (4, (FQ3,), ())})
        self.assertEqual(chosen["fitq_codes_mmq"], {(64, (FQ3,), 256)})
        self.assertFalse(any("other groups" in p for p in paths.values()))

    def test_a_launch_a_group(self):
        with envs.SGLANG_HOTCOLD_GROUP_FUSED.override(False):
            chosen, _, _ = modules_of(IQ3_NT, FQ1P5, FQ3)
        codes = (FQ1P5, FQ3)
        self.assertEqual(chosen["fitq_codes_vec"], {(0, codes, ()), (4, codes, ())})

    def test_all_sixteen_at_once(self):
        every = tuple(FITQ_COLD_TYPES)
        chosen, _, all_of = modules_of(IQ3_NT, *every, IQ1_KT)
        self.assertEqual(all_of["_jit_fitq_codes_act_module"], (16,))
        ((_, launch, _),) = chosen["fitq_codes_mmq"]
        self.assertEqual(len(launch), 17)

    def test_a_loop_over_the_groups_builds_each_code_alone(self):
        with patch.object(hc, "select_cold_group_paths", lambda *a, **k: None):
            chosen, paths, _ = modules_of(IQ3_NT, FQ1P5, FQ3)
        self.assertEqual(
            {(k[0], k[1]) for k in chosen["fitq_codes_vec"]},
            {(r, (t,)) for r in (0, 4) for t in (FQ1P5, FQ3)},
        )
        self.assertTrue(all("a group after the other" in p for p in paths.values()))

    def test_load_builds_the_modules_and_reads_the_rotations(self):
        gen, groups = torch.Generator().manual_seed(3), groups_of(IQ3_NT, FQ1P5, FQ3)
        plain = (torch.empty(1), torch.empty(1))
        weights = [plain] + [
            ref.random_layer(t, 1, 256, 1024, gen, None, (512, block))
            for t, block in ((FQ1P5, 128), (FQ3, 256))
        ]
        built = []
        modules = {i: (lambda i=i: built.append(i)) for i in range(3)}
        with patch.object(hx, "call_modules", lambda *a: (modules, {1: "vec"})):
            hf.build_kernels(groups, (512, 1024), LIMIT, weights)
        self.assertEqual(built, [0, 1, 2])
        blocks = [(a.fitq_input_block, b.fitq_input_block) for a, b in weights[1:]]
        self.assertEqual(blocks, [(512, 128), (512, 256)])
        with self.assertRaisesRegex(ValueError, "3 cold groups, 0 pairs"):
            hf.build_kernels(groups, (512, 1024), LIMIT)

    def test_the_split_makes_the_rows_of_a_decode_batch(self):
        """When split_with_rows takes the launch, with which block, and with the Q8_1 rows
        exactly when the ggml groups go into the codes' launch."""
        made = types.SimpleNamespace(**dict.fromkeys(op.SplitRows._fields))
        calls = []

        def launch(ids, hot, cold, num_cold, block, x, w13, code, rotation, with_q8):
            calls.append((num_cold, block, code, rotation, with_q8))
            return made

        def split(tokens, *types_, dtype=torch.bfloat16):
            calls.clear()
            groups = groups_of(*types_)
            weights = [(torch.empty(4, 8, 1), torch.empty(4, 8, 1)) for _ in groups]
            for w13, _ in weights:
                w13.fitq_input_block = 512
            ids = torch.zeros(tokens, 6, dtype=torch.int32)
            x = torch.zeros(tokens, 1024, dtype=dtype)
            num_cold = 4 * len(groups)
            got = hx.split_with_rows(x, ids, ids, ids, groups, weights, num_cold)
            self.assertEqual(got is not None, bool(calls))
            return calls[0] if calls else None

        with patch.object(op, "fitq_codes_split_rows", launch):
            self.assertEqual(split(1, IQ3_NT, FQ3), (8, 0, FQ3, 512, True))
            self.assertEqual(split(6, IQ3_NT, FQ3), (8, 4, FQ3, 512, True))
            self.assertEqual(split(64, FQ1P5, FQ3), (8, 4, FQ1P5, 512, False))
            self.assertEqual(split(6, FQ3), (4, 4, FQ3, 512, False))
            self.assertFalse(split(6, IQ4_KS, FQ3)[-1])
            self.assertIsNone(split(65, FQ3))  # a prompt batch
            self.assertIsNone(split(6, FQ3, dtype=torch.float16))
            with envs.SGLANG_HOTCOLD_DECODE_SPLIT_ROWS.override(False):
                self.assertIsNone(split(6, FQ3))
            with envs.SGLANG_HOTCOLD_DECODE_ALIGN.override(False):
                self.assertIsNone(split(6, FQ3))  # the call groups the routes itself
            with patch.object(hc.HotColdImatrixCollector, "get", lambda: object()):
                self.assertIsNone(split(6, FQ3))
            with patch.object(hc, "select_cold_group_paths", lambda *a, **k: None):
                self.assertIsNone(split(6, IQ3_NT, FQ3))

    def test_a_layer_of_the_1_0_code_alone_keeps_its_call(self):
        def no(*args, **kwargs):
            raise AssertionError("the call of FITQ 2.0's codes")

        ops = types.SimpleNamespace(done=[])
        groups = groups_of(IQ3_NT, FITQ_2BIT)
        x = torch.zeros(1, 1024, dtype=torch.bfloat16)
        ids = torch.zeros(1, 6, dtype=torch.int32)
        weights = [(torch.zeros(1, 512, 1), torch.zeros(1, 1024, 1))] * 2

        def decode(call, *args):
            ops.done.append(type(call))
            return x

        with (
            patch.object(hx, "CodesCall", no),
            patch.object(hf._Call, "decode", decode),
        ):
            plans = (("vec", 0), ("vec", 0))
            hf.fitq_cold_moe(x, groups, weights, None, ids, LIMIT, plans=plans)
        self.assertEqual(ops.done, [hf._Call])


if __name__ == "__main__":
    unittest.main()
