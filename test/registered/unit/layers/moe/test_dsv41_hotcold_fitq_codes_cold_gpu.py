"""Cold experts in FITQ 2.0's codes in a hot/cold layer, on the GPU: the layer's one cold
call (quantization/hotcold_fitq_codes.py) at DeepSeek-V4.1-Flash's widths, top-k 6.

* One, two and three codes beside IQ3_NT (and IQ1_KT, in any order of the slots), four
  codes alone, eight beside both, the 2-bit code of FITQ 1.0 beside a new one, and a code
  beside a type its launches do not take (IQ4_KS): on every path (one route a block of
  threads at 1 and 2 tokens, several from 3, the tensor cores above the MMQ threshold) the
  output is, bit for bit, the weighted sum of a reference's rows. The reference's codes are
  torch ops; the SwiGLU in between is the launch for the 1.0 code, on matrices of that code
  with the same signs; the ggml types' rows are those of one-type layers.
* The same output with the one launch for all groups, the compact prompt rows and the folded
  sum on and off, with and without the route split's grouping, at 16, 32 and 64 routes a
  block, from graphs replayed on new inputs and with the call's buffers full of NaN.
* Every input rotation the format has, also two in one layer's down matrices.
* No call loads a module that check_kernels has not.
"""

import unittest
from unittest.mock import patch

import test_dsv41_hotcold_cold_call_gpu as cold_call
import torch
from test_dsv41_hotcold_nt_cold_gpu import packed_rows as nt_packed_rows

from sglang.kernels.jit.utils.compile import cache as jit_cache
from sglang.kernels.ops.moe import fitq_codes_moe, fitq_moe
from sglang.srt.environ import envs
from sglang.srt.layers.moe import hotcold as moe_hc
from sglang.srt.layers.quantization import hotcold as hc
from sglang.srt.model_loader import fitq, fitq_matrix
from sglang.srt.model_loader.fitq import FITQ_2BIT
from sglang.srt.model_loader.fitq_codes import FITQ_CODE_IDS as FQ
from sglang.srt.model_loader.fitq_matrix import FITQ_COLD_TYPES
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels import fitq_matrix_reference as ref
from sglang.test.kernels import fitq_reference

register_cuda_ci(est_time=300, stage="nightly", runner_config="1-gpu-large")

IQ4_KS, IQ1_KT, IQ3_NT = 144, 158, 172
HIDDEN, INTER, TOP_K = cold_call.HIDDEN, cold_call.INTER, cold_call.TOP_K
LIMIT = cold_call.LIMIT


def _codes(*names, count=4):
    return tuple((name, FQ[name], count) for name in names)


NT, KT = ("iq3nt", IQ3_NT, 6), ("iq1kt", IQ1_KT, 5)
SPECS = {
    "one": (NT, *_codes("fq3", count=6)),
    "two": (NT, *_codes("fq1p5", "fq3")),
    "three": (*_codes("fq1p5"), NT, *_codes("fq2p5"), KT, *_codes("fq3")),
    "alone": _codes("fq1p5", "fq1p75", "fq2p5", "fq3"),
    "old": (NT, ("fitq2", FITQ_2BIT, 5), *_codes("fq1p75"), KT),
    "eight": (
        NT,
        *_codes("fq0p5", "fq1", "fq1p25", "fq1p75", count=2),
        KT,
        *_codes("fq2", "fq3", "fq5", "fq6", count=2),
    ),
    "apart": (("iq4ks", IQ4_KS, 6), *_codes("fq3", count=6)),
}
# (one launch for all groups, compact prompt rows, folded sum)
SWITCHES = ((1, 1, 1), (0, 1, 1), (1, 0, 1), (1, 1, 0))
TOKENS = (1, 2, 3, 6, 54, 65, 150, 2048)


def in_signs():
    """One vector for every gate and up matrix of the file."""
    gen = torch.Generator(device="cuda").manual_seed(77)
    return torch.rand(HIDDEN, generator=gen, device="cuda") < 0.5


def packed_rows(qtype, shape, k, gen, blocks=(None, None)):
    """cold_call.packed_rows with FITQ's codes: a tensor of 2 * INTER rows is gate and up."""
    if qtype not in FITQ_COLD_TYPES:
        return nt_packed_rows(qtype, shape, k, gen)
    experts, rows = shape
    if rows != 2 * INTER:
        return ref.random_matrices(qtype, experts, rows, k, gen, None, blocks[1])
    halves = [
        ref.random_matrices(qtype, experts, INTER, k, gen, in_signs(), blocks[0])
        for _ in range(2)
    ]
    return torch.cat(halves, 1)


def with_signs_of(ggml_type, packed, matrices, gen):
    """Matrices of the 1.0 code with the signs of ``packed`` [experts, matrices * N, .]."""
    experts, rows, size = packed.shape
    k = fitq_matrix.columns(ggml_type, size)
    twin = fitq_reference.random_matrices(experts * matrices, rows // matrices, k, gen)
    whole = packed.reshape(experts * matrices, rows // matrices, size)
    for part in (fitq_matrix.in_signs, fitq_matrix.out_signs):
        part(FITQ_2BIT, twin).copy_(part(ggml_type, whole))
    return twin.view(experts, rows, -1)


def reference_rows(layer, x, ids, w, gen):
    """bf16 [routes, HIDDEN]: every cold route's row, zero for the others."""
    flat = ids.view(-1)
    routes = flat.numel()
    y = torch.zeros(routes, HIDDEN, device="cuda", dtype=torch.bfloat16)
    act = ref.activations(x, in_signs(), 1024)
    for g, (w13, w2) in zip(layer.groups, layer.group_weights()):
        mine = (flat >= g.lo) & (flat < g.hi)
        if g.w13_type not in FITQ_COLD_TYPES:
            local = torch.where(mine, flat - g.lo, -1).to(torch.int32).view(ids.shape)
            types = (g.w13_type, g.w2_type)
            got = hc.cold_moe(x, w13, w2, w, local, *types, LIMIT, rows_only=True)
            y[mine] = got[mine]
            continue
        code = g.w13_type
        rotated = torch.zeros(routes, 2 * INTER, device="cuda")
        of = [(flat == e).nonzero().view(-1) for e in range(g.lo, g.hi)]
        for e, at in enumerate(of):
            rows = ref.Rows(act.codes[at // TOP_K], act.scale[at // TOP_K])
            parts = [ref.rotated_rows(code, rows, m) for m in w13[e].chunk(2)]
            rotated[at] = torch.cat(parts, -1)
        twins = [with_signs_of(code, t, n, gen) for t, n in ((w13, 2), (w2, 1))]
        down, _ = fitq_moe.fitq_moe_swiglu_routes(rotated, flat, *twins, g.lo, LIMIT)
        for e, at in enumerate(of):
            rows = ref.Rows(down.values[at].int() - 128, down.scale[at])
            y[at] = ref.rows(code, ref.rotated_rows(code, rows, w2[e]), w2[e])
    return y


class TestColdFitqCodesGPU(cold_call.TestColdCallGPU):
    test_iq2s_iq3ks = test_iq3ks_iq2kt_iq1kt = test_classic_control_q4_0 = None
    test_iq2s_after_another_type = test_group_without_routes = None
    test_two_activation_layouts = test_expert_range = None
    test_shared_scratch_of_another_layout_is_refused = None

    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(cold_call, "packed_rows", packed_rows))

    @torch.inference_mode()
    def _case(self, name, switches=SWITCHES):
        layer, calls = self._layer(SPECS[name]), 0
        for tokens in TOKENS:
            x, topk, w, base, *remaps = self._inputs(tokens, layer.num_cold)
            _, ids = moe_hc._split_kernel(topk, *remaps)
            rows = reference_rows(layer, x, ids, w, self.gen)
            want = hc._weight_and_sum(rows, w, ids, tokens, TOP_K)
            self.assertTrue(bool(torch.isfinite(want).all()))
            for split_align in (False, True):
                for fused, compact, fold in switches:
                    label = f"{name} T={tokens} {split_align} {fused} {compact} {fold}"
                    with (
                        envs.SGLANG_HOTCOLD_GROUP_FUSED.override(bool(fused)),
                        envs.SGLANG_HOTCOLD_PREFILL_COMPACT.override(bool(compact)),
                        envs.SGLANG_HOTCOLD_DECODE_SUM_FOLD.override(bool(fold)),
                    ):
                        got = self._cold(layer, x, topk, w, remaps, None, split_align)
                        into = base.clone()
                        same = self._cold(layer, x, topk, w, remaps, into, split_align)
                    self.assertTrue(torch.equal(got, want), f"{label}: output")
                    self.assertIs(same, into)
                    self.assertTrue(torch.equal(into, base.add(want)), f"{label}: fold")
                    calls += 2
        print(f"{name} {[g.name for g in layer.groups]}: {calls} calls equal")
        return layer

    def test_one_code_beside_iq3nt(self):
        layer = self._case("one")
        self.assertEqual(layer.decode_align_block(6), 4)

    def test_two_codes_beside_iq3nt(self):
        self._case("two")

    def test_three_codes_between_two_ggml_types(self):
        self._case("three")

    def test_codes_alone(self):
        self._case("alone")

    def test_the_2_bit_code_of_1_0_beside_a_new_one(self):
        self._case("old")

    def test_eight_codes_beside_two_ggml_types(self):
        self._case("eight", SWITCHES[:1])

    def test_beside_a_type_on_its_own_kernels(self):
        self._case("apart", SWITCHES[:1])

    @torch.inference_mode()
    def test_blocks_of_16_and_32_routes(self):
        layer = self._layer(SPECS["two"])
        for tokens in (65, 2048):
            x, topk, w, base, *remaps = self._inputs(tokens, layer.num_cold)
            want = self._cold(layer, x, topk, w, remaps, base.clone(), False)
            for staged in (32, 0):
                with (
                    envs.SGLANG_HOTCOLD_MMQ_STAGED.override(staged),
                    envs.SGLANG_HOTCOLD_MMQ_WIDE.override(0),
                ):
                    got = self._cold(layer, x, topk, w, remaps, base.clone(), False)
                self.assertTrue(torch.equal(got, want), f"T={tokens} {staged}")

    @torch.inference_mode()
    def test_a_layer_of_one_code(self):
        """The one-type layer's call, and past the vector launch's 65,535 routes."""
        (group,) = cold_call.groups_of(_codes("fq3", count=10))
        w13 = packed_rows(group.w13_type, (10, 2 * INTER), HIDDEN, self.gen)
        w2 = packed_rows(group.w2_type, (10, HIDDEN), INTER, self.gen)
        layer = cold_call.one_type(group, w13, w2)
        layer.check_kernels()
        for tokens in (1, 6, 65, 11000):
            x, topk, w, base, *remaps = self._inputs(tokens, layer.num_cold)
            _, ids = moe_hc._split_kernel(topk, *remaps)
            got = [layer(x, w, ids, kernel=k) for k in ("vec", "vecm", "mmq")]
            self.assertTrue(torch.equal(got[0], got[1]), f"T={tokens}")
            self.assertTrue(torch.equal(got[0], got[2]), f"T={tokens}")
            into = self._cold(layer, x, topk, w, remaps, base.clone(), True)
            self.assertTrue(torch.equal(into, base.add(got[0])), f"T={tokens}")

    @torch.inference_mode()
    def test_input_rotations(self):
        """The rotated rows for blocks of 128 to 1,024 columns against the reference's bits,
        and down matrices of 128 and of 256 in one layer: the SwiGLU's rows within one code
        of fp64, the same on both launches, and the same output on every path."""
        x = (torch.randn(3, HIDDEN, generator=self.gen, device="cuda") * 0.5).bfloat16()
        spec = _codes("fq1p5", "fq3")
        for first in (128, 256, 512, 1024):
            blocks = [(first, 128), (first, 256)]
            layer = self._layer_of_blocks(spec, blocks)
            mine = layer.groups
            weights = layer.group_weights()
            groups = fitq_codes_moe.CodeGroups(
                [a for a, _ in weights],
                [b for _, b in weights],
                tuple(g.w13_type for g in mine),
                tuple(g.lo for g in mine),
                first,
                (128, 256),
            )
            self.assertEqual([b.fitq_input_block for _, b in weights], [128, 256])
            act, _ = fitq_codes_moe.fitq_codes_input_rows(x, groups)
            want = ref.activations(x, in_signs(), first)
            self.assertTrue(torch.equal(act.values.int() - 128, want.codes), str(first))
            self.assertTrue(torch.equal(act.scale, want.scale))
            self.assertTrue(torch.equal(act.sum, want.codes.sum(-1).int()))

            flat = torch.arange(-1, layer.num_cold, device="cuda", dtype=torch.int32)
            h = torch.randn(flat.numel(), 2 * INTER, generator=self.gen, device="cuda")
            got = fitq_codes_moe.fitq_codes_swiglu_rows(
                h.bfloat16(), flat, groups, LIMIT
            )
            a = fitq_reference.swiglu(h.bfloat16(), LIMIT)
            for r, slot in enumerate(flat.tolist()):
                if slot < 0:
                    continue
                g = next(i for i, g in enumerate(mine) if g.lo <= slot < g.hi)
                packed = weights[g][1][slot - mine[g].lo]
                signs = fitq_matrix.unpack(mine[g].w2_type, packed).in_signs
                v = fitq.rotate(torch.where(signs, -a[r], a[r]), (128, 256)[g])
                code = torch.round(v * 127 / v.abs().max())
                off = (code - (got.values[r].int() - 128)).abs()
                self.assertLessEqual(float(off.max()), 1.0)
                self.assertLess(float((off > 0).float().mean()), 0.01)
            for tokens in (2, 54, 300):
                inputs, topk, w, base, *remaps = self._inputs(tokens, layer.num_cold)
                _, ids = moe_hc._split_kernel(topk, *remaps)
                rows = [layer(inputs, w, ids, kernel=k) for k in ("vec", "vecm", "mmq")]
                self.assertTrue(torch.equal(rows[0], rows[1]), f"{first} T={tokens}")
                self.assertTrue(torch.equal(rows[0], rows[2]), f"{first} T={tokens}")

    def _layer_of_blocks(self, spec, blocks):
        """A layer whose groups have the input rotations ``blocks`` (gate and up, down)."""
        each = iter([b for pair in blocks for b in (pair, pair)])

        def rows(qtype, shape, k, gen):
            return packed_rows(qtype, shape, k, gen, next(each))

        with patch.object(cold_call, "packed_rows", rows):
            return self._layer(spec)

    @torch.inference_mode()
    def test_poisoned_buffers(self):
        layer = self._layer(SPECS["three"])
        for tokens in TOKENS[:-1]:
            x, topk, w, base, *remaps = self._inputs(tokens, layer.num_cold)
            for compact in (True, False):
                with envs.SGLANG_HOTCOLD_PREFILL_COMPACT.override(compact):
                    clean = self._cold(layer, x, topk, w, remaps, base.clone(), True)
                    with cold_call.poisoned_buffers():
                        dirty = self._cold(
                            layer, x, topk, w, remaps, base.clone(), True
                        )
                self.assertTrue(torch.equal(clean, dirty), f"T={tokens} {compact}")

    @torch.inference_mode()
    def test_graph_replay(self):
        layer = self._layer(SPECS["three"])
        codes = layer.groups[2]
        for tokens in (1, 2, 4, 9, 54, 150):
            x, topk, w, base, *remaps = self._inputs(tokens, layer.num_cold)
            out_buf = base.clone()
            self._cold(layer, x, topk, w, remaps, out_buf.clone(), True)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = self._cold(layer, x, topk, w, remaps, out_buf, True)
            for skip in (None, (codes.lo, codes.hi), (0, codes.lo)):
                x2, topk2, w2, base2, *_ = self._inputs(tokens, layer.num_cold, skip)
                for old, new in ((x, x2), (topk, topk2), (w, w2), (out_buf, base2)):
                    old.copy_(new)
                graph.replay()
                eager = self._cold(layer, x, topk, w, remaps, base2.clone(), True)
                self.assertTrue(torch.equal(out, eager), f"T={tokens} {skip}")
            del graph

    @torch.inference_mode()
    def test_no_call_loads_a_module(self):
        real, loaded = jit_cache.find_prebuilt, []

        def find(**kwargs):
            loaded.append(kwargs["module_name"])
            return real(**kwargs)

        for name in ("one", "old", "apart"):
            layer = self._layer(SPECS[name])  # with check_kernels
            with patch.object(jit_cache, "find_prebuilt", find):
                for tokens in (1, 2, 3, 9, 54, 65, 2048):
                    x, topk, w, base, *remaps = self._inputs(tokens, layer.num_cold)
                    self._cold(layer, x, topk, w, remaps, base, True)
        parts = ("gguf_moe_vec", "gguf_moe_mmq", "gguf_moe_cold", "fitq", "silu")
        self.assertEqual([n for n in loaded if any(p in n for p in parts)], [])

    @torch.inference_mode()
    def test_imatrix_collector(self):
        """The codes' routes are counted as the other groups', on both kinds of paths."""
        layer = self._layer(SPECS["two"])
        for tokens in (6, 150):
            x, topk, w, base, *remaps = self._inputs(tokens, layer.num_cold)
            _, ids = moe_hc._split_kernel(topk, *remaps)
            seen = []
            for kernel in ("vecm", "mmq"):
                c = hc.HotColdImatrixCollector("")
                c.set_num_slots(0, layer.num_cold, HIDDEN, INTER, "cuda")
                args = (x, layer.groups, layer.group_weights(), (), w, ids, LIMIT)
                got = hc.cold_moe_groups(*args, layer_id=0, collector=c, kernel=kernel)
                want = layer(x, w, ids, kernel=kernel)
                self.assertTrue(torch.equal(got, want), f"T={tokens} {kernel}")
                seen.append((c.sum_x2[0], c.sum_a2[0], c.count[0]))
            for a, b in zip(*seen):
                for g in layer.groups[1:]:
                    part = slice(g.lo, g.hi)
                    self.assertTrue(torch.allclose(a[part], b[part], rtol=1e-12))
            count = torch.bincount(ids[ids >= 0], minlength=layer.num_cold)
            self.assertEqual(seen[0][2].tolist(), count.tolist())


if __name__ == "__main__":
    unittest.main()
