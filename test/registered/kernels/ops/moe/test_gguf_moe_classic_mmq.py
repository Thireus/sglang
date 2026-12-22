"""The int8 tensor-core matmul (MMQ) of ggml's classic types: the GGUF MoE MMQ kernel
(``gguf_moe_mmq``) on the tile loaders of ``sgl_kernel/quantization/gguf_mma/mmq_classic.cuh``.

The reference weights are gguf-py's numpy dequantisation of the same packed rows (ggml's CPU
``dequantize_row_*`` in fp32), so a loader that decodes a block differently fails here.

* On inputs whose products and sums are exact in fp32 (scales and mins that are powers of two,
  activations that are whole steps of their Q8_1 scale) the kernel's output must be the exact
  product bit for bit, in fp32 and in bf16, whatever its summation order: every code, sub-block
  scale, min, sign and grid entry of random packed rows.
* On real-valued inputs the fp32 build must equal the float64 product of the dequantised
  weights and the activations as the kernel rounds them (Q8_1: 8 bits a 32 values) up to float
  rounding, and the bf16 build must stay within the activation rounding's error of
  dequantise-then-multiply (bf16 weights, dense matmul).
* The rows are the edge ones: 1, 6, 17, 129 and 2048 rows of input, a width of one step (256),
  one output row, an output height off the 128-row tile (200); every block size the kernel is
  built for, the ones of its 32-row product (64 and 128 rows of input a block) included; rows of
  the extreme byte values against activations at full scale; all-zero activations.
* The rows a CUDA graph replays, the host checks, and the row layouts against gguf-py's.
* ``fused_moe_gguf`` sends all-classic experts above 64 tokens to this kernel;
  SGLANG_GGUF_CLASSIC_MMQ=legacy and SGLANG_GGUF_NATIVE_TYPES=none keep the earlier kernels.
* The dense form of the kernel (``gguf_mmq_matmul``) on the classic tiles: this kernel's
  bits with one CTA a tile, within float rounding of them with its work cut into ranges;
  ``fused_mul_mat_gguf`` sends a classic type to it from two rows of input and keeps the vector
  kernel at one, with the same switches, and a width off the 256-value step keeps the earlier
  kernels. A merged layer whose shards share a classic type is one call.
* Past a type's rows on the batched kernel a dense layer dequantises into the shared scratch
  reserved at load (the prebuilt dequantiser's bits from the JIT formats): no allocation in the
  call or in a captured graph, nothing reserved when the route is not used. IQ3_S's format is
  compared with the prebuilt dequantiser only with ``SGLANG_TEST_GGUF_AOT_IQ3_S=1``: it reads the
  grid table that library shares, whose values are this tree's only when it is built from it.

``SGLANG_TEST_GGUF_CLASSIC_FIXTURES`` may name a directory of real rows written by ggml's
quantiser (``<TYPE NAME>.npy``, uint8 [N, row_bytes]): they run the real-valued case too.
"""

import itertools
import os
import unittest
from unittest import mock

import gguf
import numpy as np
import torch

from sglang.kernels.jit.utils import load_jit, make_cpp_args, parallel_compile
from sglang.kernels.ops.moe.gguf_moe_mmq import (
    GGUF_MOE_MMQ_CLASSIC_TYPES,
    GGUF_MOE_MMQ_TYPES,
    _jit_gguf_moe_mmq_module,
    gguf_moe_mmq,
    gguf_moe_mmq_block_size,
    gguf_moe_mmq_row_bytes,
)
from sglang.kernels.ops.quantization import gguf_dequantize
from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.gguf_classic_reference import (
    EXACT_ACT_SCALE,
    EXACT_UNIT,
    EXACT_WEIGHT_SCALE,
    IQ1_M,
    LAYOUT,
    dequant,
    exact_activations_for,
    packed_rows,
    q8_1,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=600, stage="nightly", runner_config="1-gpu-large")

TYPES = tuple(sorted(GGUF_MOE_MMQ_CLASSIC_TYPES))
HIDDEN, INTER = 5120, 2304
TOKENS = (1, 6, 17, 129, 2048)
# (K, N): one step and one row, one step and a height off the 128-row tile, two projections
SHAPES = ((256, 1), (256, 200), (HIDDEN, 2 * INTER), (INTER, HIDDEN))
EXPERTS, TOP_K = 4, 3
# the op's own block sizes, and the ones whose products take 32 weight rows a warp
BLOCKS = (16, 32, 64, 128)
NMSE_BOUND = 5e-4  # the activation rounding (ik test-backend-ops MUL_MAT_ID)
MAX_ERR_BOUND = 2e-2  # x max|ref|
FLOAT_BOUND = 1e-6  # x sum of |terms|: fp32 rounding of the scales, products and sums
FIXTURES = os.environ.get("SGLANG_TEST_GGUF_CLASSIC_FIXTURES")


def routes(tokens, experts, top_k, gen, inactive=0.25):
    keys = torch.rand(tokens, experts, generator=gen, device="cuda")
    ids = keys.argsort(dim=1)[:, :top_k].to(torch.int32)
    if inactive > 0:
        ids[torch.rand(tokens, top_k, generator=gen, device="cuda") < inactive] = -1
    return ids.contiguous()


def reference(x, weights, ids, top_k):
    """float64 [routes, N]: x[route // top_k] @ W[expert].T, 0 for a negative route."""
    flat = ids.reshape(-1)
    out = torch.zeros(
        flat.numel(), weights.shape[1], dtype=torch.float64, device="cuda"
    )
    for e in flat[flat >= 0].unique().tolist():
        r = (flat == e).nonzero().squeeze(1)
        out[r] = x[r // top_k].double() @ weights[e].double().T
    return out


def _module(dtype, qtype, block):
    """The kernel build for ``block`` rows of input a CTA: the op's own for its block sizes,
    the same template for the larger ones a dense caller takes."""
    if block in (16, 32):
        return _jit_gguf_moe_mmq_module(dtype, qtype, block)
    args = make_cpp_args(dtype, qtype, block)
    return load_jit(
        "gguf_moe_mmq",
        *args,
        cuda_files=["moe/gguf_moe_mmq.cuh"],
        cuda_wrappers=[("project", f"gguf_moe_mmq<{args}>")],
    )


def mmq(x, w, ids, qtype, top_k, block=None):
    block = block or gguf_moe_mmq_block_size(qtype)
    sorted_ids, expert_ids, post_padded = moe_align_block_size(
        ids, block, w.shape[0], pad_expert_ids=True
    )
    if block in (16, 32):
        return gguf_moe_mmq(
            x,
            w,
            sorted_ids,
            expert_ids,
            post_padded,
            qtype,
            w.shape[1],
            top_k,
            x.shape[0],
            block,
        )
    tokens, k = x.shape
    out = torch.zeros((tokens * top_k, w.shape[1]), dtype=x.dtype, device=x.device)
    scratch = torch.empty((k // 128, tokens, 36), dtype=torch.int32, device=x.device)
    _module(x.dtype, qtype, block).project(
        x,
        w,
        sorted_ids,
        expert_ids,
        post_padded,
        out,
        scratch,
        top_k,
        w.shape[1],
        tokens,
    )
    return out


def nmse(y, ref):
    y, ref = y.double(), ref.double()
    return float(((y - ref) ** 2).sum() / (ref**2).sum().clamp_min(1e-300))


class TestGgufMoeClassicMmq(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        builders = []
        for qtype in TYPES:
            for dtype in (torch.float32, torch.bfloat16):
                for block in BLOCKS:
                    builders.append(lambda t=qtype, d=dtype, b=block: _module(d, t, b))
        parallel_compile(builders, max_workers=8)

    def test_tables_agree(self):
        """The op's row layouts are gguf-py's, and no id is in both tables."""
        self.assertFalse(set(GGUF_MOE_MMQ_CLASSIC_TYPES) & set(GGUF_MOE_MMQ_TYPES))
        self.assertLessEqual(set(TYPES), set(LAYOUT))
        for qtype in TYPES:
            vals, bsz = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(qtype)]
            self.assertEqual(LAYOUT[qtype][:2], (vals, bsz))
            self.assertEqual(
                GGUF_MOE_MMQ_CLASSIC_TYPES[qtype], (0, bsz * (256 // vals))
            )
            self.assertEqual(
                gguf_moe_mmq_row_bytes(qtype, HIDDEN), HIDDEN // vals * bsz
            )

    @torch.inference_mode()
    def test_bit_identical_on_exact_inputs(self):
        """The exact result, bit for bit, in fp32 and bf16, at every block size."""
        gen = torch.Generator(device="cuda").manual_seed(12)
        for qtype in TYPES:
            checked = exact = 0
            for k, n in SHAPES:
                w = packed_rows(qtype, (EXPERTS, n), k, gen, exact=True)
                weights = dequant(w, qtype)
                for tokens in TOKENS:
                    ids = routes(tokens, EXPERTS, TOP_K, gen)
                    # where every partial sum of every order is a whole number of units
                    # below 2**24, it is exact in fp32
                    x, ok = exact_activations_for(
                        tokens,
                        k,
                        gen,
                        lambda x, wts=weights, ids=ids: (
                            reference(x.abs(), wts.abs(), ids, TOP_K) / EXACT_UNIT
                        ),
                    )
                    self.assertTrue(torch.equal(q8_1(x), x.double()))
                    ref = reference(x, weights, ids, TOP_K)
                    for dtype in (torch.float32, torch.bfloat16):
                        expect = ref.to(dtype)
                        for block in BLOCKS:
                            y = mmq(x.to(dtype), w, ids, qtype, TOP_K, block)
                            same = y == expect
                            label = f"type={qtype} block={block} {dtype} K={k} N={n} T={tokens}"
                            self.assertTrue(bool((same | ~ok).all()), label)
                            checked += int(ok.sum())
                            exact += int((same & ok).sum())
                del w, weights
                torch.cuda.empty_cache()
            print(f"exact type={qtype}: {exact} of {checked} values bit-identical")
            self.assertEqual(exact, checked)

    def _check_real(self, qtype, w, k, tokens_list, gen, label):
        """Real-valued activations through the kernel of packed experts ``w``."""
        weights = dequant(w, qtype)
        weights16 = weights.bfloat16()
        n, top_k = w.shape[1], min(TOP_K, w.shape[0])
        worst = {"float": 0.0, "nmse": 0.0}
        for tokens in tokens_list:
            x = torch.randn(tokens, k, generator=gen, device="cuda").bfloat16()
            ids = routes(tokens, w.shape[0], top_k, gen)
            xq = q8_1(x)
            ref = reference(xq, weights, ids, top_k)
            terms = reference(xq.abs(), weights.abs(), ids, top_k)
            flat = ids.reshape(-1)
            dense = torch.zeros(flat.numel(), n, dtype=torch.bfloat16, device="cuda")
            for e in flat[flat >= 0].unique().tolist():
                r = (flat == e).nonzero().squeeze(1)
                dense[r] = x[r // top_k] @ weights16[e].T
            for block in BLOCKS:
                tag = f"{label} block={block} T={tokens}"
                y32 = mmq(x.float(), w, ids, qtype, top_k, block)
                ratio = float(
                    ((y32.double() - ref).abs() / terms.clamp_min(1e-30)).max()
                )
                self.assertLessEqual(ratio, FLOAT_BOUND, tag)
                y16 = mmq(x, w, ids, qtype, top_k, block)
                # the rounding's error is a statistic: judged on outputs of 4096 values
                # and more (a handful of values has no stable mean or maximum)
                if y16.numel() >= 4096:
                    err = nmse(y16, dense)
                    self.assertLessEqual(err, NMSE_BOUND, tag)
                    self.assertLessEqual(
                        float((y16.double() - dense.double()).abs().max()),
                        MAX_ERR_BOUND * float(dense.double().abs().max()),
                        tag,
                    )
                    worst["nmse"] = max(worst["nmse"], err)
                self.assertEqual(int(y16[flat < 0].count_nonzero()), 0, tag)
                self.assertEqual(int(y32[flat < 0].count_nonzero()), 0, tag)
                worst["float"] = max(worst["float"], ratio)
        print(
            f"{label}: fp32 max |y - ref| / sum|terms| {worst['float']:.2e}, "
            f"bf16 nmse vs dequantise-then-multiply {worst['nmse']:.2e}"
        )

    @torch.inference_mode()
    def test_matches_dequantise_then_multiply(self):
        gen = torch.Generator(device="cuda").manual_seed(13)
        for qtype in TYPES:
            for k, n in SHAPES:
                w = packed_rows(qtype, (EXPERTS, n), k, gen)
                self._check_real(
                    qtype, w, k, TOKENS, gen, f"random type={qtype} K={k} N={n}"
                )
                del w
                torch.cuda.empty_cache()

    @unittest.skipUnless(FIXTURES, "no fixtures of ggml's quantiser")
    @torch.inference_mode()
    def test_real_rows(self):
        """Rows written by ggml's quantiser, as two experts."""
        gen = torch.Generator(device="cuda").manual_seed(14)
        seen = 0
        for qtype in TYPES:
            path = os.path.join(
                FIXTURES, f"{gguf.GGMLQuantizationType(qtype).name}.npy"
            )
            if not os.path.exists(path):
                continue
            rows = torch.from_numpy(np.load(path)).cuda()
            vals, bsz, _ = LAYOUT[qtype]
            k = rows.shape[1] // bsz * vals
            n = rows.shape[0] // 2
            w = rows[: 2 * n].view(2, n, rows.shape[1]).contiguous()
            self._check_real(
                qtype, w, k, (6, 129, 600), gen, f"real type={qtype} K={k}"
            )
            seen += 1
        self.assertGreater(seen, 0)

    @torch.inference_mode()
    def test_extreme_bytes_at_full_scale(self):
        """Rows of one byte value (0x00, 0x7f, 0x80, 0xff: the extreme codes, scales, mins and
        grid entries) against activations of +-127 steps everywhere: no int8 product or
        accumulator wraps."""
        gen = torch.Generator(device="cuda").manual_seed(15)
        k, n = 512, 130
        for qtype in TYPES:
            vals, bsz, offs = LAYOUT[qtype]
            for byte in (0x00, 0x7F, 0x80, 0xFF):
                w = torch.full(
                    (1, n, k // vals, bsz), byte, dtype=torch.uint8, device="cuda"
                )
                half = torch.tensor([EXACT_WEIGHT_SCALE], dtype=torch.float16)
                for o in offs:
                    w[..., o : o + 2] = half.view(torch.uint8).cuda()
                if qtype == IQ1_M:  # the half 2**-10 = 0x1400 in the top nibbles
                    for j, nib in enumerate((0x0, 0x0, 0x4, 0x1)):
                        w[..., 49 + 2 * j] = (byte & 0x0F) | (nib << 4)
                w = w.view(1, n, -1).contiguous()
                weights = dequant(w, qtype)
                for tokens in (1, 129):
                    sign = 1 - 2 * torch.randint(
                        0, 2, (tokens, k), generator=gen, device="cuda"
                    )
                    x = sign.float() * (127 * EXACT_ACT_SCALE)
                    ids = torch.zeros((tokens, 1), dtype=torch.int32, device="cuda")
                    ref = reference(x, weights, ids, 1)
                    bound = reference(x.abs(), weights.abs(), ids, 1) / EXACT_UNIT
                    for block in BLOCKS:
                        y = mmq(x, w, ids, qtype, 1, block)
                        tag = f"type={qtype} byte={byte:#x} block={block} T={tokens}"
                        err = ((y.double() - ref).abs() / bound.clamp_min(1.0)).max()
                        # exact below 2**24 units, one rounding a term above
                        self.assertLessEqual(float(err), EXACT_UNIT * 2.0**-23, tag)
                        exact = bound < 2**24
                        self.assertTrue(torch.equal(y[exact], ref.float()[exact]), tag)

    @torch.inference_mode()
    def test_zero_activations(self):
        """All-zero rows of input give +0.0 in every output."""
        gen = torch.Generator(device="cuda").manual_seed(16)
        k, n = 512, 200
        for qtype in TYPES:
            w = packed_rows(qtype, (2, n), k, gen)
            for dtype in (torch.float32, torch.bfloat16):
                x = torch.randn(40, k, generator=gen, device="cuda").to(dtype)
                x[::2] = 0
                ids = routes(40, 2, 2, gen, inactive=0.0)
                for block in BLOCKS:
                    y = mmq(x, w, ids, qtype, 2, block).view(40, 2, n)
                    zero = y[::2].contiguous()
                    bits = zero.view(
                        torch.int32 if dtype == torch.float32 else torch.int16
                    )
                    self.assertEqual(int(bits.count_nonzero()), 0, f"type={qtype}")
                    self.assertGreater(int(y[1::2].count_nonzero()), 0)

    def test_graph_replay_matches_eager(self):
        """A captured call replays on new activations and routes with the eager bits."""
        gen = torch.Generator(device="cuda").manual_seed(17)
        k, n, tokens = 512, 200, 96
        for qtype in TYPES:
            w = packed_rows(qtype, (EXPERTS, n), k, gen)
            x = torch.randn(tokens, k, generator=gen, device="cuda").bfloat16()
            ids = routes(tokens, EXPERTS, TOP_K, gen)
            with torch.inference_mode():
                mmq(x, w, ids, qtype, TOP_K)  # build outside the capture
            graph = torch.cuda.CUDAGraph()
            with torch.inference_mode(), torch.cuda.graph(graph):
                y = mmq(x, w, ids, qtype, TOP_K)
            with torch.inference_mode():
                for _ in range(2):
                    x.copy_(
                        torch.randn(tokens, k, generator=gen, device="cuda").bfloat16()
                    )
                    ids.copy_(routes(tokens, EXPERTS, TOP_K, gen))
                    graph.replay()
                    self.assertTrue(
                        torch.equal(y, mmq(x, w, ids, qtype, TOP_K)), f"type={qtype}"
                    )

    def test_row_size_is_checked(self):
        """A row of another size than the type's, and a width off the 256 step, are refused."""
        for qtype in TYPES:
            vals, bsz, _ = LAYOUT[qtype]
            rb = 512 // vals * bsz
            x = torch.zeros((4, 512), dtype=torch.float32, device="cuda")
            ids = torch.zeros((4, 1), dtype=torch.int32, device="cuda")
            bad = torch.zeros((1, 8, rb + 2), dtype=torch.uint8, device="cuda")
            with self.assertRaises(Exception):
                mmq(x, bad, ids, qtype, 1)
            with self.assertRaises(ValueError):
                gguf_moe_mmq_row_bytes(qtype, 288)

    @torch.inference_mode()
    def test_moe_layer_route(self):
        """fused_moe_gguf: all-classic experts on the GGUF MoE MMQ kernel's bits from
        the type's load on (here 32 routes per expert: the staged kernel)."""
        from sglang.kernels.ops.activation.activation import silu_and_mul
        from sglang.kernels.ops.moe.gguf_moe_mmq import gguf_moe_mmq_block_size
        from sglang.srt.layers.quantization import gguf as layer

        gen = torch.Generator(device="cuda").manual_seed(28)
        hidden, inter, experts, top_k, tokens = 512, 256, 6, 2, 96
        for qtype in (2, 12, 14, 23, 16):  # Q4_0, Q4_K, Q6_K, IQ4_XS, IQ2_XXS
            w1 = packed_rows(qtype, (experts, 2 * inter), hidden, gen)
            w2 = packed_rows(qtype, (experts, hidden), inter, gen)
            x = torch.randn(tokens, hidden, generator=gen, device="cuda").bfloat16()
            ids = torch.rand(tokens, experts, generator=gen, device="cuda").argsort(
                dim=1
            )[:, :top_k]
            ids = ids.to(torch.int32).contiguous()
            weights = torch.rand(tokens, top_k, generator=gen, device="cuda").bfloat16()
            got = layer.fused_moe_gguf(x, w1, w2, weights, ids, qtype, qtype, "silu")
            block = gguf_moe_mmq_block_size(qtype)
            route = moe_align_block_size(ids, block, experts, pad_expert_ids=True)
            up = gguf_moe_mmq(x, w1, *route, qtype, 2 * inter, top_k, tokens, block)
            down = gguf_moe_mmq(
                silu_and_mul(up), w2, *route, qtype, hidden, 1, tokens * top_k, block
            )
            layer.apply_gguf_moe_weights(down, weights, ids)
            want = torch.empty_like(x)
            layer.moe_sum(down.view(tokens, top_k, hidden), want)
            self.assertTrue(torch.equal(got, want), f"type={qtype}")
            # the earlier kernels with either switch: the same bits from both
            with envs.SGLANG_GGUF_CLASSIC_MMQ.override("legacy"):
                legacy = layer.fused_moe_gguf(
                    x, w1, w2, weights, ids, qtype, qtype, "silu"
                )
            with envs.SGLANG_GGUF_NATIVE_TYPES.override("none"):
                none = layer.fused_moe_gguf(
                    x, w1, w2, weights, ids, qtype, qtype, "silu"
                )
            self.assertTrue(torch.equal(legacy, none), f"type={qtype}")
            err = (got.float() - legacy.float()).abs().max() / legacy.abs().max()
            self.assertLess(float(err), 0.2, f"type={qtype}")
            # the earlier kernels keep the vector kernel at 64 tokens with either
            # setting of the classic switch
            with envs.SGLANG_GGUF_MOE_KERNEL.override("legacy"):
                few = layer.fused_moe_gguf(
                    x[:64], w1, w2, weights[:64], ids[:64], qtype, qtype, "silu"
                )
                with envs.SGLANG_GGUF_CLASSIC_MMQ.override("legacy"):
                    few_legacy = layer.fused_moe_gguf(
                        x[:64], w1, w2, weights[:64], ids[:64], qtype, qtype, "silu"
                    )
            self.assertTrue(torch.equal(few, few_legacy), f"type={qtype}")

    @torch.inference_mode()
    def test_dense_kernel(self):
        """The dense form of the kernel on the classic tiles: this kernel's bits as one expert
        with one CTA a tile, at every tile width; within float rounding of them when its work
        is cut into ranges, and the same bits where the sums are exact."""
        from sglang.kernels.ops.moe.gguf_moe_mmq import (
            GGUF_MMQ_DENSE_TILES,
            gguf_mmq_matmul,
            gguf_mmq_matmul_serves,
        )

        gen = torch.Generator(device="cuda").manual_seed(18)
        worst = 0.0
        for qtype in TYPES:
            for k, n in ((256, 200), (2304, 640)):
                w = packed_rows(qtype, (n,), k, gen)
                weights = dequant(w, qtype).double()
                for rows in (1, 17, 300):
                    x = torch.randn(rows, k, generator=gen, device="cuda").bfloat16()
                    self.assertTrue(gguf_mmq_matmul_serves(x, w, qtype))
                    ids = torch.zeros((rows, 1), dtype=torch.int32, device="cuda")
                    terms = q8_1(x).abs() @ weights.abs().T
                    for dtype in (torch.float32, torch.bfloat16):
                        ref = mmq(x.to(dtype), w.unsqueeze(0), ids, qtype, 1)
                        for tile in GGUF_MMQ_DENSE_TILES:
                            y = gguf_mmq_matmul(x.to(dtype), w, qtype, tile, 0)
                            tag = f"type={qtype} K={k} N={n} rows={rows} tile={tile} {dtype}"
                            self.assertTrue(torch.equal(y, ref), tag)
                    plain = gguf_mmq_matmul(x.float(), w, qtype, 128, 0)
                    for ranges in (2, 7, 188):
                        y = gguf_mmq_matmul(x.float(), w, qtype, 128, ranges)
                        ratio = float(
                            (
                                (y.double() - plain.double()).abs()
                                / terms.clamp_min(1e-30)
                            ).max()
                        )
                        self.assertLessEqual(
                            ratio, FLOAT_BOUND, f"type={qtype} ranges={ranges}"
                        )
                        worst = max(worst, ratio)
                # exact inputs: any cut gives the uncut bits
                w = packed_rows(qtype, (n,), k, gen, exact=True)
                weights = dequant(w, qtype).double()
                x, ok = exact_activations_for(
                    40,
                    k,
                    gen,
                    lambda x, wts=weights: (
                        (x.double().abs() @ wts.abs().T) / EXACT_UNIT
                    ),
                )
                expect = (x.double() @ weights.T).float()
                for ranges in (0, 3, 188):
                    y = gguf_mmq_matmul(x, w, qtype, 16, ranges)
                    self.assertTrue(
                        bool(((y == expect) | ~ok).all()),
                        f"type={qtype} ranges={ranges}",
                    )
        print(
            f"dense kernel, cut into ranges: fp32 max |cut - uncut| / sum|terms| {worst:.2e}"
        )

    @torch.inference_mode()
    def test_dense_layer_route(self):
        """fused_mul_mat_gguf: the vector kernel at one row of input (two for the standard
        types), the batched MMQ kernel above; either switch and a width off the 256-value step
        keep the earlier kernels."""
        from sglang.kernels.ops.moe.gguf_moe_mmq import gguf_mmq_matmul
        from sglang.srt.layers.quantization import gguf as layer

        gen = torch.Generator(device="cuda").manual_seed(19)
        k, n = 512, 200
        for qtype in TYPES + (22,):
            w = packed_rows(qtype, (n,), k, gen)
            x = torch.randn(20, k, generator=gen, device="cuda").bfloat16()
            self.assertIn(qtype, layer.classic_mmq_types())
            first = layer._CLASSIC_DENSE_MMQ_MIN_ROWS.get(qtype, 2)
            self.assertEqual(
                first,
                {
                    2: 3,
                    3: 3,
                    6: 3,
                    7: 3,
                    8: 3,
                    10: 3,
                    11: 3,
                    12: 3,
                    13: 3,
                    14: 3,
                    18: 3,
                    19: 4,
                    21: 4,
                    22: 4,
                    29: 4,
                }.get(qtype, 2),
            )
            for rows in range(1, first):
                self.assertIsNone(layer.native_dense_route(x[:rows], w, qtype))
                if layer.gguf_vec_rows_serves(x[:rows], w, qtype):
                    below = layer.gguf_vec_rows_matmul(x[:rows], w, qtype)
                else:
                    below = layer.ggml_mul_mat_vec_a8(w, x[:rows], qtype, n)
                self.assertTrue(
                    torch.equal(layer.fused_mul_mat_gguf(x[:rows], w, qtype), below),
                    f"type={qtype} rows={rows}",
                )
            for rows in (first, 7, 20):
                self.assertEqual(layer.native_dense_route(x[:rows], w, qtype), "mmq")
                y = layer.fused_mul_mat_gguf(x[:rows], w, qtype)
                self.assertTrue(
                    torch.equal(y, gguf_mmq_matmul(x[:rows], w, qtype)),
                    f"type={qtype} rows={rows}",
                )
            # the earlier route: the vector kernel up to its rows, then the dp4a kernel or
            # the dequantised matrix
            if qtype in layer.IMATRIX_QUANT_TYPES:
                earlier = x @ layer.dequantize_gguf_weight(w, qtype, x.dtype).T
            else:
                earlier = layer.ggml_mul_mat_a8(w, x, qtype, n)
            with envs.SGLANG_GGUF_CLASSIC_MMQ.override("legacy"):
                few = layer.fused_mul_mat_gguf(x[:2], w, qtype)
            for switch in (
                envs.SGLANG_GGUF_CLASSIC_MMQ.override("legacy"),
                envs.SGLANG_GGUF_NATIVE_TYPES.override("none"),
            ):
                with switch:
                    self.assertNotIn(qtype, layer.classic_mmq_types())
                    self.assertIsNone(layer.native_dense_route(x, w, qtype))
                    self.assertTrue(
                        torch.equal(layer.fused_mul_mat_gguf(x, w, qtype), earlier),
                        f"type={qtype}",
                    )
                    self.assertTrue(
                        torch.equal(layer.fused_mul_mat_gguf(x[:2], w, qtype), few),
                        f"type={qtype}",
                    )
            # one row of input is the same call with and without the route
            with envs.SGLANG_GGUF_CLASSIC_MMQ.override("legacy"):
                one = layer.fused_mul_mat_gguf(x[:1], w, qtype)
            self.assertTrue(torch.equal(layer.fused_mul_mat_gguf(x[:1], w, qtype), one))
        # a row of 288 values (blocks of 32): not whole steps of 256
        w = packed_rows(2, (n,), 288, gen)
        x = torch.randn(20, 288, generator=gen, device="cuda").bfloat16()
        self.assertIsNone(layer.native_dense_route(x, w, 2))
        self.assertTrue(
            torch.equal(
                layer.fused_mul_mat_gguf(x, w, 2), layer.ggml_mul_mat_a8(w, x, 2, n)
            )
        )

    @torch.inference_mode()
    def test_q2_k_rows_need_four_bytes(self):
        """Q2_K's block ends with a half2 (scale, min) read in one 4-byte load: a matrix
        whose rows start 2 bytes off a 4-byte address is refused by the dense route (the
        type's other paths), one on a 4-byte address is served."""
        from sglang.kernels.ops.moe.gguf_moe_mmq import gguf_mmq_matmul_serves
        from sglang.srt.layers.quantization import gguf as layer

        gen = torch.Generator(device="cuda").manual_seed(23)
        qtype, k, n = 10, 512, 200
        w = packed_rows(qtype, (n,), k, gen)
        rb = w.shape[1]
        self.assertEqual(rb % 4, 0)
        x = torch.randn(20, k, generator=gen, device="cuda").bfloat16()
        for offset, served in ((2, False), (4, True)):
            buf = torch.zeros(n * rb + 8, dtype=torch.uint8, device="cuda")
            view = buf[offset : offset + n * rb].view(n, rb)
            view.copy_(w)
            self.assertEqual(gguf_mmq_matmul_serves(x, view, qtype), served)
            route = layer.native_dense_route(x, view, qtype)
            self.assertEqual(route, "mmq" if served else None, f"offset={offset}")

    @torch.inference_mode()
    @mock.patch.object(gguf_dequantize, "_USED", set())
    @mock.patch.object(gguf_dequantize, "_RETIRED", [])
    @mock.patch.dict(gguf_dequantize._SCRATCH, clear=True)
    def test_dense_row_limit(self):
        """Past a classic type's rows on the batched kernel a dense layer dequantises the
        matrix and multiplies in the activations' dtype: the same bits as that product, at
        the type's default and at SGLANG_GGUF_NATIVE_DENSE_MMQ_MAX_ROWS, when the shared
        scratch holds the matrix; the batched kernel's bits when it does not."""
        from sglang.kernels.ops.moe.gguf_moe_mmq import gguf_mmq_matmul
        from sglang.srt.layers.quantization import gguf as layer

        gen = torch.Generator(device="cuda").manual_seed(21)
        k, n = 512, 200
        table = layer._CLASSIC_DENSE_MMQ_DEFAULT_MAX_ROWS
        self.assertTrue(set(table) <= set(TYPES + (22,)))
        for qtype in TYPES + (22,):
            w = packed_rows(qtype, (n,), k, gen)
            x = torch.randn(24, k, generator=gen, device="cuda").bfloat16()
            whole = x @ gguf_dequantize.gguf_dequantize(w, qtype, x.dtype).T
            default = table.get(qtype)
            self.assertEqual(
                layer.classic_dense_mmq_max_rows(qtype),
                (
                    envs.SGLANG_GGUF_NATIVE_DENSE_MMQ_MAX_ROWS.default
                    if default is None
                    else default
                ),
            )
            if default is not None:
                self.assertGreaterEqual(default, 128, f"type={qtype}")
            with envs.SGLANG_GGUF_NATIVE_DENSE_MMQ_MAX_ROWS.override(16):
                self.assertEqual(layer.classic_dense_mmq_max_rows(qtype), 16)
                self.assertEqual(layer.native_dense_route(x[:16], w, qtype), "mmq")
                gguf_dequantize._SCRATCH.clear()
                # no scratch that holds the matrix: the batched kernel past the limit
                self.assertEqual(layer.native_dense_route(x[:17], w, qtype), "mmq")
                self.assertTrue(
                    torch.equal(
                        layer.fused_mul_mat_gguf(x, w, qtype),
                        gguf_mmq_matmul(x, w, qtype),
                    ),
                    f"type={qtype}",
                )
                gguf_dequantize.gguf_dequantize_reserve(w.device, x.dtype, n, k)
                self.assertEqual(layer.native_dense_route(x[:17], w, qtype), "dequant")
                self.assertTrue(
                    torch.equal(
                        layer.fused_mul_mat_gguf(x[:16], w, qtype),
                        gguf_mmq_matmul(x[:16], w, qtype),
                    ),
                    f"type={qtype}",
                )
                self.assertTrue(
                    torch.equal(layer.fused_mul_mat_gguf(x, w, qtype), whole),
                    f"type={qtype}",
                )
                # the rows below the batched kernel's first keep the vector kernel
                self.assertIsNone(layer.native_dense_route(x[:1], w, qtype))
                with envs.SGLANG_GGUF_CLASSIC_MMQ.override("legacy"):
                    self.assertIsNone(layer.native_dense_route(x, w, qtype))
            # 0: the batched kernel off, the earlier kernels at every row count (not
            # a dequantise of the whole matrix)
            with envs.SGLANG_GGUF_NATIVE_DENSE_MMQ_MAX_ROWS.override(0):
                with envs.SGLANG_GGUF_CLASSIC_MMQ.override("legacy"):
                    earlier = layer.fused_mul_mat_gguf(x, w, qtype)
                for rows in (1, 3, 24):
                    self.assertIsNone(layer.native_dense_route(x[:rows], w, qtype))
                self.assertTrue(
                    torch.equal(layer.fused_mul_mat_gguf(x, w, qtype), earlier),
                    f"type={qtype}",
                )
            self.assertEqual(layer.native_dense_route(x, w, qtype), "mmq")

    @torch.inference_mode()
    def test_merged_layer_one_call(self):
        """A merged GGUF layer (QKV, gate and up) whose shards share a classic type runs one
        call over the padded matrix: the per-shard calls' bits below the first batched row
        with one warp a weight row and, with one CTA a tile, on the batched kernel; their
        values with several warps a row and when the batched kernel's work is cut into ranges.
        With the earlier kernels chosen at load, and for shards of two types, the layer keeps
        one call a shard."""
        from torch import nn

        from sglang.srt.layers.quantization import gguf as layer

        gen = torch.Generator(device="cuda").manual_seed(20)
        sizes = (384, 128, 128)

        def merged(shards, types):
            lin = nn.Module()
            lin.quant_method = layer.GGUFLinearMethod(layer.GGUFConfig())
            q = nn.Parameter(
                torch.empty(0, dtype=torch.uint8, device="cuda"), requires_grad=False
            )
            q.data_container = [w for w in shards]
            q.shard_id = list(range(len(shards)))
            q.shard_id_map = {i: i for i in range(len(shards))}
            lin.qweight = q
            qt = nn.Parameter(
                torch.zeros(len(shards), dtype=torch.uint8), requires_grad=False
            )
            qt.weight_type = types[0]
            qt.shard_weight_type = dict(enumerate(types))
            lin.qweight_type = qt
            lin.quant_method.process_weights_after_loading(lin)
            return lin

        def per_shard(x, shards, qtype):
            return torch.cat(
                [layer.fused_mul_mat_gguf(x, w, qtype) for w in shards], dim=1
            )

        for qtype in (2, 12, 14, 23, 29):  # Q4_0, Q4_K, Q6_K, IQ4_XS, IQ1_M
            shards = [packed_rows(qtype, (n,), HIDDEN, gen) for n in sizes]
            lin = merged(shards, [qtype] * len(sizes))
            self.assertEqual(lin.gguf_merged_type, qtype)
            for tokens in (1, 2, 100):
                x = torch.randn(tokens, HIDDEN, generator=gen, device="cuda").bfloat16()
                y = lin.quant_method.apply(lin, x)
                per = per_shard(x, shards, qtype)
                self.assertLessEqual(nmse(y, per), 1e-6, f"type={qtype} T={tokens}")
                if tokens < layer._CLASSIC_DENSE_MMQ_MIN_ROWS.get(qtype, 2):
                    # the dense vector kernel: its launch shape depends on the matrix,
                    # so do its bits with several warps a weight row; with one, not
                    switch = envs.SGLANG_GGUF_VEC_ROW_WARPS.override(1)
                else:
                    # the batched kernel: with plain tiling its bits do not depend on
                    # the matrix
                    switch = envs.SGLANG_GGUF_DENSE_MMQ_STREAM_K.override(False)
                with switch:
                    y = lin.quant_method.apply(lin, x)
                    per = per_shard(x, shards, qtype)
                self.assertTrue(torch.equal(y, per), f"type={qtype} T={tokens}")
            with envs.SGLANG_GGUF_CLASSIC_MMQ.override("legacy"):
                self.assertIsNone(merged(shards, [qtype] * len(sizes)).gguf_merged_type)
        shards = [
            packed_rows(12, (256,), HIDDEN, gen),
            packed_rows(14, (128,), HIDDEN, gen),
        ]
        lin = merged(shards, [12, 14])
        self.assertIsNone(lin.gguf_merged_type)
        x = torch.randn(9, HIDDEN, generator=gen, device="cuda").bfloat16()
        per = torch.cat(
            [layer.fused_mul_mat_gguf(x, w, t) for w, t in zip(shards, (12, 14))], dim=1
        )
        self.assertTrue(torch.equal(lin.quant_method.apply(lin, x), per))

    def test_dequantise_formats_match_the_prebuilt_kernel(self):
        """The JIT dequantiser's formats of the classic types write the prebuilt kernel's
        (ggml_dequantize) bits into the buffer they are given, in fp32, fp16 and bf16, on a
        16-byte address (its vector stores) and off it: valid rows and rows of random bytes
        (NaN where a random half scale is one). IQ3_S's format reads the grid table the
        prebuilt library shares, so it is compared only when that library is built from
        this tree (SGLANG_TEST_GGUF_AOT_IQ3_S=1)."""
        from sgl_kernel.quantization import ggml_dequantize

        gen = torch.Generator(device="cuda").manual_seed(22)
        types = sorted(gguf_dequantize.GGUF_DEQUANTIZE_CLASSIC_TYPES)
        self.assertEqual(set(types), set(TYPES) | {22})
        if not os.environ.get("SGLANG_TEST_GGUF_AOT_IQ3_S"):
            types.remove(int(gguf.GGMLQuantizationType.IQ3_S))
        n, k = 37, 1024
        for qtype in types:
            _, block, block_bytes, _ = gguf_dequantize.GGUF_DEQUANTIZE_CLASSIC_TYPES[
                qtype
            ]
            self.assertEqual(gguf.GGML_QUANT_SIZES[qtype], (block, block_bytes))
            valid = packed_rows(qtype, (n,), k, gen)
            raw = torch.randint(
                0, 256, valid.shape, dtype=torch.uint8, device="cuda", generator=gen
            )
            for w, label in ((valid, "valid"), (raw, "random")):
                for dtype, at in itertools.product(
                    (torch.float32, torch.float16, torch.bfloat16), (32, 1)
                ):
                    want = ggml_dequantize(w, qtype, n, k, dtype)
                    buf = torch.full((n * k + 64,), 7.0, dtype=dtype, device="cuda")
                    out = buf[at : at + n * k].view(n, k)
                    got = gguf_dequantize.gguf_dequantize(w, qtype, dtype, out=out)
                    self.assertEqual(got.data_ptr(), out.data_ptr())
                    tag = f"type={qtype} {label} {dtype} at {at}"
                    nan = want.isnan()
                    self.assertTrue(torch.equal(nan, got.isnan()), tag)
                    bits = torch.int32 if dtype == torch.float32 else torch.int16
                    self.assertTrue(
                        torch.equal(want.view(bits)[~nan], got.view(bits)[~nan]), tag
                    )
                    self.assertTrue(
                        bool((buf[:at] == 7).all() and (buf[at + n * k :] == 7).all())
                    )

    @torch.inference_mode()
    @mock.patch.object(gguf_dequantize, "_USED", set())
    @mock.patch.object(gguf_dequantize, "_RETIRED", [])
    @mock.patch.dict(gguf_dequantize._SCRATCH, clear=True)
    def test_dense_dequant_scratch_reserved_at_load(self):
        """A linear layer of a classic type with a limit on the batched kernel sizes the
        shared scratch for its whole matrix at load; a smaller layer's buffer, outgrown
        before any call, is freed. Past the limit a call dequantises into it: the bits of
        dequantise-then-multiply, the scratch unchanged, and captured in a CUDA graph it
        allocates the output only, not the dense matrix; a buffer a call has used is kept
        when outgrown, and the graph still replays into it. Nothing is reserved when the
        route is not used: the earlier kernels, no limit (at the defaults every type
        but Q2_K), a limit of 0, an embedding table, a matrix larger than
        SGLANG_GGUF_DEQUANT_SCRATCH_MB (which keeps the batched kernel past the limit)."""
        from torch import nn

        from sglang.kernels.ops.moe.gguf_moe_mmq import gguf_mmq_matmul
        from sglang.srt.layers.quantization import gguf as layer

        gen = torch.Generator(device="cuda").manual_seed(23)
        k, sizes = 4096, (3072, 1024)
        rows = sum(sizes)
        dense = rows * k * 2  # bf16

        def build(shards, qtype, method=layer.GGUFLinearMethod):
            lin = nn.Module()
            lin.quant_method = method(layer.GGUFConfig())
            lin.quant_method.params_dtype = torch.bfloat16
            q = nn.Parameter(
                torch.empty(0, dtype=torch.uint8, device="cuda"), requires_grad=False
            )
            q.data_container = list(shards)
            q.shard_id = list(range(len(shards)))
            q.shard_id_map = {i: i for i in range(len(shards))}
            lin.qweight = q
            qt = nn.Parameter(
                torch.zeros(len(shards), dtype=torch.uint8), requires_grad=False
            )
            qt.weight_type = qtype
            qt.shard_weight_type = {i: qtype for i in range(len(shards))}
            lin.qweight_type = qt
            lin.quant_method.process_weights_after_loading(lin)
            return lin

        def reserved():
            return gguf_dequantize.gguf_dequantize_scratch_bytes()

        def forget():
            gguf_dequantize._SCRATCH.clear()
            gguf_dequantize._RETIRED.clear()
            gguf_dequantize._USED.clear()

        for qtype in (2, 12, 14, 20):  # Q4_0, Q4_K, Q6_K, IQ4_NL
            shards = [packed_rows(qtype, (r,), k, gen) for r in sizes]
            x = torch.randn(40, k, generator=gen, device="cuda").bfloat16()
            tag = f"type={qtype}"
            with envs.SGLANG_GGUF_NATIVE_DENSE_MMQ_MAX_ROWS.override(16):
                forget()
                build([shards[1]] * 2, qtype)
                self.assertEqual(reserved(), 2 * sizes[1] * k * 2, tag)
                lin = build(shards, qtype)
                self.assertEqual(lin.gguf_merged_type, qtype)
                self.assertEqual(reserved(), dense, tag)
                w = lin.qweight
                self.assertEqual(layer.native_dense_route(x, w, qtype), "dequant", tag)
                deq = layer.dequantize_gguf_weight(w, qtype, x.dtype)
                want = x @ deq.T
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    y = lin.quant_method.apply(lin, x)
                torch.cuda.current_stream().wait_stream(s)
                self.assertTrue(torch.equal(y, want), tag)
                self.assertEqual(reserved(), dense, tag)

                def capture(fn):
                    g = torch.cuda.CUDAGraph()
                    torch.cuda.synchronize()
                    base = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    with torch.cuda.graph(g, stream=s):
                        out = fn()
                    torch.cuda.synchronize()
                    return g, out, torch.cuda.max_memory_allocated() - base

                # Since torch 2.15 each captured matmul takes a cuBLAS workspace from
                # the graph's pool for the call: a plain matmul of the same shape
                # gives the toolchain's share of the peak.
                plain = capture(lambda: x @ deq.T)[2]
                g, yg, grown = capture(lambda: lin.quant_method.apply(lin, x))
                self.assertLess(
                    grown - plain,
                    dense // 4,
                    f"{tag}: {grown} bytes in the capture, {plain} for a plain matmul",
                )
                yg.zero_()
                g.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(yg, want), tag)
                self.assertEqual(reserved(), dense, tag)
                # used by a call: kept when outgrown, the graph replays into it
                gguf_dequantize.gguf_dequantize_reserve(
                    w.device, torch.bfloat16, 2 * rows, k
                )
                self.assertEqual(reserved(), 3 * dense, tag)
                yg.zero_()
                g.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(yg, want), tag)
                del g
                # the routes that reserve nothing
                forget()
                with envs.SGLANG_GGUF_CLASSIC_MMQ.override("legacy"):
                    build(shards, qtype)
                self.assertEqual(reserved(), 0, f"{tag} legacy")
                build(shards, qtype, layer.GGUFEmbeddingMethod)
                self.assertEqual(reserved(), 0, f"{tag} embedding")
                with envs.SGLANG_GGUF_DEQUANT_SCRATCH_MB.override(dense // 2**21):
                    lin = build(shards, qtype)
                    self.assertEqual(reserved(), 0, f"{tag} larger than the cap")
                    self.assertEqual(
                        layer.native_dense_route(x, lin.qweight, qtype), "mmq"
                    )
                    self.assertTrue(
                        torch.equal(
                            lin.quant_method.apply(lin, x),
                            gguf_mmq_matmul(x, lin.qweight, qtype),
                        ),
                        tag,
                    )
            with envs.SGLANG_GGUF_NATIVE_DENSE_MMQ_MAX_ROWS.override(0):
                build(shards, qtype)
                self.assertEqual(reserved(), 0, f"{tag} limit 0")
        # at the defaults only a type with a limit of its own reserves: Q2_K; Q4_0,
        # Q4_K, Q6_K, IQ4_NL and IQ4_XS keep the batched kernel at every batch
        for qtype in (2, 12, 14, 20, 23):
            forget()
            build([packed_rows(qtype, (r,), k, gen) for r in sizes], qtype)
            self.assertEqual(reserved(), 0, f"type={qtype} at its default")
        forget()
        build([packed_rows(10, (r,), k, gen) for r in sizes], 10)
        self.assertEqual(reserved(), dense, "Q2_K at its default")


if __name__ == "__main__":
    unittest.main()
