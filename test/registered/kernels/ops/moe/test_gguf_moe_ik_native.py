"""Matmul kernels of ik_llama.cpp's IQ3_KS (156), IQ2_KL (157), IQ2_K (137) and its trellis
types IQ2_KT (153), IQ3_KT (154) and IQ1_KT (158): the GGUF MoE vector kernel and the GGUF
MoE MMQ kernel against dequantise-then-multiply. Also IQ4_KS (144) and IQ2_KS (145), whose
kernels first served a hot/cold cold tier only, the fourth trellis type IQ4_KT (155), IQ5_KS
(152) and IQ4_KSS (146).

The reference weights are what the GPU dequantise kernel writes for the same packed
rows (``gguf_dequantize``, fp32 bit-identical to ik_llama.cpp's CPU dequantisation,
test_gguf_dequantize.py), so a kernel that decodes a block differently fails here.

* On inputs whose products and sums are exact in fp32 (scales that are powers of
  two, activations that are whole steps of their Q8_1 scale) a kernel's output must
  be the exact result bit for bit, in fp32 and in bf16, whatever its summation
  order: every code, sub-block scale and table half of random packed rows.
* On real-valued inputs the fp32 build must equal the float64 product of the
  dequantised weights and the activations as the kernels round them (Q8_1: 8 bits
  a 32 values) up to float rounding, and the bf16 build must stay within the
  activation rounding's error of dequantise-then-multiply as the GGUF model path
  runs it (bf16 weights, dense matmul).
* The rows are the edge ones: 1, 6, 18, 54 and 2048 rows of input, a width of one
  block (256), the widths of a DeepSeek-V4 hot/cold cold tier (5120 and 2304), one
  output row and an output height off the MMQ tile (200).
* The dense form of the vector kernel, the GGUF layer's dispatch with its switch,
  the cold tier's kernels against its dequantise path, CUDA-graph replay and the
  host checks.
* The batched MMQ kernel of a dense layer (one packed matrix, consecutive rows) runs
  every case above as a third kernel, on the rows routed to each expert, and its own
  case: the bits of the MoE MMQ kernel at every build with plain tiling, on row counts
  on and off them, and stream-k at several range counts within the rounding of the
  few fp32 additions that join a cut tile.

``SGLANG_TEST_GGUF_IK_FIXTURES`` may name a directory of experts written by ik's
quantiser (``ik_<type>_E8.pt``, as test_gguf_moe_mmq.py) and their source values
(``ik_src_E8.pt``: fp32 w13 / w2 of the first two experts): the real-tensor cases
and the zero-sign offset on a source with many exact zeros, and, when the directory
has ``ik_154_repaired_E8.pt`` (the IQ3_KT experts after tools/zero-sign-repair), that
the repaired signs are read by the kernels as by the dequantiser. Without it the
offset is checked on a random source quantised through ``IK_LIBGGML`` when that is set.

The wider K family, IQ3_K (138), IQ4_K (139), IQ5_K (140) and IQ6_K (141), runs the same
cases. IQ6_K is the one type whose reference is not the dequantise kernel's output: ik's
dequantize_row_iq6_k (and that kernel) evaluates a cubic of the 6-bit code in fp32, its
matmul kernels multiply the cubic rounded to an int8. ``kernel_weights`` decodes IQ6_K
rows with that table; ``test_iq6_k_values_are_the_rounded_cubic`` holds the same decode
with the cubic equal to the dequantise kernel bit for bit and the table equal to the
rounded cubic, so the two paths differ by that rounding and by nothing else.

The scalar types Q6_0 (133) and Q8_KV (151) run the same cases too: a Q6_0 row is blocks of
32 values with a half scale each (eight of them a 256 values), a Q8_KV row one float scale,
4 bytes no kernel reads and an int8 a value, every byte value of it included.

The row-group format IQ1_S_R4 (219) runs them as well, on the rows the loader regroups (one
row after the other: a half scale, then 6-byte blocks of 32 values). Its kernels serve the
GGUF model path only: it has no cold tier case.
IQ1_M_R4 (229) is the second such format: 7-byte blocks, a 4-bit scale a 16 values.
Q8_K_R8 (399) the third: blocks of 256 values, a half scale and an int8 a value.
Two more are stored sixteen rows together and regrouped the same way: Q8_K_R16 (397), a float
scale and an unsigned code a value (the weight is the scale times the code minus 128), and
IQ3_KS_R16 (346), IQ3_KS's blocks behind a float row scale.
The ternary types IQ2_BN (135) and IQ1_BN (134), a row scale times -1, 0 or 1 in blocks of 64
values (two bits a value, or five base-3 digits a byte), run them in the GGUF model path too,
and so do Q2_0 (42) and PQ2_0 (142): two bits a value and a half scale in front of every block
of 64 or 128.
"""

import math
import os
import unittest

import numpy as np
import torch

from sglang.kernels.jit.utils import parallel_compile
from sglang.kernels.ops.moe.gguf_moe_mmq import (
    GGUF_MMQ_DENSE_TILES,
    GGUF_MOE_MMQ_TYPES,
    _jit_gguf_mmq_dense_module,
    _jit_gguf_moe_mmq_module,
    gguf_mmq_matmul,
    gguf_mmq_matmul_plan,
    gguf_mmq_matmul_serves,
    gguf_moe_mmq,
    gguf_moe_mmq_block_size,
)
from sglang.kernels.ops.moe.gguf_moe_vec import (
    GGUF_MOE_VEC_IK_TYPES,
    _jit_gguf_moe_vec_module,
    gguf_a8_vec_matmul,
    gguf_a8_vec_matmul_serves,
    gguf_moe_a8_vec,
    gguf_moe_vec_whole_rows,
)
from sglang.kernels.ops.quantization.gguf_dequantize import (
    _jit_gguf_dequantize_module,
    gguf_dequantize,
    gguf_dequantize_matmul,
)
from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)
from sglang.srt.model_loader.gguf_ik import types as T
from sglang.srt.model_loader.gguf_ik.rowgroups import split_row_groups
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.ggml_quant_reference_tq import gyro_int8_weights
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=600, stage="nightly", runner_config="1-gpu-large")

# IQ3_KS, IQ2_KL, IQ2_K, then the trellis types IQ2_KT, IQ3_KT, IQ1_KT
TYPES = (156, 157, 137, 153, 154, 158)
# IQ4_KS and IQ2_KS, then IQ4_KT, IQ5_KS and IQ4_KSS
TYPES += (144, 145, 155, 152, 146)
HIDDEN, INTER = 5120, 2304
# and the wider K family IQ3_K, IQ4_K, IQ5_K, IQ6_K: a block carries its own half scale, as
# IQ2_K's. Their values times their sub-block scales are larger than IQ2_K's: the exact case
# keeps this share of the 32-value runs of activations (as EXACT_ACTIVE does for IQ2_KT).
K_FAMILY = (138, 139, 140, 141)
K_EXACT_ACTIVE = {139: 0.5, 140: 0.5, 141: 0.0625}
TYPES += K_FAMILY
IQ6_K = 141
# and the scalar types Q6_0 and Q8_KV: codes of at most 32 and 128 times one scale
SCALAR = (133, 151)
TYPES += SCALAR
# and the row-group format IQ1_S_R4, as the rows the loader regroups. A value is 8 g + 1 or
# 8 g - 1 eighths (g in -1, 0, 1) times a block scale of at most 15: the exact case's row scale
# is 8 units, so that every value is a whole number of them. No cold tier of this type.
GGUF_ONLY = (219, 229, 399)  # IQ1_S_R4, IQ1_M_R4, Q8_K_R8
# and the ternary types IQ2_BN and IQ1_BN. A weight is its row scale times -1, 0 or 1, so the
# random rows take scales of the size of a weight: with the scales of the other types the layer
# case's intermediate activations fall below what a Q8_1 block's half scale can carry.
TERNARY = (135, 134, 42, 142)  # and Q2_0, PQ2_0: a half scale a block, no row header
GGUF_ONLY += TERNARY
R16 = (397, 346)  # Q8_K_R16, IQ3_KS_R16
GGUF_ONLY += R16
EXACT_EIGHTHS = (219, 229)
# and the Gyro trellis types TQK6, TQK7, TQ2_T, TQP5, TQP6 and TQP7. Their kernels read ik's int8
# copy of the codebook of halves the dequantiser reads, with one scale for the whole table that
# is no power of two: no input makes their products exact (test_gguf_moe_tq.py has their values).
GYRO = (162, 163, 164, 165, 166, 167)
GGUF_ONLY += GYRO
TYPES += GGUF_ONLY
TOKENS = (1, 6, 18, 54, 2048)
# (K, N): one block and one row, one block and a height off the 128-row MMQ tile,
# the two projections of a DeepSeek-V4 cold expert
SHAPES = ((256, 1), (256, 200), (HIDDEN, 2 * INTER), (INTER, HIDDEN))
EXPERTS, TOP_K = 4, 3
# MXFP4 and NVFP4_KS have a test of their own (test_gguf_fp4_kernels.py)
FP4 = (39, 168)
NMSE_BOUND = 5e-4  # the activation rounding (ik test-backend-ops MUL_MAT_ID)
MAX_ERR_BOUND = 2e-2  # x max|ref|
FLOAT_BOUND = 1e-6  # x sum of |terms|: fp32 rounding of the scales, products and sums
FIXTURES = os.environ.get("SGLANG_TEST_GGUF_IK_FIXTURES")
EXACT_WEIGHT_SCALE, EXACT_ACT_SCALE = 2.0**-10, 2.0**-6
# IQ1_KT and IQ2_KT multiply their values (up to 126) by a scale of up to 127: the exact case
# keeps a quarter of the 32-value runs of activations, so that the sums stay below 2**24 units.
EXACT_ACTIVE = {153: 0.25, 158: 0.25}
# IQ4_KS, IQ5_KS and IQ4_KSS multiply values of up to 127 by a scale of up to 127 (a sixteenth
# of the runs), IQ4_KT values of up to 126 by a scale of up to 64.
EXACT_ACTIVE.update({144: 0.0625, 152: 0.0625, 146: 0.0625, 155: 0.25})


def _row_scale_for(product: float, factor: float) -> float:
    """A float d with fl32(d * factor) == product (IQ3_KT multiplies its row scale by 1.01)."""
    target, f = np.float32(product), np.float32(factor)
    d = np.float32(target / f)
    for cand in (d, np.nextafter(d, np.float32(0)), np.nextafter(d, np.float32(1))):
        if np.float32(cand * f) == target:
            return float(cand)
    raise AssertionError(f"no fp32 d with d * {factor} == {product}")


def row_bytes(qtype, k):
    meta, block, _ = GGUF_MOE_VEC_IK_TYPES[qtype]
    return meta + k // 256 * block


def packed_rows(qtype, shape, k, gen, exact=False):
    """Random valid packed rows uint8 [*shape, row_bytes]: random bytes (every code,
    sub-block scale and table bit occurs) with a finite scale in each scale field (a
    half, or the float of a trellis row), of random size and sign, or with ``exact``
    the one that makes every sub-block scale a whole multiple of 2**-10."""
    rb = row_bytes(qtype, k)
    meta = GGUF_MOE_VEC_IK_TYPES[qtype][0]
    packed = torch.randint(
        0, 256, (*shape, rb), dtype=torch.uint8, device="cuda", generator=gen
    )
    flat = packed.view(-1, rb)
    n = flat.shape[0]
    blocks = k // T.by_id(qtype).blck_size  # of 256 values; Q6_0: of 32, a scale each
    in_block = meta == 0  # the K family: the scale is the first field of every block
    count = n * blocks if in_block else n
    if exact:
        scale = EXACT_WEIGHT_SCALE * (8 if qtype in EXACT_EIGHTHS else 1)
        if qtype == 154:  # the kernels multiply the row scale by 1.01 first
            scale = _row_scale_for(EXACT_WEIGHT_SCALE, 1.01)
        d = torch.full((count,), scale, device="cuda")
    else:
        # a value of these rows times its scale reaches 16,000: smaller row scales there
        lo, hi = (1e-5, 1e-4) if meta == 4 else (1e-4, 1e-3)
        if qtype in TERNARY + GYRO:
            lo, hi = 1e-2, 1e-1
        u = torch.rand(count, generator=gen, device="cuda")
        d = torch.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
        d = d * (
            1 - 2 * (torch.rand(count, generator=gen, device="cuda") < 0.5).float()
        )
    if qtype == 397:  # a float at the start of every block
        blk = flat.view(n, blocks, rb // blocks)
        blk[..., 0:4] = d.float().view(torch.uint8).view(n, blocks, 4)
        return packed
    if meta >= 4:  # a trellis, IQ4_KS, IQ5_KS, IQ4_KSS or Q8_KV row: one float
        flat[:, 0:4] = d.float().view(torch.uint8).view(n, 4)
        return packed
    half = d.to(torch.float16).view(torch.uint8)
    if in_block:
        flat.view(n, blocks, rb // blocks)[..., 0:2] = half.view(n, blocks, 2)
    else:  # the row header
        flat[:, 0:2] = half.view(n, 2)
    return packed


def dequant(w, qtype, dtype=torch.float32):
    """The dequantise kernel's weights for packed rows [..., N, row_bytes]."""
    rows = w.reshape(-1, w.shape[-1]).contiguous()
    return gguf_dequantize(rows, qtype, dtype).view(*w.shape[:-1], -1)


def _iq6k_tables():
    """The 128 values of IQ6_K, fp32: as ik's dequantize_row_iq6_k computes them (the
    cubic A + q (B + q (-C + q D)) of the code q, each multiply-add rounded once, plus
    1 in the shifted half) and as its matmul kernels read them (iq6nl_values, int8)."""
    f = lambda a, b, c: np.float32(a * b + c).astype(np.float64)  # one fp32 fma
    q = np.arange(64, dtype=np.float64)
    a, b, c, d = (
        np.float64(np.float32(v)) for v in (-127.0, 6.2568, 0.11218, 0.0011972)
    )
    poly = f(q, f(q, f(q, d, -c), b), a)
    cubic = np.concatenate([poly, np.float32(poly + 1.0)]).astype(np.float32)
    table = np.rint(cubic)
    return torch.from_numpy(cubic).cuda(), torch.from_numpy(table).cuda()


def iq6k_decode(w, values):
    """IQ6_K rows [..., N, row_bytes] -> fp32 [..., N, K] with the 128 ``values``:
    (half d x int8 scale of the 16 values) x values[6-bit code + 64 x table bit]."""
    rows = w.reshape(-1, w.shape[-1])
    n, blocks = rows.shape[0], rows.shape[1] // 212
    b = rows.view(n, blocks, 212)
    d = b[..., 0:2].contiguous().view(torch.float16).float()
    extra = b[..., 2].int() | (b[..., 3].int() << 8)
    scales = b[..., 4:20].contiguous().view(torch.int8).float()
    qs = b[..., 20:148].int().view(n, blocks, 4, 2, 16)
    qh = b[..., 148:212].int().view(n, blocks, 2, 2, 16)
    quarter = torch.arange(4, device=w.device)
    out = torch.empty(n, blocks, 4, 4, 16, device=w.device)
    for i64 in range(4):  # 64 values: 32 bytes of qs, 4 bits a byte of qh
        hb = qh[:, :, i64 >> 1] >> (4 * (i64 & 1))
        lo = (qs[:, :, i64] & 0x0F) | ((hb & 3) << 4)
        hi = (qs[:, :, i64] >> 4) | ((hb & 0x0C) << 2)
        code = torch.cat([lo, hi], dim=2)  # the four 16-value quarters
        shifted = (extra[..., None] >> (4 * i64 + quarter)) & 1
        dl = d * scales[:, :, 4 * i64 : 4 * i64 + 4]
        out[:, :, i64] = dl[..., None] * values[code + 64 * shifted[..., None]]
    return out.view(*w.shape[:-1], blocks * 256)


def kernel_weights(w, qtype, dtype=torch.float32):
    """The weights the matmul kernels multiply: the dequantise kernel's, except for
    IQ6_K and the Gyro types, whose kernels read ik's int8 tables."""
    if qtype in GYRO:
        return gyro_int8_weights(w, qtype).to(dtype)
    if qtype != IQ6_K:
        return dequant(w, qtype, dtype)
    return iq6k_decode(w, _iq6k_tables()[1]).to(dtype)


def q8_1(x):
    """The activations as the kernels round them (quantize_q8_1.cuh and
    quantize_mmq.cuh): a 32 values d = amax / 127 in fp32, q = roundf(x / d), and
    the products use half(d). float64 [T, K]."""
    t, k = x.shape
    xf = x.float().view(t, k // 32, 32)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    # a tensor divisor: torch multiplies by the reciprocal of a Python scalar, which
    # is not the kernel's fp32 division to the last bit (it moves a tie of x / d)
    d = amax / torch.full_like(amax, 127.0)
    ratio = (xf / d).double()
    q = torch.sign(ratio) * torch.floor(ratio.abs() + 0.5)
    q = torch.where(amax > 0, q, torch.zeros_like(q))
    return (q * d.to(torch.float16).double()).view(t, k)


def exact_activations(tokens, k, gen, active=1.0):
    """fp32 [tokens, K], whole steps of 2**-6: one value of +-127 steps a 32 values
    (their Q8_1 scale is then exactly 2**-6) and the rest in -1, 0, 1; with
    ``active`` below 1 only that share of the runs of 32, the others all zero."""
    q = torch.randint(-1, 2, (tokens, k // 32, 32), generator=gen, device="cuda")
    pos = torch.randint(0, 32, (tokens, k // 32, 1), generator=gen, device="cuda")
    sign = 1 - 2 * torch.randint(0, 2, pos.shape, generator=gen, device="cuda")
    q.scatter_(2, pos, 127 * sign)
    if active < 1.0:
        q = q * (torch.rand(pos.shape, generator=gen, device="cuda") < active)
    return (q.float() * EXACT_ACT_SCALE).view(tokens, k)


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


def vec(x, w, ids, qtype, top_k):
    return gguf_moe_a8_vec(x, w, ids, top_k, qtype, w.shape[1], x.shape[0])


def mmq(x, w, ids, qtype, top_k):
    block = gguf_moe_mmq_block_size(qtype)
    sorted_ids, expert_ids, post_padded = moe_align_block_size(
        ids, block, w.shape[0], pad_expert_ids=True
    )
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


def dense(x, w, ids, qtype, top_k):
    """The batched kernel of a dense layer on the routes of each expert: its packed
    matrix times the rows routed to it, the other routes zero."""
    flat = ids.reshape(-1)
    out = torch.zeros(flat.numel(), w.shape[1], dtype=x.dtype, device=x.device)
    for e in flat[flat >= 0].unique().tolist():
        r = (flat == e).nonzero().squeeze(1)
        out[r] = gguf_mmq_matmul(x[r // top_k], w[e], qtype)
    return out


KERNELS = (("vec", vec), ("mmq", mmq), ("dense", dense))


def nmse(y, ref):
    y, ref = y.double(), ref.double()
    return float(((y - ref) ** 2).sum() / (ref**2).sum().clamp_min(1e-300))


class TestGgufMoeIkNative(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        builders = []
        for qtype in TYPES:
            for dtype in (torch.float32, torch.bfloat16):
                builders.append(lambda t=qtype, d=dtype: _jit_gguf_moe_vec_module(d, t))
                builders.append(
                    lambda t=qtype, d=dtype: _jit_gguf_moe_mmq_module(
                        d, t, gguf_moe_mmq_block_size(t)
                    )
                )
                builders.append(
                    lambda t=qtype, d=dtype: _jit_gguf_dequantize_module(d, t)
                )
                for tile in GGUF_MMQ_DENSE_TILES:
                    builders.append(
                        lambda t=qtype, d=dtype, m=tile: _jit_gguf_mmq_dense_module(
                            d, t, m
                        )
                    )
        parallel_compile(builders, max_workers=8)

    def test_tables_agree(self):
        """One layout a type in the vector op, the MMQ op, the loader and the cold tier."""
        from sglang.srt.model_loader.hotcold_manifest import COLD_GGML_TYPES

        # the nibble trellis types have a test of their own (test_gguf_nt_kernels.py)
        nt = {171, 172}
        self.assertEqual(set(TYPES + FP4) | nt, set(T.GGUF_NATIVE_IDS))
        self.assertEqual(set(GGUF_ONLY + FP4), set(T.GGUF_ONLY_NATIVE_IDS))
        for qtype in TYPES:
            meta, block, _ = GGUF_MOE_VEC_IK_TYPES[qtype]
            self.assertEqual(GGUF_MOE_MMQ_TYPES[qtype], (meta, block))
            # every type but the ones of the GGUF model path only is a cold type too
            self.assertEqual(qtype in COLD_GGML_TYPES, qtype not in GGUF_ONLY)
            if qtype not in GGUF_ONLY:
                self.assertEqual(COLD_GGML_TYPES[qtype], (meta, block))
            t = T.by_id(qtype)
            # the tables' block is 256 values: one K block, or eight blocks of 32
            per256 = t.type_size * (256 // t.blck_size)
            if qtype == 346:  # 12.75 bytes a 32 values: ik's type_size rounds up
                per256 = T.row_size(t, 512) - T.row_size(t, 256)
            self.assertEqual((t.row_meta, per256, 256 % t.blck_size), (meta, block, 0))
            self.assertEqual(row_bytes(qtype, HIDDEN), T.row_size(t, HIDDEN))

    @torch.inference_mode()
    def test_bit_identical_on_exact_inputs(self):
        """Both kernels give the exact result, bit for bit, in fp32 and bf16."""
        gen = torch.Generator(device="cuda").manual_seed(156)
        unit = EXACT_WEIGHT_SCALE * EXACT_ACT_SCALE
        for qtype in (t for t in TYPES if t not in GYRO):
            checked = exact = 0
            for k, n in SHAPES:
                w = packed_rows(qtype, (EXPERTS, n), k, gen, exact=True)
                weights = kernel_weights(w, qtype)
                active = EXACT_ACTIVE.get(qtype, K_EXACT_ACTIVE.get(qtype, 1.0))
                for tokens in TOKENS:
                    x = exact_activations(tokens, k, gen, active)
                    self.assertTrue(torch.equal(q8_1(x), x.double()))
                    ids = routes(tokens, EXPERTS, TOP_K, gen)
                    ref = reference(x, weights, ids, TOP_K)
                    # every partial sum of every order is a whole number of units
                    # below 2**24: exact in fp32
                    bound = reference(x.abs(), weights.abs(), ids, TOP_K) / unit
                    ok = bound < 2**24
                    self.assertGreater(float(ok.double().mean()), 0.99)
                    for dtype in (torch.float32, torch.bfloat16):
                        expect = ref.to(dtype)
                        for name, fn in KERNELS:
                            y = fn(x.to(dtype), w, ids, qtype, TOP_K)
                            same = y == expect
                            label = (
                                f"type={qtype} {name} {dtype} K={k} N={n} T={tokens}"
                            )
                            self.assertTrue(bool((same | ~ok).all()), label)
                            checked += int(ok.sum())
                            exact += int((same & ok).sum())
                del w, weights
                torch.cuda.empty_cache()
            print(f"exact type={qtype}: {exact} of {checked} values bit-identical")
            self.assertEqual(exact, checked)

    def _check_real(self, qtype, w, k, tokens_list, gen, label):
        """Real-valued activations through both kernels of packed experts ``w``."""
        weights = kernel_weights(w, qtype)
        weights16 = dequant(w, qtype, torch.bfloat16)
        n, top_k = w.shape[1], min(TOP_K, w.shape[0])
        worst = {"float": 0.0, "nmse": 0.0}
        for tokens in tokens_list:
            x = torch.randn(tokens, k, generator=gen, device="cuda").bfloat16()
            ids = routes(tokens, w.shape[0], top_k, gen)
            xq = q8_1(x)
            ref = reference(xq, weights, ids, top_k)
            terms = reference(xq.abs(), weights.abs(), ids, top_k)
            # dequantise-then-multiply as the GGUF model path runs it: bf16 weights, dense
            flat = ids.reshape(-1)
            dense = torch.zeros(flat.numel(), n, dtype=torch.bfloat16, device="cuda")
            for e in flat[flat >= 0].unique().tolist():
                r = (flat == e).nonzero().squeeze(1)
                dense[r] = x[r // top_k] @ weights16[e].T
            for name, fn in KERNELS:
                tag = f"{label} {name} T={tokens}"
                y32 = fn(x.float(), w, ids, qtype, top_k)
                ratio = float(
                    ((y32.double() - ref).abs() / terms.clamp_min(1e-30)).max()
                )
                self.assertLessEqual(ratio, FLOAT_BOUND, tag)
                y16 = fn(x, w, ids, qtype, top_k)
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
        gen = torch.Generator(device="cuda").manual_seed(157)
        for qtype in TYPES:
            for k, n in SHAPES:
                w = packed_rows(qtype, (EXPERTS, n), k, gen)
                self._check_real(
                    qtype, w, k, TOKENS, gen, f"random type={qtype} K={k} N={n}"
                )
                del w
                torch.cuda.empty_cache()

    @unittest.skipUnless(FIXTURES, "no ik-quantised fixtures")
    @torch.inference_mode()
    def test_real_expert_tensors(self):
        """Experts written by ik's ggml_quantize_chunk (E=8), both projections."""
        gen = torch.Generator(device="cuda").manual_seed(158)
        for qtype in TYPES:
            fixture = torch.load(f"{FIXTURES}/ik_{qtype}_E8.pt")
            for proj, k in (("w13", HIDDEN), ("w2", INTER)):
                w = fixture[proj].cuda()
                self.assertEqual(w.shape[-1], row_bytes(qtype, k))
                self._check_real(
                    qtype, w, k, (1, 6, 18, 54, 2048), gen, f"ik type={qtype} {proj}"
                )
                del w
                torch.cuda.empty_cache()

    def _zero_sign(self, qtype, w, source, label):
        """offset = mean(y - x) / mean(|x|) of the source x through the vector kernel
        and through the dequantise kernel, and the values both write where the source
        is an exact zero. w uint8 [N, row_bytes], source fp32 [N, K]."""
        n, k = source.shape
        weights = kernel_weights(w, qtype)
        src = source.double()
        mean_abs = float(src.abs().mean())
        zero = source == 0
        offset_dq = float((weights.double() - src).mean()) / mean_abs
        zero_dq = float(weights.double()[zero].mean()) / mean_abs
        # every row summed: one row of ones
        ones = torch.ones(1, k, device="cuda")
        y = gguf_a8_vec_matmul(ones, w, qtype)[0].double()
        step = float(q8_1(ones)[0, 0])  # what a one is to the kernel
        offset_native = float((y / step).sum() - src.sum()) / (n * k) / mean_abs
        rows_pos = float(((y / step) - src.sum(dim=1) > 0).double().mean())
        # the exact zeros of 64 rows: row r's zero mask as activations, element r read
        rows = torch.linspace(0, n - 1, min(n, 64), device="cuda").long()
        masks = zero[rows].float()
        got = gguf_a8_vec_matmul(masks, w, qtype).double()
        got = got.gather(1, rows[:, None]).squeeze(1)
        mq = q8_1(masks)
        want = (mq * weights[rows].double()).sum(dim=1)
        terms = (mq * weights[rows].double().abs()).sum(dim=1)
        self.assertLessEqual(
            float(((got - want).abs() / terms.clamp_min(1e-30)).max()),
            FLOAT_BOUND,
            label,
        )
        zero_native = float(got.sum() / mq.sum()) / mean_abs
        zero_same = float(want.sum() / mq.sum()) / mean_abs
        print(
            f"{label}: exact zeros {float(zero.double().mean()):.4f}; offset native "
            f"{offset_native:+.6f} dequantise {offset_dq:+.6f}; value at the exact "
            f"zeros / mean|x| native {zero_native:+.6f} dequantise {zero_same:+.6f} "
            f"(all zeros {zero_dq:+.6f}); rows with a positive summed error {rows_pos:.3f}"
        )
        if qtype == IQ6_K:  # the dequantise path's own offset: the unrounded cubic
            served = float((dequant(w, qtype).double() - src).mean()) / mean_abs
            print(f"{label}: offset of the dequantise kernel's values {served:+.6f}")
        self.assertLessEqual(abs(offset_native - offset_dq), 5e-6, label)
        self.assertLessEqual(abs(zero_native - zero_same), 5e-6, label)
        return offset_dq, zero_dq

    @unittest.skipUnless(
        FIXTURES or os.environ.get("IK_LIBGGML"), "no fixtures and no IK_LIBGGML"
    )
    @torch.inference_mode()
    def test_zero_sign_offset(self):
        """A source with many exact zeros: the kernels add no offset of their own."""
        if FIXTURES:
            source = torch.load(f"{FIXTURES}/ik_src_E8.pt")
            for qtype in TYPES:
                fixture = torch.load(f"{FIXTURES}/ik_{qtype}_E8.pt")
                for proj in ("w13", "w2"):
                    for e in range(2):
                        self._zero_sign(
                            qtype,
                            fixture[proj][e].cuda().contiguous(),
                            source[proj][e].cuda(),
                            f"zero-sign ik type={qtype} {proj} expert {e}",
                        )
            # IQ3_KT after the zero-sign repair: the sign bits it set are read by the
            # kernels as by the dequantiser, and the offset is gone in both
            repaired = f"{FIXTURES}/ik_154_repaired_E8.pt"
            if os.path.exists(repaired):
                fixture = torch.load(repaired)
                for proj in ("w13", "w2"):
                    for e in range(2):
                        offset, _ = self._zero_sign(
                            154,
                            fixture[proj][e].cuda().contiguous(),
                            source[proj][e].cuda(),
                            f"zero-sign ik type=154 repaired {proj} expert {e}",
                        )
                        self.assertLessEqual(abs(offset), 0.005)
            return
        import numpy as np

        from sglang.test.kernels.ggml_quant_reference import LibGGML

        lib = LibGGML()
        rng = np.random.default_rng(159)
        x = rng.standard_normal((96, 1024)).astype(np.float32) * 0.05
        x[rng.random(x.shape) < 0.3] = 0.0
        for qtype in (t for t in TYPES if t not in GYRO):  # ik cannot quantise to these
            packed = lib.quantize(qtype, x)
            if (
                T.by_id(qtype).name in T.ROW_GROUPS
            ):  # groups of rows: as the loader hands them on
                packed = split_row_groups(qtype, packed)
            packed = torch.from_numpy(packed).cuda()
            self._zero_sign(
                qtype, packed, torch.from_numpy(x).cuda(), f"zero-sign type={qtype}"
            )

    @torch.inference_mode()
    def test_iq6_k_values_are_the_rounded_cubic(self):
        """IQ6_K: the kernels' int8 table is the dequantiser's cubic rounded to the nearest
        integer, and the two paths' weights differ by that rounding only."""
        if IQ6_K not in TYPES:
            self.skipTest("IQ6_K is not under test")
        cubic, table = _iq6k_tables()
        self.assertTrue(torch.equal(table[64:], table[:64] + 1))
        self.assertLessEqual(float((cubic - table).abs().max()), 0.5)
        gen = torch.Generator(device="cuda").manual_seed(164)
        for k, n in ((256, 200), (HIDDEN, 384)):
            w = packed_rows(IQ6_K, (2, n), k, gen)
            served = dequant(w, IQ6_K)
            # this file's decode of the layout, with the cubic: the dequantise kernel's bits
            self.assertTrue(torch.equal(iq6k_decode(w, cubic), served))
            rounded = iq6k_decode(w, table)
            step = (iq6k_decode(w, torch.ones_like(table))).abs()  # |d x scale|
            self.assertTrue(
                bool(((rounded - served).abs() <= 0.5 * step * 1.0001).all())
            )
            err = nmse(rounded, served)
            print(f"IQ6_K K={k}: nmse(int8 table, cubic) {err:.2e}")
            self.assertLessEqual(err, 1e-4)

    @torch.inference_mode()
    def test_dense_vector_matmul(self):
        """One packed matrix as the single expert of every row: the vector kernel's bits."""
        gen = torch.Generator(device="cuda").manual_seed(160)
        for qtype in TYPES:
            _, _, alignment = GGUF_MOE_VEC_IK_TYPES[qtype]
            w = packed_rows(qtype, (384,), HIDDEN, gen)
            for tokens in (1, 6, 16):
                x = torch.randn(tokens, HIDDEN, generator=gen, device="cuda").bfloat16()
                self.assertTrue(gguf_a8_vec_matmul_serves(x, w, qtype))
                y = gguf_a8_vec_matmul(x, w, qtype)
                ids = torch.zeros(tokens, 1, dtype=torch.int32, device="cuda")
                moe = gguf_moe_a8_vec(x, w[None], ids, 1, qtype, 384, tokens)
                # one warp a weight row: the MoE kernel's sums (test_gguf_vec_rows.py
                # holds the other launch shapes to the same products)
                with envs.SGLANG_GGUF_VEC_ROW_WARPS.override(1):
                    self.assertTrue(torch.equal(gguf_a8_vec_matmul(x, w, qtype), moe))
                self.assertLessEqual(
                    nmse(y, gguf_dequantize_matmul(x, w, qtype)), NMSE_BOUND
                )
            x = torch.randn(2, HIDDEN, generator=gen, device="cuda").bfloat16()
            # the cases a caller sends to dequantise-and-multiply
            rb = w.shape[1]
            buf = torch.zeros(384 * rb + 4, dtype=torch.uint8, device="cuda")
            off1 = buf[1 : 1 + 384 * rb].view(384, rb)
            off2 = buf[2 : 2 + 384 * rb].view(384, rb)
            self.assertFalse(gguf_a8_vec_matmul_serves(x, off1, qtype))
            self.assertEqual(gguf_a8_vec_matmul_serves(x, off2, qtype), alignment == 2)
            self.assertFalse(gguf_a8_vec_matmul_serves(x[None], w, qtype))
            self.assertFalse(gguf_a8_vec_matmul_serves(x.double(), w, qtype))
            self.assertFalse(gguf_a8_vec_matmul_serves(x[:, :256], w, qtype))
            self.assertFalse(gguf_a8_vec_matmul_serves(x, w[:, :-2], qtype))
            self.assertFalse(gguf_a8_vec_matmul_serves(x, w, 22))
            self.assertEqual(tuple(gguf_a8_vec_matmul(x[:0], w, qtype).shape), (0, 384))

    @torch.inference_mode()
    def test_dense_mmq_matmul(self):
        """The batched kernel. Plain tiling: the bits of the MoE MMQ kernel with the
        matrix as the one expert of every row, at every build, on row counts on and off
        the builds, one row, heights on and off the 128-row tile and one output row.
        Stream-k: the same bits with one range, and with ranges whose borders cut tiles
        every element within the fp32 rounding of the additions that join the parts,
        judged against the sum of the element's |terms| (no element left unwritten).
        The plan of a shape; the calls a caller sends elsewhere."""
        gen = torch.Generator(device="cuda").manual_seed(167)
        counts = (1, 15, 16, 17, 33, 64, 127, 128, 129, 300)
        for qtype in TYPES:
            _, _, alignment = GGUF_MOE_VEC_IK_TYPES[qtype]
            worst = 0.0
            for n in (384, 200, 1):
                w = packed_rows(qtype, (n,), HIDDEN, gen)
                weights = kernel_weights(w, qtype).double().abs()
                x = torch.randn(counts[-1], HIDDEN, generator=gen, device="cuda")
                x = x.bfloat16()
                for tokens in counts:
                    xt = x[:tokens].contiguous()
                    self.assertTrue(gguf_mmq_matmul_serves(xt, w, qtype))
                    ids = torch.zeros(tokens, 1, dtype=torch.int32, device="cuda")
                    want = mmq(xt, w[None], ids, qtype, 1)
                    want32 = mmq(xt.float(), w[None], ids, qtype, 1).double()
                    terms = (q8_1(xt).abs() @ weights.T).clamp_min(1e-30)
                    for tile in GGUF_MMQ_DENSE_TILES:
                        label = f"{T.by_id(qtype).name} N={n} T={tokens} tile={tile}"
                        for ranges in (0, 1):
                            y = gguf_mmq_matmul(xt, w, qtype, tile, ranges)
                            self.assertTrue(torch.equal(y, want), f"{label} {ranges}")
                        for ranges in (2, 7, 188, 5000):
                            y = gguf_mmq_matmul(xt.float(), w, qtype, tile, ranges)
                            err = float(((y.double() - want32).abs() / terms).max())
                            self.assertLessEqual(
                                err, FLOAT_BOUND, f"{label} ranges={ranges}"
                            )
                            worst = max(worst, err)
                            y = gguf_mmq_matmul(xt, w, qtype, tile, ranges)
                            self.assertLessEqual(nmse(y, want), 1e-6, label)
                    # the planned call: one of the above
                    y = gguf_mmq_matmul(xt, w, qtype)
                    self.assertLessEqual(nmse(y, want), 1e-6)
                # plain tiling: a row's result does not depend on the rows beside it
                self.assertTrue(
                    torch.equal(
                        gguf_mmq_matmul(x[128:300].contiguous(), w, qtype, None, 0),
                        gguf_mmq_matmul(x, w, qtype, None, 0)[128:300],
                    )
                )
                if n >= 128:
                    self.assertLessEqual(
                        nmse(
                            gguf_mmq_matmul(x, w, qtype),
                            gguf_dequantize_matmul(x, w, qtype),
                        ),
                        NMSE_BOUND,
                    )
            print(
                f"dense {T.by_id(qtype).name}: stream-k against plain tiling in fp32, "
                f"max |difference| / sum|terms| {worst:.2e}"
            )
            w = packed_rows(qtype, (200,), HIDDEN, gen)
            x = torch.randn(2, HIDDEN, generator=gen, device="cuda").bfloat16()
            rb = w.shape[1]
            buf = torch.zeros(200 * rb + 4, dtype=torch.uint8, device="cuda")
            off1 = buf[1 : 1 + 200 * rb].view(200, rb)
            off2 = buf[2 : 2 + 200 * rb].view(200, rb)
            self.assertFalse(gguf_mmq_matmul_serves(x, off1, qtype))
            self.assertEqual(gguf_mmq_matmul_serves(x, off2, qtype), alignment == 2)
            self.assertFalse(gguf_mmq_matmul_serves(x[None], w, qtype))
            self.assertFalse(gguf_mmq_matmul_serves(x.double(), w, qtype))
            self.assertFalse(gguf_mmq_matmul_serves(x[:, :384], w, qtype))
            self.assertFalse(gguf_mmq_matmul_serves(x, w[:, :-2], qtype))
            # a type with no tiles in the kernel (F16)
            self.assertFalse(gguf_mmq_matmul_serves(x, w, 1))
            self.assertEqual(tuple(gguf_mmq_matmul(x[:0], w, qtype).shape), (0, 200))
        # the plan of a shape on a device of 188 multiprocessors: a prefill of a tall
        # matrix on plain tiling at the largest build, a decode batch and a low matrix
        # on stream-k at the build that holds the batch; with the switch off, plain
        # tiling at the build that fills the device
        for tokens, rows, k, plan, plain in (
            (2048, 34816, 5120, (128, 0), (128, 0)),
            (512, 34816, 5120, (128, 0), (128, 0)),
            (512, 5120, 17408, (128, 188), (128, 0)),
            (32, 34816, 5120, (32, 188), (32, 0)),
            (17, 5120, 17408, (32, 188), (16, 0)),
            (64, 5120, 17408, (64, 188), (16, 0)),
            (128, 5120, 17408, (128, 188), (32, 0)),
        ):
            self.assertEqual(gguf_mmq_matmul_plan(tokens, rows, k, 188), plan)
            with envs.SGLANG_GGUF_DENSE_MMQ_STREAM_K.override(False):
                self.assertEqual(gguf_mmq_matmul_plan(tokens, rows, k, 188), plain)

    @torch.inference_mode()
    def test_layer_dispatch(self):
        """The GGUF layer: a dense matrix on the vector kernel up to the row limit and
        on the batched MMQ kernel above it, an all-GGUF MoE layer on its kernels;
        dequantise-and-multiply past the MMQ limit and with the switch at none."""
        from sglang.srt.layers.quantization import gguf as layer

        gen = torch.Generator(device="cuda").manual_seed(161)
        common = envs.SGLANG_GGUF_NATIVE_VEC_MAX_ROWS.get()
        for qtype in TYPES:
            name = T.by_id(qtype).name
            self.assertIn(qtype, layer.native_vec_types())
            self.assertIn(qtype, layer.native_mmq_types())
            # the type's own row limit while the variable is not set: 2 to 6 rows
            # before the batched MMQ kernel (the table), further on a small matrix;
            # where dequantise-and-multiply follows, the earlier ones (IQ5_K, IQ6_K and
            # IQ5_KS stop at 8 rows); set, the variable is the limit of every type
            limit = layer.native_vec_max_rows(qtype)
            self.assertEqual(
                limit,
                layer._NATIVE_VEC_DEFAULT_MAX_ROWS.get(
                    qtype, layer._NATIVE_VEC_BEFORE_MMQ_MAX_ROWS
                ),
            )
            self.assertIn(limit, range(2, 7))
            self.assertEqual(layer.native_vec_max_rows(qtype, 17408, HIDDEN), limit)
            # a small matrix: the larger of that and its size's rows (12 up to 96 x
            # 5120, 8 up to 1024 x 5120, 6 up to 2048 x 6144 for the 2-bit types); a
            # larger one: the type's own, which Q2_0 lowers to 3 rows on a wide matrix
            two_bit = qtype in (42, 135, 142)
            sizes = [(96, 12), (97, 8), (1024, 8)]
            sizes += [(1025, 6), (2457, 6)] if two_bit else [(1025, limit)]
            for n, small in sizes:
                self.assertEqual(
                    layer.native_vec_max_rows(qtype, n, HIDDEN), max(limit, small)
                )
            wide = 3 if qtype == 42 else limit
            for n, k in ((2458, HIDDEN), (HIDDEN, 17408)):
                self.assertEqual(layer.native_vec_max_rows(qtype, n, k), wide)
            limit = layer.native_vec_max_rows(qtype, 256, HIDDEN)
            earlier = 8 if qtype in (140, 141, 152) else common
            with envs.SGLANG_GGUF_NATIVE_VEC_MAX_ROWS.override(12):
                self.assertEqual(layer.native_vec_max_rows(qtype), 12)
            w = packed_rows(qtype, (256,), HIDDEN, gen)
            x = torch.randn(limit + 1, HIDDEN, generator=gen, device="cuda").bfloat16()
            at, above = x[:limit].contiguous(), x
            self.assertTrue(
                torch.equal(
                    layer.fused_mul_mat_gguf(at, w, qtype),
                    gguf_a8_vec_matmul(at, w, qtype),
                )
            )
            # above it: the batched MMQ kernel up to its own limit, then
            # dequantise-and-multiply (a limit of 0: never MMQ)
            self.assertIn(qtype, layer.native_dense_mmq_types())
            self.assertEqual(layer.native_dense_route(at, w, qtype), "vec")
            self.assertEqual(layer.native_dense_route(above, w, qtype), "mmq")
            self.assertTrue(
                torch.equal(
                    layer.fused_mul_mat_gguf(above, w, qtype),
                    gguf_mmq_matmul(above, w, qtype),
                )
            )
            for cap in (limit + 1, limit):
                with envs.SGLANG_GGUF_NATIVE_DENSE_MMQ_MAX_ROWS.override(cap):
                    self.assertEqual(layer.native_dense_mmq_max_rows(qtype), cap)
                    self.assertEqual(
                        layer.native_vec_max_rows(qtype, 256, HIDDEN), limit
                    )
                    served = gguf_mmq_matmul if cap > limit else gguf_dequantize_matmul
                    self.assertTrue(
                        torch.equal(
                            layer.fused_mul_mat_gguf(above, w, qtype),
                            served(above, w, qtype),
                        )
                    )
            # the batched kernel off: the vector kernel up to its earlier limit, then
            # dequantise-and-multiply
            with envs.SGLANG_GGUF_NATIVE_DENSE_MMQ_MAX_ROWS.override(0):
                self.assertEqual(layer.native_vec_max_rows(qtype), earlier)
                big = torch.randn(earlier + 1, HIDDEN, generator=gen, device="cuda")
                big = big.bfloat16()
                for rows, served in (
                    (above[:2].contiguous(), gguf_a8_vec_matmul),
                    (big[:earlier].contiguous(), gguf_a8_vec_matmul),
                    (big, gguf_dequantize_matmul),
                ):
                    self.assertTrue(
                        torch.equal(
                            layer.fused_mul_mat_gguf(rows, w, qtype),
                            served(rows, w, qtype),
                        )
                    )
            # a row limit of the type's own on the batched kernel (the K family)
            own = layer._NATIVE_DENSE_MMQ_DEFAULT_MAX_ROWS.get(qtype)
            self.assertEqual(
                layer.native_dense_mmq_max_rows(qtype),
                own or envs.SGLANG_GGUF_NATIVE_DENSE_MMQ_MAX_ROWS.default,
            )
            if own:
                big = torch.randn(own + 1, HIDDEN, generator=gen, device="cuda")
                big = big.bfloat16()
                self.assertEqual(
                    layer.native_dense_route(big[:own].contiguous(), w, qtype), "mmq"
                )
                self.assertIsNone(layer.native_dense_route(big, w, qtype))
            # a GGUF linear layer of the type: the load hook builds the kernel, a decode
            # batch runs it
            from sglang.srt.layers.linear import ReplicatedLinear

            lin = ReplicatedLinear(
                HIDDEN,
                256,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=layer.GGUFConfig(),
            ).cuda()
            lin.weight_loader(lin.qweight_type, torch.tensor(qtype))
            lin.weight_loader(lin.qweight, w.cpu())
            lin.quant_method.process_weights_after_loading(lin)
            y, _ = lin(at)
            self.assertTrue(torch.equal(y, gguf_a8_vec_matmul(at, lin.qweight, qtype)))
            y, _ = lin(above)
            self.assertTrue(torch.equal(y, gguf_mmq_matmul(above, lin.qweight, qtype)))
            others = ",".join(T.by_id(t).name for t in TYPES if t != qtype)
            with envs.SGLANG_GGUF_NATIVE_TYPES.override(others):
                self.assertNotIn(qtype, layer.native_vec_types())
                self.assertNotIn(qtype, layer.native_dense_mmq_types())
                for rows in (at, above):
                    self.assertIsNone(layer.native_dense_route(rows, w, qtype))
                    self.assertTrue(
                        torch.equal(
                            layer.fused_mul_mat_gguf(rows, w, qtype),
                            gguf_dequantize_matmul(rows, w, qtype),
                        )
                    )
            # an all-GGUF MoE layer: hidden 512, intermediate 256, 8 experts, top-2
            hidden, inter, experts, top_k = 512, 256, 8, 2
            w13 = packed_rows(qtype, (experts, 2 * inter), hidden, gen)
            w2 = packed_rows(qtype, (experts, hidden), inter, gen)
            for tokens in (9, layer.MOE_MMQ_MIN_TOKENS, 100):
                x = torch.randn(tokens, hidden, generator=gen, device="cuda").bfloat16()
                ids = routes(tokens, experts, top_k, gen).long()
                weights = torch.rand(
                    tokens, top_k, generator=gen, device="cuda"
                ).bfloat16()
                args = (x, w13, w2, weights, ids, qtype, qtype, "silu")
                native = layer.fused_moe_gguf(*args)
                with envs.SGLANG_GGUF_NATIVE_TYPES.override("none"):
                    fallback = layer.fused_moe_gguf(*args)
                err = nmse(native, fallback)
                print(
                    f"layer {name} MoE T={tokens}: nmse(kernels, dequantise) {err:.2e}"
                )
                self.assertLessEqual(err, 4 * NMSE_BOUND)
                self.assertFalse(torch.equal(native, fallback))
                # the kernels' own composition, bit for bit: the vector kernel's bits
                # from the vector kernels, the 16-route kernel's from the batched ones
                served = layer.moe_native_kernels(w13, w2, qtype, qtype, tokens * top_k)
                kernel, _ = layer.select_moe_kernel(
                    layer.moe_kernel_mode(),
                    tokens,
                    top_k,
                    experts,
                    qtype,
                    qtype,
                    *served,
                    *layer.moe_fast_kernels(w13, w2, qtype, qtype, *served),
                )
                self.assertIn(
                    kernel, ("vec", "vecm", "mmq", "wide", "staged", "run"), name
                )
                project = vec if kernel in ("vec", "vecm") else mmq
                ids32 = ids.to(torch.int32)
                h = layer.silu_and_mul(project(x, w13, ids32, qtype, top_k))
                y = project(h, w2, ids32.reshape(-1, 1).contiguous(), qtype, 1)
                layer.apply_gguf_moe_weights(y, weights, ids)
                out = torch.empty_like(x)
                layer.moe_sum(y.view(tokens, top_k, -1), out)
                self.assertTrue(torch.equal(native, out), f"{name} T={tokens}")

    @torch.inference_mode()
    def test_no_scratch_for_a_matrix_on_its_kernels(self):
        """A dense layer whose every batch runs a matmul kernel of its own reserves no
        dequantise scratch at load. With a row limit on the batched kernel, with the
        switch at none, or with rows the kernels refuse (a width off the 256 step), it
        reserves as before."""
        from unittest import mock

        from sglang.srt.layers.linear import ReplicatedLinear
        from sglang.srt.layers.quantization import gguf as layer

        gen = torch.Generator(device="cuda").manual_seed(168)

        def reserved(qtype, w, k):
            lin = ReplicatedLinear(
                k,
                w.shape[0],
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=layer.GGUFConfig(),
            ).cuda()
            lin.weight_loader(lin.qweight_type, torch.tensor(qtype))
            lin.weight_loader(lin.qweight, w.cpu())
            with mock.patch.object(
                layer, "gguf_dequantize_reserve", wraps=layer.gguf_dequantize_reserve
            ) as spy:
                lin.quant_method.process_weights_after_loading(lin)
            return lin, spy.call_count

        for qtype in TYPES:
            w = packed_rows(qtype, (256,), HIDDEN, gen)
            lin, calls = reserved(qtype, w, HIDDEN)
            # a type with a row limit of its own on the batched kernel still
            # dequantises above it
            covered = qtype not in layer._NATIVE_DENSE_MMQ_DEFAULT_MAX_ROWS
            self.assertEqual(layer.native_kernels_cover(lin.qweight, qtype), covered)
            self.assertEqual(calls, 0 if covered else 1, T.by_id(qtype).name)
            # the layer still multiplies at every batch size
            for tokens in (1, 40):
                x = torch.randn(tokens, HIDDEN, generator=gen, device="cuda").bfloat16()
                y, _ = lin(x)
                self.assertLessEqual(
                    nmse(y, gguf_dequantize_matmul(x, w, qtype)), 4 * NMSE_BOUND
                )
            with envs.SGLANG_GGUF_NATIVE_DENSE_MMQ_MAX_ROWS.override(4096):
                self.assertFalse(layer.native_kernels_cover(lin.qweight, qtype))
                self.assertEqual(reserved(qtype, w, HIDDEN)[1], 1)
            with envs.SGLANG_GGUF_NATIVE_TYPES.override("none"):
                self.assertEqual(reserved(qtype, w, HIDDEN)[1], 1)
        # Q6_0 rows of 288 values: not whole blocks of 256, so dequantise-and-multiply
        if 133 in TYPES:
            size = T.row_size(T.by_id(133), 288)
            w = torch.zeros((64, size), dtype=torch.uint8, device="cuda")
            lin, calls = reserved(133, w, 288)
            self.assertFalse(layer.native_kernels_cover(lin.qweight, 133))
            self.assertEqual(calls, 1)

    @torch.inference_mode()
    def test_merged_layer_one_call(self):
        """A merged GGUF layer (QKV, gate and up) whose shards share an ik type runs one
        call over the padded matrix: the per-shard calls' bits on the vector kernel and
        on the batched MMQ kernel with plain tiling, their values with stream-k and on
        dequantise-and-multiply. A shard of another type, or of another row size, keeps
        one call a shard."""
        from torch import nn

        from sglang.srt.layers.quantization import gguf as layer

        gen = torch.Generator(device="cuda").manual_seed(166)
        # a QKV layer and a gate and up layer
        layers = ((384, 128, 128), (512, 512))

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

        for qtype, sizes in [(t, s) for t in TYPES for s in layers]:
            with self.subTest(T.by_id(qtype).name, shards=sizes):
                shards = [packed_rows(qtype, (n,), HIDDEN, gen) for n in sizes]
                lin = merged(shards, [qtype] * len(sizes))
                self.assertEqual(lin.gguf_merged_type, qtype)
                # the merged matrix and its shards are small ones: the same limit
                limit = layer.native_vec_max_rows(qtype, sum(sizes), HIDDEN)
                for tokens in sorted({1, 4, 6, 17, limit, limit + 1, 100, 300}):
                    x = torch.randn(tokens, HIDDEN, generator=gen, device="cuda")
                    x = x.bfloat16()
                    y = lin.quant_method.apply(lin, x)
                    per = torch.cat(
                        [layer.fused_mul_mat_gguf(x, w, qtype) for w in shards], dim=1
                    )
                    if tokens <= limit:
                        self.assertTrue(torch.equal(y, per), f"T={tokens}")
                    else:
                        # the batched kernel: the same bits with plain tiling; with
                        # stream-k the borders of the two shapes cut other tiles
                        self.assertLessEqual(nmse(y, per), 1e-6, f"T={tokens}")
                        with envs.SGLANG_GGUF_DENSE_MMQ_STREAM_K.override(False):
                            y = lin.quant_method.apply(lin, x)
                            per = torch.cat(
                                [layer.fused_mul_mat_gguf(x, w, qtype) for w in shards],
                                dim=1,
                            )
                        self.assertTrue(torch.equal(y, per), f"T={tokens}")
                        # past the MMQ limit: dequantise-and-multiply, where the
                        # dense bf16 matmul's last bits depend on its shape (up to
                        # 1.4e-5 between two splits of the same rows)
                        with envs.SGLANG_GGUF_NATIVE_DENSE_MMQ_MAX_ROWS.override(0):
                            y = lin.quant_method.apply(lin, x)
                            per = torch.cat(
                                [layer.fused_mul_mat_gguf(x, w, qtype) for w in shards],
                                dim=1,
                            )
                        self.assertLessEqual(nmse(y, per), 5e-5, f"T={tokens}")
        # mixed: one shard of another type (another row size too), and the same type
        # behind a shard of another width
        a, b = 144, 145
        shards = [
            packed_rows(a, (256,), HIDDEN, gen),
            packed_rows(b, (128,), HIDDEN, gen),
        ]
        lin = merged(shards, [a, b])
        self.assertIsNone(lin.gguf_merged_type)
        x = torch.randn(3, HIDDEN, generator=gen, device="cuda").bfloat16()
        y = lin.quant_method.apply(lin, x)
        per = torch.cat(
            [
                layer.fused_mul_mat_gguf(x, shards[0], a),
                layer.fused_mul_mat_gguf(x, shards[1], b),
            ],
            dim=1,
        )
        self.assertTrue(torch.equal(y, per))
        shards = [
            packed_rows(a, (256,), HIDDEN, gen),
            packed_rows(a, (128,), 2560, gen),
        ]
        self.assertIsNone(merged(shards, [a, a]).gguf_merged_type)

    @torch.inference_mode()
    def test_scalar_rows_off_the_256_step(self):
        """Q6_0 and Q8_KV rows are any multiple of 32 values wide, the kernels take whole
        steps of 256: a dense layer and an all-GGUF MoE layer of another width stay on
        dequantise-and-multiply, with the bits the switch at none gives."""
        from sglang.srt.layers.quantization import gguf as layer

        gen = torch.Generator(device="cuda").manual_seed(165)

        def rows(qtype, shape, k):
            t = T.by_id(qtype)
            w = torch.randint(
                0,
                256,
                (*shape, T.row_size(t, k)),
                dtype=torch.uint8,
                device="cuda",
                generator=gen,
            )
            flat = w.view(-1, w.shape[-1])
            n = flat.shape[0]
            if t.row_meta:  # Q8_KV: one float a row
                d = torch.full((n,), 1e-3, device="cuda")
                flat[:, 0:4] = d.view(torch.uint8).view(n, 4)
            else:  # Q6_0: a half a block of 32 values
                d = torch.full((n, k // 32), 1e-3, dtype=torch.float16, device="cuda")
                blocks = flat.view(n, k // 32, t.type_size)
                blocks[..., 0:2] = d.view(torch.uint8).view(n, k // 32, 2)
            return w

        hidden, inter, experts, top_k = 288, 160, 4, 2
        for qtype in SCALAR:
            if qtype not in TYPES:
                continue
            self.assertTrue(gguf_moe_vec_whole_rows(row_bytes(qtype, HIDDEN), qtype))
            w = rows(qtype, (64,), hidden)
            self.assertFalse(gguf_moe_vec_whole_rows(w.shape[1], qtype))
            x = torch.randn(3, hidden, generator=gen, device="cuda").bfloat16()
            self.assertFalse(gguf_a8_vec_matmul_serves(x, w, qtype))
            self.assertTrue(
                torch.equal(
                    layer.fused_mul_mat_gguf(x, w, qtype),
                    gguf_dequantize_matmul(x, w, qtype),
                )
            )
            w13 = rows(qtype, (experts, 2 * inter), hidden)
            w2 = rows(qtype, (experts, hidden), inter)
            for tokens in (5, 100):
                x = torch.randn(tokens, hidden, generator=gen, device="cuda").bfloat16()
                ids = routes(tokens, experts, top_k, gen).long()
                weights = torch.rand(
                    tokens, top_k, generator=gen, device="cuda"
                ).bfloat16()
                args = (x, w13, w2, weights, ids, qtype, qtype, "silu")
                served = layer.fused_moe_gguf(*args)
                with envs.SGLANG_GGUF_NATIVE_TYPES.override("none"):
                    fallback = layer.fused_moe_gguf(*args)
                self.assertTrue(torch.equal(served, fallback), f"{qtype} T={tokens}")
                self.assertGreater(float(served.float().abs().max()), 0.0)

    @torch.inference_mode()
    def test_cold_tier(self):
        """cold_moe: the vector and MMQ kernels against its dequantise path, and the
        switch that selects it; the cold module's load-time builds on both."""
        from sglang.srt.layers.quantization import hotcold as hc

        gen = torch.Generator(device="cuda").manual_seed(162)
        hidden, inter, cold, top_k = 512, 256, 6, 3
        for qtype in TYPES:
            if qtype in GGUF_ONLY:  # no cold tier of these types
                continue
            name = T.by_id(qtype).name
            w13 = packed_rows(qtype, (cold, 2 * inter), hidden, gen)
            w2 = packed_rows(qtype, (cold, hidden), inter, gen)
            module = hc.ColdGGUFExperts(
                num_cold=cold,
                hidden_size=hidden,
                intermediate_size=inter,
                w13_type=qtype,
                w2_type=qtype,
                swiglu_limit=10.0,
                layer_id=0,
            ).cuda()
            module.w13_qweight.data.copy_(w13)
            module.w2_qweight.data.copy_(w2)
            module.check_kernels()  # the vector and MMQ builds of the type
            with envs.SGLANG_GGUF_NATIVE_TYPES.override("none"):
                module.check_kernels()  # the dequantise kernel and its scratch
            for tokens in (5, 80):
                x = torch.randn(tokens, hidden, generator=gen, device="cuda").bfloat16()
                ids = routes(tokens, cold, top_k, gen)
                weights = torch.rand(
                    tokens, top_k, generator=gen, device="cuda"
                ).bfloat16()
                args = (x, w13, w2, weights, ids, qtype, qtype, 10.0)
                chosen = hc.select_cold_kernel(tokens, qtype, qtype)
                self.assertEqual(chosen, "mmq" if tokens > 64 else "vec")
                native = hc.cold_moe(*args)
                with envs.SGLANG_GGUF_NATIVE_TYPES.override("none"):
                    self.assertEqual(
                        hc.select_cold_kernel(tokens, qtype, qtype), "dequant"
                    )
                    fallback = hc.cold_moe(*args)
                    graph = torch.cuda.CUDAGraph()
                    with self.assertRaisesRegex(RuntimeError, "eager only"):
                        with torch.cuda.graph(graph):
                            hc.cold_moe(*args)
                err = nmse(native, fallback)
                print(
                    f"cold tier {name} T={tokens} ({chosen}): nmse vs dequantise {err:.2e}"
                )
                self.assertLessEqual(err, 4 * NMSE_BOUND)
                self.assertTrue(
                    torch.equal(fallback, hc.cold_moe(*args, kernel="dequant"))
                )
                self.assertTrue(torch.equal(native, module(x, weights, ids)))
                with envs.SGLANG_GGUF_NATIVE_TYPES.override("none"):
                    self.assertTrue(torch.equal(fallback, module(x, weights, ids)))

    @torch.inference_mode()
    def test_graph_replay_matches_eager(self):
        gen = torch.Generator(device="cuda").manual_seed(163)
        for qtype in TYPES:
            w = packed_rows(qtype, (EXPERTS, 384), HIDDEN, gen)
            dense = packed_rows(qtype, (384,), HIDDEN, gen)
            for name, fn, tokens in (("vec", vec, 9), ("mmq", mmq, 100)):
                x = torch.randn(tokens, HIDDEN, generator=gen, device="cuda").bfloat16()
                ids = routes(tokens, EXPERTS, TOP_K, gen)
                fn(x, w, ids, qtype, TOP_K)
                gguf_a8_vec_matmul(x[:9].contiguous(), dense, qtype)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = fn(x, w, ids, qtype, TOP_K)
                    out_dense = gguf_a8_vec_matmul(x[:9].contiguous(), dense, qtype)
                x.copy_(
                    torch.randn(tokens, HIDDEN, generator=gen, device="cuda").bfloat16()
                )
                ids.copy_(routes(tokens, EXPERTS, TOP_K, gen))
                graph.replay()
                self.assertTrue(
                    torch.equal(out, fn(x, w, ids, qtype, TOP_K)), f"{qtype} {name}"
                )
                self.assertTrue(
                    torch.equal(
                        out_dense, gguf_a8_vec_matmul(x[:9].contiguous(), dense, qtype)
                    ),
                    f"{qtype} dense",
                )
            # A row count first met inside a capture: the routes made there are filled
            # at replay only, so an eager call before any replay must not reuse them
            # (the MoE vector kernel with a route a row: the setting at 0).
            x11 = torch.randn(11, HIDDEN, generator=gen, device="cuda").bfloat16()
            with envs.SGLANG_GGUF_VEC_ROWS_PER_PASS.override(0):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out11 = gguf_a8_vec_matmul(x11, dense, qtype)
                eager = gguf_a8_vec_matmul(x11, dense, qtype)
            ids = torch.zeros(11, 1, dtype=torch.int32, device="cuda")
            self.assertTrue(
                torch.equal(
                    eager, gguf_moe_a8_vec(x11, dense[None], ids, 1, qtype, 384, 11)
                )
            )
            graph.replay()
            self.assertTrue(torch.equal(out11, eager), f"{qtype} dense, captured first")
            # the batched MMQ kernel, first met inside a capture
            x40 = torch.randn(40, HIDDEN, generator=gen, device="cuda").bfloat16()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out40 = gguf_mmq_matmul(x40, dense, qtype)
            x40.copy_(torch.randn(40, HIDDEN, generator=gen, device="cuda").bfloat16())
            graph.replay()
            self.assertTrue(
                torch.equal(out40, gguf_mmq_matmul(x40, dense, qtype)),
                f"{qtype} dense MMQ",
            )

    def test_row_size_is_checked(self):
        """A weight that is not row header + whole blocks is refused by both kernels."""
        for qtype in TYPES:
            meta, block, _ = GGUF_MOE_VEC_IK_TYPES[qtype]
            x = torch.zeros(1, 256, dtype=torch.bfloat16, device="cuda")
            ids = torch.zeros(1, 1, dtype=torch.int32, device="cuda")
            for wrong in (meta + block + 2, block + 4):
                if wrong == meta + block:
                    continue
                w = torch.zeros(2, 8, wrong, dtype=torch.uint8, device="cuda")
                with self.assertRaises(Exception):
                    gguf_moe_a8_vec(x, w, ids, 1, qtype, 8, 1)
                with self.assertRaises(Exception):
                    mmq(x, w, ids, qtype, 1)

    @torch.inference_mode()
    def test_dense_mmq_needs_sm80(self):
        """Below compute capability 8.0 the batched kernel's tensor-core code traps or
        does not build: no type is on its route, a layer builds none of its modules at
        load, and the rows above the vector kernel's limit take the paths they took
        before it."""
        from unittest import mock

        from sglang.srt.layers.linear import ReplicatedLinear
        from sglang.srt.layers.quantization import gguf as layer

        gen = torch.Generator(device="cuda").manual_seed(171)
        self.addCleanup(layer._mma_capable.cache_clear)
        layer._mma_capable.cache_clear()
        self.assertTrue(layer._mma_capable())
        self.assertTrue(layer.native_dense_mmq_types())
        layer._mma_capable.cache_clear()
        with (
            mock.patch.object(layer, "get_device_capability", return_value=(7, 5)),
            mock.patch.object(layer, "gguf_mmq_matmul_prepare") as prepare,
        ):
            self.assertFalse(layer._mma_capable())
            self.assertEqual(layer.native_dense_mmq_types(), frozenset())
            for qtype in TYPES:
                w = packed_rows(qtype, (256,), HIDDEN, gen)
                x = torch.randn(100, HIDDEN, generator=gen, device="cuda").bfloat16()
                for tokens in (1, 3, 17, 100):
                    route = layer.native_dense_route(x[:tokens], w, qtype)
                    self.assertNotEqual(route, "mmq", f"{qtype} T={tokens}")
                lin = ReplicatedLinear(
                    HIDDEN,
                    256,
                    bias=False,
                    params_dtype=torch.bfloat16,
                    quant_config=layer.GGUFConfig(),
                ).cuda()
                lin.weight_loader(lin.qweight_type, torch.tensor(qtype))
                lin.weight_loader(lin.qweight, w.cpu())
                lin.quant_method.process_weights_after_loading(lin)
            prepare.assert_not_called()

    @torch.inference_mode()
    def test_dense_mmq_matmul_in_chunks(self):
        """A batch whose output passes the kernel's int32 offsets runs in chunks of
        (2**31 - 1) // rows rows of input. On a vocabulary head (248320 x 5120,
        IQ4_KS; about 14 GB of GPU memory) at 8649 and 17297 rows each chunk gives a
        single call's bits for its rows. A 3-D input of a layer is multiplied as its
        rows. A matrix taller than the kernel's grid holds is refused."""
        from sglang.srt.layers.quantization import gguf as layer

        gen = torch.Generator(device="cuda").manual_seed(172)
        qtype, n = 144, 248320
        w = packed_rows(qtype, (n,), HIDDEN, gen)
        chunk = (2**31 - 1) // n
        self.assertEqual(chunk, 8648)
        x = torch.randn(2 * chunk + 1, HIDDEN, generator=gen, device="cuda")
        x = x.bfloat16()
        for tokens in (chunk + 1, 2 * chunk + 1):
            xt = x[:tokens]
            self.assertTrue(gguf_mmq_matmul_serves(xt, w, qtype))
            y = gguf_mmq_matmul(xt, w, qtype)
            for start in range(0, tokens, chunk):
                one = gguf_mmq_matmul(xt[start : start + chunk], w, qtype)
                self.assertTrue(
                    torch.equal(y[start : start + chunk], one), f"T={tokens} {start}"
                )
                del one
            del y
        del w, x
        w = packed_rows(qtype, (256,), HIDDEN, gen)
        x = torch.randn(4, 25, HIDDEN, generator=gen, device="cuda").bfloat16()
        self.assertEqual(layer.native_dense_route(x.view(100, -1), w, qtype), "mmq")
        y = layer.fused_mul_mat_gguf(x, w, qtype)
        self.assertEqual(tuple(y.shape), (4, 25, 256))
        self.assertTrue(
            torch.equal(y.view(100, -1), gguf_mmq_matmul(x.view(100, -1), w, qtype))
        )
        # 65535 tiles of 128 rows a grid column
        qtype = 158
        x = torch.zeros(2, 256, dtype=torch.bfloat16, device="cuda")
        tall = torch.empty(
            (65535 * 128 + 1, row_bytes(qtype, 256)), dtype=torch.uint8, device="cuda"
        )
        self.assertFalse(gguf_mmq_matmul_serves(x, tall, qtype))
        self.assertTrue(gguf_mmq_matmul_serves(x, tall[: 65535 * 128], qtype))

    @torch.inference_mode()
    def test_vector_limit_of_a_matrix_the_batched_kernel_refuses(self):
        """A matrix the batched kernel refuses keeps the vector kernel up to the limit
        it has before dequantise-and-multiply (16 rows, 8 for IQ5_K, IQ6_K and
        IQ5_KS), not the one it has before the batched kernel."""
        from unittest import mock

        from sglang.srt.layers.quantization import gguf as layer

        gen = torch.Generator(device="cuda").manual_seed(173)
        common = envs.SGLANG_GGUF_NATIVE_VEC_MAX_ROWS.get()
        for qtype in TYPES:
            w = packed_rows(qtype, (256,), HIDDEN, gen)
            x = torch.randn(common + 1, HIDDEN, generator=gen, device="cuda")
            x = x.bfloat16()
            # a small matrix: its own limit before the batched kernel
            limit = layer.native_vec_max_rows(qtype, 256, HIDDEN)
            earlier = layer._NATIVE_VEC_BEFORE_DEQUANT_MAX_ROWS.get(qtype, common)
            self.assertEqual(layer.native_dense_route(x[: limit + 1], w, qtype), "mmq")
            with mock.patch.object(layer, "gguf_mmq_matmul_serves", return_value=False):
                for tokens in range(1, common + 2):
                    want = "vec" if tokens <= earlier else None
                    self.assertEqual(
                        layer.native_dense_route(x[:tokens], w, qtype),
                        want,
                        f"{T.by_id(qtype).name} T={tokens}",
                    )


if __name__ == "__main__":
    unittest.main()
