"""Packed rows and reference values of ggml's classic types for the kernel tests.

``packed_rows`` builds valid packed rows of a type on the GPU (random bytes, so every
code, scale, min, sign and grid entry occurs, with a finite half in each scale and min
field); ``dequant`` is gguf-py's numpy dequantisation of them (ggml's CPU
``dequantize_row_*`` in fp32); ``q8_1`` the activations as the int8 kernels round them;
``exact_activations`` inputs whose products and sums with ``exact`` rows stay exact in
fp32.
"""

from __future__ import annotations

import math

import gguf
import numpy as np
import torch

# type -> (values a block, bytes a block, byte offsets of the half scales and mins in a block)
LAYOUT = {
    2: (32, 18, (0,)),  # Q4_0
    3: (32, 20, (0, 2)),  # Q4_1
    6: (32, 22, (0,)),  # Q5_0
    7: (32, 24, (0, 2)),  # Q5_1
    8: (32, 34, (0,)),  # Q8_0
    10: (256, 84, (80, 82)),  # Q2_K
    11: (256, 110, (108,)),  # Q3_K
    12: (256, 144, (0, 2)),  # Q4_K
    13: (256, 176, (0, 2)),  # Q5_K
    14: (256, 210, (208,)),  # Q6_K
    16: (256, 66, (0,)),  # IQ2_XXS
    17: (256, 74, (0,)),  # IQ2_XS
    18: (256, 98, (0,)),  # IQ3_XXS
    19: (256, 50, (0,)),  # IQ1_S
    20: (32, 18, (0,)),  # IQ4_NL
    21: (256, 110, (0,)),  # IQ3_S
    23: (256, 136, (0,)),  # IQ4_XS
    29: (256, 56, ()),  # IQ1_M: the half scale is in the top nibbles of its scale words
    22: (256, 82, (0,)),  # IQ2_S (its tiles are in mmq_id.cuh)
}
IQ1_M = 29
EXACT_WEIGHT_SCALE, EXACT_ACT_SCALE = 2.0**-10, 2.0**-6
# the finest step of a weight at that scale: an eighth of it (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS)
EXACT_UNIT = EXACT_WEIGHT_SCALE / 8 * EXACT_ACT_SCALE
# the shares of the 32-value runs of activations the exact case tries, largest first: a type
# whose values times their scales are large keeps fewer runs, so that the sums stay below
# 2**24 units
EXACT_SHARES = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625)


def row_bytes(qtype: int, k: int) -> int:
    vals, bsz, _ = LAYOUT[qtype]
    return k // vals * bsz


def packed_rows(qtype, shape, k, gen, exact=False):
    """Random valid packed rows uint8 [*shape, row_bytes]: random bytes (every code, scale,
    min, sign and grid entry occurs) with a finite half in each scale and min field, of random
    size and sign, or with ``exact`` 2**-10 in each."""
    vals, bsz, offs = LAYOUT[qtype]
    n, nb = int(np.prod(shape)), k // vals
    raw = torch.randint(
        0, 256, (n, nb, bsz), dtype=torch.uint8, device="cuda", generator=gen
    )

    def scale():
        if exact:
            return torch.full((n, nb), EXACT_WEIGHT_SCALE, device="cuda")
        u = torch.rand(n, nb, generator=gen, device="cuda")
        d = torch.exp(math.log(1e-4) + u * (math.log(1e-3) - math.log(1e-4)))
        return d * (
            1 - 2 * (torch.rand(n, nb, generator=gen, device="cuda") < 0.5).float()
        )

    for o in offs:
        raw[:, :, o : o + 2] = (
            scale().to(torch.float16).view(torch.uint8).view(n, nb, 2)
        )
    if qtype == IQ1_M:
        h = scale().abs().to(torch.float16).view(torch.int16).int()
        for j in range(4):
            b = raw[:, :, 49 + 2 * j].int()
            raw[:, :, 49 + 2 * j] = ((b & 0x0F) | (((h >> (4 * j)) & 0xF) << 4)).to(
                torch.uint8
            )
    return raw.view(*shape, nb * bsz)


def dequant(w, qtype):
    """ggml's fp32 dequantisation of packed rows [..., N, row_bytes] (gguf-py, numpy)."""
    rows = w.reshape(-1, w.shape[-1]).cpu().numpy()
    out = gguf.quants.dequantize(rows, gguf.GGMLQuantizationType(qtype))
    return torch.from_numpy(out).cuda().view(*w.shape[:-1], -1)


def q8_1(x):
    """The activations as the kernel rounds them (quantize_mmq.cuh): a 32 values
    d = amax / 127 in fp32, q = roundf(x / d), and the products use half(d). float64 [T, K]."""
    t, k = x.shape
    xf = x.float().view(t, k // 32, 32)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    # a tensor divisor: torch multiplies by the reciprocal of a Python scalar, which is not
    # the kernel's fp32 division to the last bit (it moves a tie of x / d)
    d = amax / torch.full_like(amax, 127.0)
    ratio = (xf / d).double()
    q = torch.sign(ratio) * torch.floor(ratio.abs() + 0.5)
    q = torch.where(amax > 0, q, torch.zeros_like(q))
    return (q * d.to(torch.float16).double()).view(t, k)


def exact_activations(tokens, k, gen, active=1.0):
    """fp32 [tokens, K], whole steps of 2**-6: one value of +-127 steps a 32 values (their
    Q8_1 scale is then exactly 2**-6) and the rest in -1, 0, 1; with ``active`` below 1 only
    that share of the runs of 32, the others all zero."""
    q = torch.randint(-1, 2, (tokens, k // 32, 32), generator=gen, device="cuda")
    pos = torch.randint(0, 32, (tokens, k // 32, 1), generator=gen, device="cuda")
    sign = 1 - 2 * torch.randint(0, 2, pos.shape, generator=gen, device="cuda")
    q.scatter_(2, pos, 127 * sign)
    if active < 1.0:
        q = q * (torch.rand(pos.shape, generator=gen, device="cuda") < active)
    return (q.float() * EXACT_ACT_SCALE).view(tokens, k)


def exact_activations_for(tokens, k, gen, units):
    """``exact_activations`` with the largest share of active runs for which at least 99 % of
    the outputs keep the sum of their terms' magnitudes below 2**24 units, and that mask.
    ``units(x)`` gives those sums, in units, for activations ``x``."""
    for active in EXACT_SHARES:
        x = exact_activations(tokens, k, gen, active)
        ok = units(x) < 2**24
        if float(ok.double().mean()) > 0.99:
            return x, ok
    raise AssertionError("no share of active runs keeps the sums exact in fp32")
