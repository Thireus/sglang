"""Random packed rows of every GGUF type the MoE kernels serve, as the kernels read them.

``kernel_rows`` builds valid packed rows of a type on the GPU: random bytes (every
code, sub-block scale, sign and table entry occurs) with a finite scale of random
size and sign in each scale field. The kernels' outputs on such rows are finite, so
two kernels can be compared bit for bit on them. ggml's classic types come from
``gguf_classic_reference.packed_rows``; ik_llama.cpp's types are laid out here as
the vector and MMQ kernels take them (``GGUF_MOE_VEC_IK_TYPES``: a row header and
whole steps of 256 values; the row-group formats as the loader regroups them).

``RECIPE_ORDER`` lists the types by their use on routed experts in published
GGUF recipes, most used first, then every other type: a test that walks it reaches
the types people run before the rest.
"""

from __future__ import annotations

import math

import torch

from sglang.kernels.ops.moe.gguf_moe_vec import GGUF_MOE_VEC_IK_TYPES
from sglang.test.kernels.gguf_classic_reference import LAYOUT as CLASSIC_LAYOUT
from sglang.test.kernels.gguf_classic_reference import packed_rows as classic_rows

# ik types without a row header: a half scale at the start of every block of this many
# values (the K family and Q8_K_R8: 256; Q6_0: 32). The other ik types carry one scale
# a row, in the row header: a half (2 bytes) or a float (4 or 8 bytes of header).
_BLOCK_SCALE_VALUES = {133: 32, 137: 256, 138: 256, 139: 256, 140: 256, 141: 256, 399: 256}  # fmt: skip
# Q8_K_R16 has no row header either: a float scale at the start of every 256 values
_BLOCK_FLOAT_VALUES = {397: 256}
# a ternary weight is its row scale times -1, 0 or 1: scales of the size of a weight
_TERNARY = (134, 135)
# Q2_0 and PQ2_0: such values with a half scale at the start of every block of 64 or 128
_TERNARY += (42, 142)
_BLOCK_SCALE_VALUES.update({42: 64, 142: 128})

KERNEL_TYPES = (*CLASSIC_LAYOUT, *GGUF_MOE_VEC_IK_TYPES)
# the Gyro trellis types: a half scale at the start of every block of 128 values, times
# values of the size of 1, so scales of the size of a weight as well
_GYRO = (162, 163, 164, 165, 166, 167)
_BLOCK_SCALE_VALUES |= {t: 128 for t in _GYRO}
_TERNARY += _GYRO
# IQ4_KS, IQ3_K, IQ2_K, IQ3_KT, IQ2_KT, IQ1_M_R4, IQ5_K, IQ5_KS, IQ1_KT, IQ4_KT, IQ4_NL,
# IQ4_XS, IQ6_K, Q8_0, IQ1_S_R4, IQ2_KS, IQ1_S, IQ2_KL, IQ2_XS
_RECIPE_TYPES = (144, 138, 137, 154, 153, 229, 140, 152, 158, 155, 20, 23, 141, 8, 219, 145, 19, 157, 17)  # fmt: skip
RECIPE_ORDER = _RECIPE_TYPES + tuple(t for t in KERNEL_TYPES if t not in _RECIPE_TYPES)


def kernel_row_bytes(qtype: int, k: int) -> int:
    """Bytes of one packed row of ``k`` values as the kernels read it."""
    qtype = int(qtype)
    if qtype in CLASSIC_LAYOUT:
        values, block, _ = CLASSIC_LAYOUT[qtype]
        return k // values * block
    meta, block, _ = GGUF_MOE_VEC_IK_TYPES[qtype]
    return meta + k // 256 * block


def kernel_rows(qtype: int, shape: tuple, k: int, gen: torch.Generator) -> torch.Tensor:
    """Random valid packed rows uint8 [*shape, row_bytes] on the GPU (``gen`` is a CUDA
    generator); ``k`` values a row, whole steps of 256."""
    qtype = int(qtype)
    if qtype in CLASSIC_LAYOUT:
        return classic_rows(qtype, shape, k, gen)
    meta = GGUF_MOE_VEC_IK_TYPES[qtype][0]
    rb = kernel_row_bytes(qtype, k)
    n = math.prod(shape)
    raw = torch.randint(
        0, 256, (n, rb), dtype=torch.uint8, device="cuda", generator=gen
    )
    values = _BLOCK_SCALE_VALUES.get(qtype, _BLOCK_FLOAT_VALUES.get(qtype))
    blocks = k // values if values else 1
    if qtype == 39:  # MXFP4: an E8M0 exponent (2^-17 to 2^-7) before 16 bytes of codes
        e = torch.randint(111, 122, (n, rb // 17), device="cuda", generator=gen)
        raw.view(n, rb // 17, 17)[..., 0] = e.to(torch.uint8)
        return raw.view(*shape, rb)
    if qtype in _TERNARY:
        lo, hi = 1e-2, 1e-1
    elif meta >= 4:  # a value times its sub-block scale reaches 16,000 there
        lo, hi = 1e-5, 1e-4
    else:
        lo, hi = 1e-4, 1e-3
    u = torch.rand(n * blocks, generator=gen, device="cuda")
    d = torch.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
    d = d * (
        1 - 2 * (torch.rand(n * blocks, generator=gen, device="cuda") < 0.5).float()
    )
    if qtype in _BLOCK_FLOAT_VALUES:
        scales = d.float().view(torch.uint8).view(n, blocks, 4)
        raw.view(n, blocks, rb // blocks)[..., 0:4] = scales
    elif values:
        half = d.to(torch.float16).view(torch.uint8).view(n, blocks, 2)
        raw.view(n, blocks, rb // blocks)[..., 0:2] = half
    elif meta >= 4:
        raw[:, 0:4] = d.float().view(torch.uint8).view(n, 4)
    else:
        raw[:, 0:2] = d.to(torch.float16).view(torch.uint8).view(n, 2)
    return raw.view(*shape, rb)
