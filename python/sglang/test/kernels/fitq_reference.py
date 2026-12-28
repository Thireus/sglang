# SPDX-License-Identifier: Apache-2.0
#
# Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq),
# Apache-2.0 / CC-BY-4.0, Copyright 2026 Morrowmake.
"""Reference of the launches for experts in FITQ's 2-bit code (kernels/ops/moe/fitq_moe.py),
in torch ops that round where the kernels round: except for the SwiGLU the expected bits,
not a tolerance. The values q come from model_loader/fitq.py, which its own test compares
with the format's test vectors."""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch

from sglang.srt.model_loader import fitq

UNIT = 0.01878814958035946  # what FITQ's converter writes for the code


def random_matrices(
    experts: int,
    n: int,
    k: int,
    gen: torch.Generator,
    in_signs: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """uint8 [experts, n, k / 4 + 8]: random words (every word is a legal stream), scales
    of both signs, random out signs, and the given in signs or random ones a matrix."""
    device = gen.device
    out = []
    for _ in range(experts):
        words = torch.randint(
            0, 1 << 32, (n // 16, k // 16, 16), generator=gen, device=device
        )
        scale = torch.rand(n, generator=gen, device=device) * 0.02 + 0.005
        minus = torch.rand(n, generator=gen, device=device) < 0.1
        signs = in_signs
        if signs is None:
            signs = torch.rand(k, generator=gen, device=device) < 0.5
        out.append(
            fitq.pack(
                words,
                torch.where(minus, -scale, scale).half(),
                torch.rand(n, generator=gen, device=device) < 0.5,
                signs,
                UNIT,
            )
        )
    return torch.stack(out)


def random_layer(experts: int, inter: int, hidden: int, gen: torch.Generator):
    """(w13, w2) of a layer: every gate and up matrix with the same in signs."""
    signs = torch.rand(hidden, generator=gen, device=gen.device) < 0.5
    gate, up = (
        random_matrices(experts, inter, hidden, gen, in_signs=signs) for _ in range(2)
    )
    return torch.cat([gate, up], 1), random_matrices(experts, hidden, inter, gen)


class Rows(NamedTuple):
    codes: torch.Tensor  # int32 [rows, K], signed
    scale: torch.Tensor  # fp32 [rows]


def activations(x: torch.Tensor, in_signs: torch.Tensor) -> Rows:
    """The rotated 8-bit rows of ``x`` [rows, K] (fp32) for in signs bool [K] or [rows, K]."""
    x = torch.where(in_signs, -x.float(), x.float())
    x = fitq.rotate(x, fitq.input_block(x.shape[-1]))
    peak = x.abs().amax(-1, keepdim=True).clamp_min(1e-8)
    # tensors on both sides: torch divides by a scalar with a multiplication
    most = torch.full_like(peak, 127.0)
    codes = torch.round(x * (most / peak)).clamp(-127, 127).to(torch.int32)
    return Rows(codes, (peak / most)[..., 0])


def rotated_rows(act: Rows, packed: torch.Tensor) -> torch.Tensor:
    """fp32 [rows, N]: every activation row through one matrix, still rotated."""
    m = fitq.unpack(packed)
    q = fitq.values(m.words)
    sums = (act.codes.double() @ q.double().T).to(torch.int64)
    total = act.codes.sum(-1, keepdim=True, dtype=torch.int64)
    # the kernels' fused multiply-add, whose exact value a double holds
    v = (sums - 126 * total).float().double() - 0.35546875 * total.float().double()
    return v.float() * act.scale[:, None] * (m.row_scale.float() * m.unit)


def rows(rotated: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
    """bf16 [rows, N] from the rotated rows of one matrix."""
    signs = fitq.unpack(packed).out_signs
    y = fitq.rotate(rotated, fitq.ROW_BLOCK)
    return torch.where(signs, -y, y).bfloat16()


def swiglu(h: torch.Tensor, limit: Optional[float]) -> torch.Tensor:
    """fp64 [rows, dim] of the clamped SwiGLU of ``h`` [rows, 2 * dim] (gate, up)."""
    gate, up = h.double().chunk(2, -1)
    if limit is not None:
        gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
    return gate * torch.sigmoid(gate) * up


def error_bound(act: Rows, packed: torch.Tensor) -> torch.Tensor:
    """fp64 [rows, N]: the most the 8-bit activations can move a rotated output value,
    half a step of each activation times the stored weights' magnitudes."""
    weight = fitq.dequantize(packed, stored=True).double().abs().sum(-1)
    return 0.5 * act.scale.double()[:, None] * weight
