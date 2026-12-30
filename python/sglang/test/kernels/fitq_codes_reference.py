# SPDX-License-Identifier: Apache-2.0
#
# Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq),
# Apache-2.0 / CC-BY-4.0, Copyright 2026 Morrowmake: how the codes of FITQ 2.0 give their
# values.
"""Reference of the launches for experts in FITQ 2.0's codes, in torch ops that round where
the kernels round: the expected bits, not a tolerance. The rotated activations, the rows'
way back and the SwiGLU are ``fitq_reference.py``'s; here is what depends on the code: the
values of a tile, a packed matrix of random words, and the rotated rows of a product.
Written from the format's rules, step by step, not from the kernels' ``code_place``."""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch

from sglang.srt.model_loader import fitq
from sglang.srt.model_loader.fitq_codes import (
    CODE_MAGIC,
    FITQ_CODES,
    FOUR_NIBBLES,
    MULTIPLIERS,
    NIBBLE,
    THREE_LEVELS,
    THREE_NIBBLES,
    TWO_BITS,
    TWO_NIBBLES,
    FitqCode,
)

_M32 = 0xFFFFFFFF


def _plain_bits(words: torch.Tensor, code: FitqCode, step: int) -> torch.Tensor:
    """int64 [..., 4]: the plain bits of a step's four values, a byte each in the format.
    Eight steps share code.plain words: bit p of value v is a bit of byte v."""
    lanes = words[..., code.coded_words :]
    first, s = code.plain * (step // 8), step % 8
    if code.plain == 3 and s >= 6:
        # the bits 6 and 7 of the three words' bytes, low bits first
        if s == 6:
            low, high = lanes[..., first] >> 6 & 0x03030303, lanes[..., first + 1] >> 6
            packed = low | (high & 0x01010101) << 2
        else:
            low, high = lanes[..., first + 1] >> 7 & 0x01010101, lanes[..., first + 2]
            packed = low | (high >> 6 & 0x03030303) << 1
    else:
        a_word = 8 // code.plain
        mask = ((1 << code.plain) - 1) * 0x01010101
        packed = lanes[..., first + s // a_word] >> code.plain * (s % a_word) & mask
    return torch.stack([packed >> 8 * v & 255 for v in range(4)], -1)


def tile_values(words: torch.Tensor, code: FitqCode) -> torch.Tensor:
    """uint8 [..., 256]: the values q of tiles, row-major, from int64 [..., code.words]."""
    ring = 32 * code.coded_words
    out = []
    for t in range(code.steps):
        end = (t + 1) * code.bits  # the window's end in the stream, high bit first
        x = torch.zeros_like(words[..., 0])
        for at in range(end - code.window, end):
            bit = at % ring
            x = x << 1 | words[..., bit // 32] >> (31 - bit % 32) & 1
        a, b = (x * m[t % 4] & _M32 for m in MULTIPLIERS)
        nibbles = lambda v, i: v >> 4 * i & 15  # noqa: E731
        q = []
        for v in range(code.values):
            byte, part = v % 4, v // 4
            if code.rule in (TWO_BITS, THREE_LEVELS):
                q.append(a >> 8 * byte + 2 * part & 3)
                if code.rule == THREE_LEVELS:
                    q[-1] = (q[-1] + 1) // 2
            elif code.rule == NIBBLE:
                q.append(nibbles(a, 2 * byte + part))
            elif code.rule == TWO_NIBBLES:
                of = b if part else a
                q.append(nibbles(of, 2 * byte) + nibbles(of, 2 * byte + 1))
            else:
                both = nibbles(a, 2 * byte) + nibbles(a, 2 * byte + 1)
                q.append(both + nibbles(b, 2 * byte))
                if code.rule == FOUR_NIBBLES:
                    q[-1] = q[-1] + nibbles(b, 2 * byte + 1)
        q = torch.stack(q, -1)
        assert code.rule in (TWO_BITS, THREE_LEVELS, NIBBLE, TWO_NIBBLES) or (
            code.rule in (THREE_NIBBLES, FOUR_NIBBLES) and code.values == 4
        )
        if code.plain:
            q = code.scale * q + code.plain_scale * _plain_bits(words, code, t)
        out.append(q)
    return torch.cat(out, -1).to(torch.uint8)


class CodeMatrix(NamedTuple):
    """A matrix in the format's own parts."""

    code: FitqCode
    words: torch.Tensor  # int64 [N / 16, K / 16, code.words], values below 2 ** 32
    row_scale: torch.Tensor  # fp32 [N]
    out_signs: torch.Tensor  # bool [N], True: negative
    in_signs: torch.Tensor  # bool [K]
    unit: float

    def values(self) -> torch.Tensor:
        """uint8 [N, K]."""
        tile_rows, tiles, _ = self.words.shape
        q = tile_values(self.words, self.code).view(tile_rows, tiles, 16, 16)
        return q.transpose(1, 2).reshape(16 * tile_rows, 16 * tiles)

    def stored(self) -> torch.Tensor:
        """fp64 [N, K]: the rotated matrix."""
        scale = self.row_scale.double() * torch.tensor(self.unit).double()
        return (self.values().double() - self.code.centre) * scale[:, None]

    def pack(self) -> torch.Tensor:
        """uint8 [N, row bytes], as the kernels read it (fitq_codes.cuh has the layout)."""
        code, (tile_rows, tiles, _) = self.code, self.words.shape
        n, k, whole = 16 * tile_rows, 16 * tiles, code.words // 4 * 4
        steps = self.words.view(tile_rows, k // 256, 16, code.words)
        parts = [steps[..., i : i + 4].flatten(2) for i in range(0, whole, 4)]
        if whole < code.words:
            parts.append(steps[..., whole:].flatten(2))
        words = torch.cat(parts, -1).reshape(-1)
        words = torch.where(words >= 1 << 31, words - (1 << 32), words).int()
        header = torch.zeros(4, dtype=torch.int32, device=words.device)
        header[0] = CODE_MAGIC
        header[1] = torch.tensor(self.unit, dtype=torch.float32).view(torch.int32)
        header[2] = fitq.input_block(k) | fitq.ROW_BLOCK << 16
        header[3] = code.type_id
        parts = [
            words,
            self.row_scale,
            self.values().sum(-1, dtype=torch.int32),
            fitq._pack_bits(self.out_signs),
            header,
            fitq._pack_bits(self.in_signs),
        ]
        data = torch.cat([p.contiguous().view(torch.uint8) for p in parts])
        out = data.new_zeros(n * code.row_bytes(k))
        out[: data.numel()] = data
        return out.view(n, -1)


def random_matrix(
    type_id: int,
    n: int,
    k: int,
    gen: torch.Generator,
    in_signs: Optional[torch.Tensor] = None,
) -> CodeMatrix:
    """Random words (all are legal), scales of both signs, random signs."""
    code, on = FITQ_CODES[type_id], {"generator": gen, "device": gen.device}
    words = torch.randint(0, 1 << 32, (n // 16, k // 16, code.words), **on)
    scale = torch.rand(n, **on) * 0.02 + 0.005
    if in_signs is None:
        in_signs = torch.rand(k, **on) < 0.5
    return CodeMatrix(
        code,
        words,
        torch.where(torch.rand(n, **on) < 0.1, -scale, scale),
        torch.rand(n, **on) < 0.5,
        in_signs,
        code.default_unit,
    )


def rotated_rows(codes: torch.Tensor, scale: torch.Tensor, m: CodeMatrix):
    """fp32 [rows, N]: 8-bit activations int32 [rows, K] with their scales fp32 [rows]
    through one matrix, still rotated: twice the centred sum is a whole number, rounded
    once to fp32."""
    q = m.values()
    sums = (codes.double() @ q.double().T).long()
    twice = 2 * sums - m.code.twice_centre * codes.sum(-1, keepdim=True).long()
    unit = torch.tensor(m.unit, dtype=torch.float32, device=scale.device)
    return twice.float() * 0.5 * scale[:, None] * (m.row_scale * unit)
