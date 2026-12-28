# SPDX-License-Identifier: Apache-2.0
#
# Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq),
# Apache-2.0 / CC-BY-4.0, Copyright 2026 Morrowmake: the 2-bit code "t2" (its circular
# streams, windows, multipliers, centre and the order of its value arithmetic) and the
# two-sided Hadamard rotation of a matrix. The packed layout below is SGLang's own.
"""FITQ's 2-bit code as a cold type of a hot/cold checkpoint: the packed matrix.

A matrix W of N rows (outputs) and K columns (inputs) is stored rotated:

    stored = Hout . diag(out signs) . W . diag(in signs) . Hin

with orthonormal Hadamard blocks (Sylvester order) of 128 rows and of ``input_block(K)``
columns, the largest power of two that divides K. The stored matrix is cut into tiles of
16 x 16 values; a tile is one circular stream of sixteen 32-bit words, and a stored value
is ``(q - 126.35546875) * unit * row scale`` in fp32 from left to right, q in 0 .. 255.

``pack`` writes it as uint8 ``[N, K / 4 + 8]``, the bytes of the matrix one after the
other, which is what the kernels read (``kernels/jit/include/sgl_kernel/quantization/
fitq/fitq.cuh``; the checkpoint holds them as they are, nothing is assembled at load):

    N K / 4  the words: tile row, 256 columns, 4 groups of 4 words, 16 tiles, 4 words
    2 N      the row scales, fp16
    4 N      the sum of the values q of every stored row, int32
    N / 8    the out signs, a bit a row (bit i of word w: row 32 w + i; 1: negative)
    16       the header: magic, unit (fp32), input block | 128 << 16, zero
    K / 8    the in signs, a bit a column
    the rest zero

A "row" of that tensor is not a row of the matrix: the bytes of 16 neighbouring rows are
interleaved, and the 128 rows of an output block belong together. A cold tensor holds
whole matrices, one an expert (the down projection) or, once loaded, two (gate, up).

``FITQ_2BIT`` is the type's id in a manifest. Ids from 1000 on are SGLang's own: ggml and
ik_llama.cpp have no such type.
"""

from __future__ import annotations

import math
from typing import Dict, NamedTuple

import torch

FITQ_2BIT = 1020
# type id -> name
FITQ_TYPES: Dict[int, str] = {FITQ_2BIT: "FITQ 2 bits (t2)"}

ROW_BLOCK = 128
CENTRE = 32347 / 256
MAGIC = 0x32515446
_SIDE_BYTES = 8  # a row's share of the bytes behind the codes
_MULTIPLIERS = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)
_MASK = 0xFFFFFFFF
# The input blocks the kernels rotate.
INPUT_BLOCKS = (256, 512, 1024)
# The kernels' int32 sums hold 255 * 255 * this many columns.
MAX_COLUMNS = 32768


class FitqError(ValueError):
    """A matrix that is not one of FITQ's 2-bit code as the kernels read it."""


def row_bytes(k: int) -> int:
    """The last dimension of a packed matrix of ``k`` columns."""
    return k // 4 + _SIDE_BYTES


def columns(row_size: int) -> int:
    """The columns of a packed matrix whose last dimension is ``row_size``."""
    return (row_size - _SIDE_BYTES) * 4


def input_block(k: int) -> int:
    return k & -k


def check_shape(n: int, k: int, name: str = "FITQ matrix") -> None:
    """Refuse a matrix shape the format or the kernels cannot take."""
    if n <= 0 or n % ROW_BLOCK:
        raise FitqError(
            f"{name}: {n} rows; the 2-bit code ties {ROW_BLOCK} rows together, so a "
            f"matrix needs a multiple of {ROW_BLOCK}"
        )
    if k <= 0 or input_block(k) not in INPUT_BLOCKS:
        raise FitqError(
            f"{name}: {k} columns; the kernels rotate input blocks of "
            f"{', '.join(map(str, INPUT_BLOCKS))} values (the largest power of two that "
            "divides the columns)"
        )
    if k > MAX_COLUMNS:
        raise FitqError(
            f"{name}: {k} columns; the kernels' integer sums hold at most {MAX_COLUMNS}"
        )
    if _Parts(n, k).used > n * row_bytes(k):
        raise FitqError(
            f"{name}: {n} rows are too few to carry the side data of {k} columns"
        )


class _Parts:
    """Where the parts of a packed matrix start (bytes)."""

    def __init__(self, n: int, k: int):
        self.scales = n * k // 4
        self.sums = self.scales + 2 * n
        self.out_signs = self.sums + 4 * n
        self.header = self.out_signs + n // 8
        self.in_signs = self.header + 16
        self.used = self.in_signs + k // 8


class Matrix(NamedTuple):
    """The parts of packed matrices ``[..., N, K / 4 + 8]``, the words in FITQ's own order."""

    words: torch.Tensor  # int64 [..., N / 16, K / 16, 16], values below 2 ** 32
    row_scale: torch.Tensor  # fp16 [..., N]
    row_sum: torch.Tensor  # int32 [..., N]
    out_signs: torch.Tensor  # bool [..., N], True: negative
    in_signs: torch.Tensor  # bool [..., K]
    unit: torch.Tensor  # fp32 [...]


def _bytes_of(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


def _pack_bits(flags: torch.Tensor) -> torch.Tensor:
    """bool [.., n] -> uint8 [.., n / 8], bit i of byte b = flag 8 b + i (the bytes of
    little-endian words)."""
    shifts = torch.arange(8, device=flags.device)
    return (flags.reshape(*flags.shape[:-1], -1, 8).long() << shifts).sum(-1).byte()


def _unpack_bits(data: torch.Tensor) -> torch.Tensor:
    shifts = torch.arange(8, device=data.device)
    return ((data.long().unsqueeze(-1) >> shifts) & 1).bool().flatten(-2)


def decode_words(words: torch.Tensor) -> torch.Tensor:
    """uint8 [..., 256]: the values q of tiles, row-major, from their words int64 [..., 16]
    (FITQ's FORMAT.md, sections 6.1 and 6.2). Step t = 4 row + s reads the 32 stream bits
    that end before bit 8 (t + 1): the word of its row and the word before."""
    before = words.roll(1, -1)
    out = []
    for s, multiplier in enumerate(_MULTIPLIERS):
        window = (
            words
            if s == 3
            else ((before << (8 + 8 * s)) | (words >> (24 - 8 * s))) & _MASK
        )
        r = (window * multiplier) & _MASK
        out.append(((r & 0x87878787) * 0x11 + r) & _MASK)
    steps = torch.stack(out, -1)  # [..., 16 rows, 4 steps]
    shifts = torch.arange(0, 32, 8, device=words.device)
    values = (steps.unsqueeze(-1) >> shifts) & 255
    return values.to(torch.uint8).flatten(-3)


def values(words: torch.Tensor) -> torch.Tensor:
    """uint8 [..., N, K]: the stored values q of a matrix from its words [..., N / 16,
    K / 16, 16]."""
    q = decode_words(words)
    *lead, tile_rows, tiles, _ = q.shape
    q = q.view(*lead, tile_rows, tiles, 16, 16).transpose(-3, -2)
    return q.reshape(*lead, tile_rows * 16, tiles * 16)


def pack(
    words: torch.Tensor,
    row_scale: torch.Tensor,
    out_signs: torch.Tensor,
    in_signs: torch.Tensor,
    unit: float,
) -> torch.Tensor:
    """uint8 [N, K / 4 + 8] from one matrix in FITQ's own parts: ``words`` int64
    [N / 16, K / 16, 16] (values below 2 ** 32), ``row_scale`` fp16 [N], the signs bool
    [N] and [K] (True: negative), the record's ``unit``."""
    tile_rows, tiles, _ = words.shape
    n, k = 16 * tile_rows, 16 * tiles
    check_shape(n, k)
    if row_scale.dtype != torch.float16 or row_scale.shape != (n,):
        raise FitqError(f"row scales must be fp16 [{n}]")
    if out_signs.shape != (n,) or in_signs.shape != (k,):
        raise FitqError(f"signs must be [{n}] and [{k}]")
    device = words.device
    codes = words.view(tile_rows, k // 256, 16, 4, 4).transpose(2, 3).reshape(-1)
    codes = torch.where(codes >= 1 << 31, codes - (1 << 32), codes).to(torch.int32)
    sums = values(words).sum(-1, dtype=torch.int32)
    header = torch.zeros(4, dtype=torch.int32, device=device)
    header[0] = MAGIC
    header[1:2] = torch.tensor([unit], dtype=torch.float32, device=device).view(
        torch.int32
    )
    header[2] = input_block(k) | ROW_BLOCK << 16
    parts = [codes, row_scale, sums]
    data = [_bytes_of(p) for p in parts] + [
        _pack_bits(out_signs),
        _bytes_of(header),
        _pack_bits(in_signs),
    ]
    out = torch.zeros(n * row_bytes(k), dtype=torch.uint8, device=device)
    flat = torch.cat([d.view(-1) for d in data])
    out[: flat.numel()] = flat
    return out.view(n, row_bytes(k))


def unpack(packed: torch.Tensor) -> Matrix:
    """The parts of packed matrices uint8 [..., N, K / 4 + 8]; nothing is checked."""
    *lead, n, size = packed.shape
    k = columns(size)
    at = _Parts(n, k)
    flat = packed.reshape(*lead, -1)

    def part(start, length, dtype):
        return flat[..., start : start + length].contiguous().view(dtype)

    codes = part(0, at.scales, torch.int32).long() & _MASK
    codes = codes.view(*lead, n // 16, k // 256, 4, 16, 4).transpose(-3, -2)
    return Matrix(
        words=codes.reshape(*lead, n // 16, k // 16, 16),
        row_scale=part(at.scales, 2 * n, torch.float16),
        row_sum=part(at.sums, 4 * n, torch.int32),
        out_signs=_unpack_bits(part(at.out_signs, n // 8, torch.uint8)),
        in_signs=_unpack_bits(part(at.in_signs, k // 8, torch.uint8)),
        unit=part(at.header + 4, 4, torch.float32)[..., 0],
    )


def rotate(x: torch.Tensor, block: int) -> torch.Tensor:
    """Orthonormal Hadamard blocks of ``block`` values along the last axis, the stages in
    the ascending order of the index bits and the norm last, as every kernel runs them:
    in fp32 this gives the kernels' bits."""
    shape = x.shape
    x = x.reshape(-1, block)
    h = 1
    while h < block:
        x = x.view(-1, block // (2 * h), 2, h)
        a, b = x[:, :, 0], x[:, :, 1]
        x = torch.stack([a + b, a - b], 2).view(-1, block)
        h *= 2
    return (x * (1.0 / math.sqrt(block))).view(shape)


def dequantize(packed: torch.Tensor, stored: bool = False) -> torch.Tensor:
    """fp32 [..., N, K] from packed matrices. ``stored``: the rotated matrix, bit for bit
    what FITQ's reference decoder gives; else W itself (rotated back in fp64)."""
    m = unpack(packed)
    centred = values(m.words).float() - CENTRE
    out = centred * m.unit[..., None, None] * m.row_scale.float()[..., None]
    if stored:
        return out
    k = out.shape[-1]
    out = rotate(out.double(), input_block(k))
    out = torch.where(m.in_signs.unsqueeze(-2), -out, out)
    out = rotate(out.transpose(-1, -2), ROW_BLOCK).transpose(-1, -2)
    return torch.where(m.out_signs.unsqueeze(-1), -out, out).float()


def in_signs(packed: torch.Tensor) -> torch.Tensor:
    """The bytes of the in signs of packed matrices: uint8 [..., K / 8]."""
    *lead, n, size = packed.shape
    at = _Parts(n, columns(size))
    return packed.reshape(*lead, -1)[..., at.in_signs : at.used]


def check(packed: torch.Tensor, name: str) -> None:
    """Refuse packed matrices uint8 [experts, N, K / 4 + 8] the kernels would read wrong:
    another header, a unit or a row scale that is no scale, bytes where there must be
    none, or a row sum that is not the sum of the row's values (every value is decoded,
    an expert at a time)."""
    experts, n, size = packed.shape
    k = columns(size)
    check_shape(n, k, name)
    at = _Parts(n, k)
    flat = packed.reshape(experts, -1)
    header = flat[:, at.header : at.header + 16].contiguous().view(torch.int32)
    want = input_block(k) | ROW_BLOCK << 16
    if (header[:, 0] != MAGIC).any():
        raise FitqError(
            f"{name}: no FITQ 2-bit matrix of {n} x {k} (its header's magic is missing)"
        )
    if (header[:, 2] != want).any() or header[:, 3].any():
        raise FitqError(
            f"{name}: rotation blocks other than {input_block(k)} columns and "
            f"{ROW_BLOCK} rows"
        )
    if flat[:, at.used :].any():
        raise FitqError(f"{name}: bytes behind the side data that are not zero")
    for e in range(experts):
        m = unpack(packed[e])
        if not (torch.isfinite(m.unit) and m.unit > 0):
            raise FitqError(f"{name}: expert {e}: the unit is not a positive number")
        scale = m.row_scale.float() * m.unit  # what the kernels multiply with
        if not torch.isfinite(scale).all() or (scale == 0).any():
            raise FitqError(
                f"{name}: expert {e}: a row scale that is zero or no number"
            )
        # 512 rows at a time: a value takes 32 bytes on its way to a byte
        sums = [values(words).sum(-1, dtype=torch.int32) for words in m.words.split(32)]
        if (torch.cat(sums) != m.row_sum).any():
            raise FitqError(
                f"{name}: expert {e}: a row sum that is not the sum of the row's values"
            )
