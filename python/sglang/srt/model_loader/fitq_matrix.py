# SPDX-License-Identifier: Apache-2.0
#
# Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq),
# Apache-2.0 / CC-BY-4.0, Copyright 2026 Morrowmake: the fifteen codes of FITQ 2.0 (their
# circular streams, windows, multipliers, value rules, plain bits and centres, the order of
# their value arithmetic) and the two-sided Hadamard rotation of a matrix. The packed layout
# below is SGLang's own.
"""The packed matrices of a hot/cold checkpoint's FITQ types: 0.5 to 6 bits a value.

Every function takes the type's id in a manifest: a code of FITQ 2.0 (``fitq_codes.py``,
1102 to 1124) or FITQ 1.0's 2-bit code (1020), whose matrices are ``fitq.py``'s, byte for
byte; that module does its work. What follows is about the codes of 2.0.

A matrix W of N rows (outputs) and K columns (inputs) is stored rotated:

    stored = Hout . diag(out signs) . W . diag(in signs) . Hin

with orthonormal Hadamard blocks (Sylvester order) of 128 rows and of ``input_block``
columns: 128, 256, 512 or 1024, the matrix says which. The stored matrix is cut into tiles
of 16 x 16 values, each ``FitqCode.words`` words of 32 bits, and a stored value is
``(q - centre) * unit * row scale`` in fp32 from left to right.

``pack`` writes uint8 ``[N, K * bits / 8 + 12]``, the bytes of the matrix one after the other,
which is what the kernels read (``kernels/jit/include/sgl_kernel/quantization/fitq/
fitq_codes.cuh`` has the same layout):

    N K bits / 8  the words: tile row, 256 columns, groups of 4 words, 16 tiles, 4 words;
                  the last group has 2 words at 0.75, 1.25 and 1.75 bits
    4 N           the row scales, fp32
    4 N           the sum of the values q of every stored row, int32
    N / 8         the out signs, a bit a row (bit i of word w: row 32 w + i; 1: negative)
    16            the header: magic, unit (fp32), input block | 128 << 16, the type's id
    K / 8         the in signs, a bit a column
    the rest      zero

A "row" of that tensor is not a row of the matrix. A cold tensor holds whole matrices, one
an expert (the down projection) or, once loaded, two (gate, up).

FITQ's own files have the tiles by columns first, ``[K / 16, N / 16, words]``:
``pack(type, streams.long().transpose(0, 1), s_row, ...)`` takes them.
"""

from __future__ import annotations

import math
from typing import Dict, NamedTuple, Optional, Union

import torch

from sglang.srt.model_loader import fitq
from sglang.srt.model_loader.fitq import (
    FITQ_2BIT,
    FITQ_TYPES,
    MAX_COLUMNS,
    ROW_BLOCK,
    FitqError,
    _bytes_of,
    _pack_bits,
    _unpack_bits,
)
from sglang.srt.model_loader.fitq_codes import (
    CODE_MAGIC,
    CODE_SIDE_BYTES,
    FITQ_CODE_IDS,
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

# type id -> name, every FITQ type a cold tensor can have
FITQ_COLD_TYPES: Dict[int, str] = {
    **FITQ_TYPES,
    **{i: f"FITQ {c.bits_per_value:g} bits ({c.name})" for i, c in FITQ_CODES.items()},
}
INPUT_BLOCKS = (128, 256, 512, 1024)
# FITQ 1.0's codes. 2.0 refuses them, and three of its rates have other formulas now.
OLD_NAMES = ("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6")
_SMALLEST_NORMAL = 2.0**-126
_MASK = 0xFFFFFFFF


def code_of(code: Union[int, str]) -> FitqCode:
    """A code of FITQ 2.0 by its type id or its name; anything else is refused."""
    found = FITQ_CODES.get(FITQ_CODE_IDS.get(code, code))
    if found is not None:
        return found
    if code in OLD_NAMES:
        raise FitqError(
            f"{code!r} is a code of FITQ 1.0, which 2.0 replaced; only t2 is served, as "
            f"type {FITQ_2BIT}"
        )
    raise FitqError(
        f"no FITQ 2.0 code is {code!r}; the codes are "
        f"{', '.join(f'{c.name} ({i})' for i, c in FITQ_CODES.items())}"
    )


def row_bytes(ggml_type: int, k: int) -> int:
    """The last dimension of a packed matrix of ``k`` columns."""
    if ggml_type == FITQ_2BIT:
        return fitq.row_bytes(k)
    return code_of(ggml_type).row_bytes(k)


def columns(ggml_type: int, row_size: int) -> int:
    """The columns of a packed matrix whose last dimension is ``row_size``."""
    if ggml_type == FITQ_2BIT:
        return fitq.columns(row_size)
    code = code_of(ggml_type)
    k = (row_size - CODE_SIDE_BYTES) // (4 * code.words) * 256
    if k <= 0 or code.row_bytes(k) != row_size:
        raise FitqError(f"no {code.name} matrix has {row_size} bytes a row")
    return k


def check_shape(ggml_type: int, n: int, k: int, name: str = "FITQ matrix") -> None:
    """Refuse a matrix shape the format or the kernels cannot take."""
    if ggml_type == FITQ_2BIT:
        fitq.check_shape(n, k, name)
        return
    code = code_of(ggml_type)
    if n <= 0 or n % ROW_BLOCK:
        raise FitqError(
            f"{name}: {n} rows; {code.name} ties {ROW_BLOCK} rows together, so a matrix "
            f"needs a multiple of {ROW_BLOCK}"
        )
    if k <= 0 or k % 256:
        raise FitqError(
            f"{name}: {k} columns; a matrix needs a multiple of 256, the columns its "
            "words are grouped by"
        )
    if k > MAX_COLUMNS:
        raise FitqError(
            f"{name}: {k} columns; the kernels' integer sums hold at most {MAX_COLUMNS}"
        )
    if _Parts(code, n, k).used > n * code.row_bytes(k):
        raise FitqError(
            f"{name}: {n} rows are too few to carry the side data of {k} columns"
        )


class _Parts:
    """Where the parts of a packed matrix start (bytes)."""

    def __init__(self, code: FitqCode, n: int, k: int):
        self.scales = n * (k // 256) * 4 * code.words
        self.sums = self.scales + 4 * n
        self.out_signs = self.sums + 4 * n
        self.header = self.out_signs + n // 8
        self.in_signs = self.header + 16
        self.used = self.in_signs + k // 8


def _parts(ggml_type: int, n: int, row_size: int):
    """The places of the parts, of either family."""
    k = columns(ggml_type, row_size)
    if ggml_type == FITQ_2BIT:
        return fitq._Parts(n, k)
    return _Parts(code_of(ggml_type), n, k)


class Matrix(NamedTuple):
    """The parts of packed matrices ``[..., N, row bytes]``, the words tile by tile."""

    words: torch.Tensor  # int64 [..., N / 16, K / 16, words], values below 2 ** 32
    row_scale: torch.Tensor  # fp32 [..., N] (fp16 of the type 1020)
    row_sum: torch.Tensor  # int32 [..., N]
    out_signs: torch.Tensor  # bool [..., N], True: negative
    in_signs: torch.Tensor  # bool [..., K]
    unit: torch.Tensor  # fp32 [...]
    input_block: torch.Tensor  # int32 [...]


def _nibble_sums(a: torch.Tensor) -> torch.Tensor:
    return a - 15 * ((a >> 4) & 0x0F0F0F0F)


def _coded_values(code: FitqCode, words: torch.Tensor) -> torch.Tensor:
    """int64 [..., 64]: the coded parts of a tile's values, four a register, from its coded
    words. Step t reads the ``window`` stream bits that end before bit (t + 1) * bits."""
    steps = torch.arange(code.steps, device=words.device)
    end = (steps + 1) * code.bits
    now = (end - 1) // 32
    before = (now - 1) % code.coded_words
    # the top bits of ``before`` can fall out on the left: only 32 of the 64 are looked at
    x = (words[..., before] << 32 | words[..., now]) >> (-end % 32)
    x = x & ((1 << code.window) - 1)
    factors = torch.tensor(MULTIPLIERS, device=words.device)
    a, b = ((x * factors[i, steps % 4]) & _MASK for i in (0, 1))
    if code.rule == TWO_BITS:
        out = [(a >> 2 * i) & 0x03030303 for i in range(4)]
    elif code.rule == THREE_LEVELS:
        a = a - ((a >> 1) & 0x55555555)
        out = [(a >> 2 * i) & 0x03030303 for i in range(4)]
    elif code.rule == NIBBLE:
        out = [(a >> 4 * i) & 0x0F0F0F0F for i in range(2)]
    elif code.rule == TWO_NIBBLES:
        out = [_nibble_sums(y) for y in (a, b)[: code.values // 4]]
    elif code.rule == THREE_NIBBLES:
        out = [_nibble_sums(a) + (b & 0x0F0F0F0F)]
    else:
        assert code.rule == FOUR_NIBBLES
        out = [_nibble_sums(a) + _nibble_sums(b)]
    return torch.stack(out, -1).flatten(-2)


def _plain_values(code: FitqCode, words: torch.Tensor) -> torch.Tensor:
    """int64 [..., 64]: the plain bits of a tile's values, four a register, from its plain
    words (codes of 4 values a step)."""
    t = torch.arange(64, device=words.device)
    if code.plain != 3:
        a_word = 8 // code.plain
        mask = ((1 << code.plain) - 1) * 0x01010101
        return (words[..., t // a_word] >> (t % a_word * code.plain)) & mask
    # eight steps in three words, the last two of them in pieces
    u, v, w = words.unflatten(-1, (8, 3)).unbind(-1)
    whole = [(y >> s) & 0x07070707 for y in (u, v, w) for s in (0, 3)]
    sixth = ((u >> 6) & 0x03030303) | ((v >> 4) & 0x04040404)
    seventh = ((v >> 7) & 0x01010101) | ((w >> 5) & 0x06060606)
    return torch.stack([*whole, sixth, seventh], -1).flatten(-2)


def decode_words(ggml_type: int, words: torch.Tensor) -> torch.Tensor:
    """uint8 [..., 256]: the values q of tiles, row-major, from their words int64
    [..., words of a tile] (FITQ's FORMAT.md, sections 2.1 and 3)."""
    if ggml_type == FITQ_2BIT:
        return fitq.decode_words(words)
    code = code_of(ggml_type)
    q = code.scale * _coded_values(code, words[..., : code.coded_words])
    if code.plain:
        q = q + code.plain_scale * _plain_values(code, words[..., code.coded_words :])
    # the low 32 bits of a register, whose bytes are its four values
    return q.to(torch.int32).contiguous().view(torch.uint8)


def values(ggml_type: int, words: torch.Tensor) -> torch.Tensor:
    """uint8 [..., N, K]: the stored values q of a matrix from its words [..., N / 16,
    K / 16, words of a tile]."""
    q = decode_words(ggml_type, words)
    return q.unflatten(-1, (16, 16)).transpose(-3, -2).flatten(-2).flatten(-3, -2)


def _word_places(code: FitqCode, device) -> torch.Tensor:
    """int64 [16 * words]: where word w of tile t (entry t * words + w) of 256 columns is
    among the packed words of these columns."""
    word = torch.arange(code.words, device=device)
    tile = torch.arange(16, device=device)[:, None]
    in_group = torch.where(word < code.words // 4 * 4, 4, 2)
    return (word // 4 * 64 + tile * in_group + word % 4).flatten()


def default_input_block(k: int) -> int:
    """The widest input block of ``k`` columns: the largest power of two that divides
    them, 1024 at most."""
    return min(k & -k, INPUT_BLOCKS[-1])


def _check_input_block(block: int, k: int, name: str) -> None:
    if block not in INPUT_BLOCKS or k % block:
        raise FitqError(
            f"{name}: an input rotation of {block} columns; the kernels rotate blocks of "
            f"{', '.join(map(str, INPUT_BLOCKS))} that divide the {k} columns"
        )


def pack(
    ggml_type: int,
    words: torch.Tensor,
    row_scale: torch.Tensor,
    out_signs: torch.Tensor,
    in_signs: torch.Tensor,
    unit: float,
    input_block: Optional[int] = None,
) -> torch.Tensor:
    """uint8 [N, row bytes] from one matrix in its parts: ``words`` int64 [N / 16, K / 16,
    words of a tile] (values below 2 ** 32), ``row_scale`` fp32 [N] (fp16 for the type
    1020), the signs bool [N] and [K] (True: negative), the record's ``unit``, and the
    columns its input rotation ties together (default_input_block without it)."""
    if ggml_type == FITQ_2BIT:
        k = 16 * words.shape[1]
        if input_block not in (None, fitq.input_block(k)):
            raise FitqError(
                f"the type {FITQ_2BIT} rotates {fitq.input_block(k)} of {k} columns "
                f"together, not {input_block}"
            )
        return fitq.pack(words, row_scale, out_signs, in_signs, unit)
    code = code_of(ggml_type)
    tile_rows, tiles, size = words.shape
    n, k = 16 * tile_rows, 16 * tiles
    check_shape(ggml_type, n, k)
    if size != code.words:
        raise FitqError(f"a tile of {code.name} has {code.words} words, got {size}")
    if row_scale.dtype != torch.float32 or row_scale.shape != (n,):
        raise FitqError(f"row scales must be fp32 [{n}]")
    if out_signs.shape != (n,) or in_signs.shape != (k,):
        raise FitqError(f"signs must be [{n}] and [{k}]")
    block = default_input_block(k) if input_block is None else int(input_block)
    _check_input_block(block, k, "FITQ matrix")
    device = words.device
    chunks = torch.empty(
        tile_rows, tiles // 16, 16 * size, dtype=torch.int64, device=device
    )
    chunks[..., _word_places(code, device)] = words.reshape(chunks.shape)
    sums = [
        values(ggml_type, w).sum(-1, dtype=torch.int32) for w in words.split(32)
    ]  # 512 rows at a time
    header = torch.tensor(
        [CODE_MAGIC, 0, block | ROW_BLOCK << 16, code.type_id],
        dtype=torch.int32,
        device=device,
    )
    header[1:2] = torch.tensor([unit], dtype=torch.float32, device=device).view(
        torch.int32
    )
    data = [
        # int64 to int32 keeps the low 32 bits
        _bytes_of(chunks.to(torch.int32).view(-1)),
        _bytes_of(row_scale),
        _bytes_of(torch.cat(sums)),
        _pack_bits(out_signs),
        _bytes_of(header),
        _pack_bits(in_signs),
    ]
    flat = torch.cat(data)
    out = torch.zeros(n * code.row_bytes(k), dtype=torch.uint8, device=device)
    out[: flat.numel()] = flat
    return out.view(n, code.row_bytes(k))


def unpack(ggml_type: int, packed: torch.Tensor) -> Matrix:
    """The parts of packed matrices uint8 [..., N, row bytes]; nothing is checked."""
    *lead, n, size = packed.shape
    k = columns(ggml_type, size)
    if ggml_type == FITQ_2BIT:
        m = fitq.unpack(packed)
        block = torch.full(lead, fitq.input_block(k), device=packed.device)
        return Matrix(*m, input_block=block.to(torch.int32))
    code = code_of(ggml_type)
    at = _Parts(code, n, k)
    flat = packed.reshape(*lead, -1)

    def part(start, length, dtype):
        return flat[..., start : start + length].contiguous().view(dtype)

    chunks = part(0, at.scales, torch.int32).long() & _MASK
    chunks = chunks.view(*lead, n // 16, k // 256, 16 * code.words)
    words = chunks[..., _word_places(code, packed.device)]
    return Matrix(
        words=words.reshape(*lead, n // 16, k // 16, code.words),
        row_scale=part(at.scales, 4 * n, torch.float32),
        row_sum=part(at.sums, 4 * n, torch.int32),
        out_signs=_unpack_bits(part(at.out_signs, n // 8, torch.uint8)),
        in_signs=_unpack_bits(part(at.in_signs, k // 8, torch.uint8)),
        unit=part(at.header + 4, 4, torch.float32)[..., 0],
        input_block=part(at.header + 8, 4, torch.int32)[..., 0] & 0xFFFF,
    )


def _rotate_back(x: torch.Tensor, block: int) -> torch.Tensor:
    """``fitq.rotate`` with the norm as a division, in fp64: a rotation of 128 has no exact
    norm, and this rounds as FITQ's reference reader does."""
    shape, h = x.shape, 1
    while h < block:
        a, b = x.reshape(-1, 2, h).unbind(1)
        x = torch.stack([a + b, a - b], 1)
        h *= 2
    return (x / math.sqrt(block)).view(shape)


def dequantize(
    ggml_type: int, packed: torch.Tensor, stored: bool = False
) -> torch.Tensor:
    """fp32 [..., N, K] from packed matrices of one input block. ``stored``: the rotated
    matrix, bit for bit what FITQ's reference decoder gives; else W itself (rotated back in
    fp64 and rounded once)."""
    if ggml_type == FITQ_2BIT:
        return fitq.dequantize(packed, stored)
    m = unpack(ggml_type, packed)
    centred = values(ggml_type, m.words).float() - code_of(ggml_type).centre
    out = centred * m.unit[..., None, None] * m.row_scale[..., None]
    if stored:
        return out
    (block,) = m.input_block.unique().tolist()
    out = _rotate_back(out.double(), block)
    out = torch.where(m.in_signs.unsqueeze(-2), -out, out)
    out = _rotate_back(out.transpose(-1, -2), ROW_BLOCK).transpose(-1, -2)
    return torch.where(m.out_signs.unsqueeze(-1), -out, out).float()


def in_signs(ggml_type: int, packed: torch.Tensor) -> torch.Tensor:
    """The bytes of the in signs of packed matrices: uint8 [..., K / 8]."""
    *lead, n, size = packed.shape
    at = _parts(ggml_type, n, size)
    return packed.reshape(*lead, -1)[..., at.in_signs : at.used]


def out_signs(ggml_type: int, packed: torch.Tensor) -> torch.Tensor:
    """The bytes of the out signs of packed matrices: uint8 [..., N / 8]."""
    *lead, n, size = packed.shape
    at = _parts(ggml_type, n, size)
    return packed.reshape(*lead, -1)[..., at.out_signs : at.header]


def input_block(ggml_type: int, packed: torch.Tensor) -> int:
    """The columns the input rotation ties together, the same in all of the packed
    matrices [experts, N, row bytes] (``check`` refuses a tensor where they differ)."""
    experts, n, size = packed.shape
    if ggml_type == FITQ_2BIT:
        return fitq.input_block(fitq.columns(size))
    at = _parts(ggml_type, n, size).header + 8
    return int(packed[:1].reshape(-1)[at : at + 2].contiguous().view(torch.int16)[0])


def check(ggml_type: int, packed: torch.Tensor, name: str) -> None:
    """Refuse packed matrices uint8 [experts, N, row bytes] the kernels would read wrong:
    another header or type, input blocks that differ or that no kernel rotates, a unit or
    a row scale that is no scale, bytes where there must be none, or a row sum that is not
    the sum of the row's values (every value is decoded, an expert at a time)."""
    if ggml_type == FITQ_2BIT:
        fitq.check(packed, name)
        return
    code = code_of(ggml_type)
    experts, n, size = packed.shape
    k = columns(ggml_type, size)
    check_shape(ggml_type, n, k, name)
    at = _Parts(code, n, k)
    flat = packed.reshape(experts, -1)
    header = flat[:, at.header : at.header + 16].contiguous().view(torch.int32)
    if (header[:, 0] != CODE_MAGIC).any():
        raise FitqError(
            f"{name}: no FITQ matrix of {n} x {k} (its header's magic is missing)"
        )
    others = header[:, 3][header[:, 3] != code.type_id]
    if others.numel():
        got = int(others[0])
        raise FitqError(
            f"{name}: matrices of the type {got} ({FITQ_COLD_TYPES.get(got, 'unknown')}) "
            f"under the type {code.type_id} ({code.name})"
        )
    blocks = header[:, 2].unique().tolist()
    if len(blocks) > 1:
        raise FitqError(
            f"{name}: matrices with different rotation blocks: one tensor has one"
        )
    if blocks[0] >> 16 != ROW_BLOCK:
        raise FitqError(
            f"{name}: an output rotation of {blocks[0] >> 16} rows; the kernels rotate "
            f"{ROW_BLOCK}"
        )
    _check_input_block(blocks[0] & 0xFFFF, k, name)
    if flat[:, at.used :].any():
        raise FitqError(f"{name}: bytes behind the side data that are not zero")
    for e in range(experts):
        m = unpack(ggml_type, packed[e])
        if not (torch.isfinite(m.unit) and m.unit > 0):
            raise FitqError(f"{name}: expert {e}: the unit is not a positive number")
        # what the file holds, and what the kernels multiply with
        for scale in (m.row_scale, m.row_scale * m.unit):
            size_of = scale.abs()
            if not ((size_of >= _SMALLEST_NORMAL) & torch.isfinite(scale)).all():
                raise FitqError(
                    f"{name}: expert {e}: a row scale that is zero, too small for a "
                    "normal float or no number"
                )
        sums = [
            values(ggml_type, words).sum(-1, dtype=torch.int32)
            for words in m.words.split(32)
        ]  # 512 rows at a time
        if (torch.cat(sums) != m.row_sum).any():
            raise FitqError(
                f"{name}: expert {e}: a row sum that is not the sum of the row's values"
            )
