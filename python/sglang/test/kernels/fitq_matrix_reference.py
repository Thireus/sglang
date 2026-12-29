# SPDX-License-Identifier: Apache-2.0
#
# Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq, v2.0.3:
# check_spec_20.py, reader2/fitq_golden.py), Apache-2.0, Copyright 2026 Morrowmake: how
# the test vectors and the 256 x 512 test matrices are made, and their digests.
"""Matrices of every FITQ type for tests, and what a projection through them must give.

``random_matrices`` and ``random_layer`` take a type id (model_loader/fitq_matrix.py; the
2-bit type 1020 too); ``golden_matrix`` is FITQ's own test matrix of a 2.0 code, packed.
``rotated_rows`` is the reference of a kernel that finishes its sums with ``code_finish``
(fitq_codes.cuh): the expected bits, not a tolerance."""

from __future__ import annotations

import hashlib
from typing import List, Optional

import numpy as np
import torch

from sglang.srt.model_loader import fitq, fitq_matrix
from sglang.srt.model_loader.fitq_codes import FITQ_CODES, FitqCode
from sglang.test.kernels import fitq_reference
from sglang.test.kernels.fitq_reference import Rows

# Of each code: the sha256 (its first 16 digits) of what FITQ's reader2/fitq_codec.py gives
# for the test vector of a tile (the values q, a byte each) and for the 256 x 512 test
# matrix (the stored fp32 values, row by row; the matrix itself).
DIGESTS = {
    "fq0p5": ("3429ee2871be9cf8", "12abeb45af4109a6", "9c715bc9505198cc"),
    "fq0p75": ("d97f0acf9dcd636e", "5b73b6a8f78b3fc6", "120b4632bcc7aeca"),
    "fq1": ("f58d5cefb38d2e88", "cea7063bf0ac73bd", "4be1876d8bfe7025"),
    "fq1p25": ("e9d1f5d10a68711c", "9fa7d0116328c5a8", "a6fc6b1759da4e27"),
    "fq1p5": ("ac68a90634368983", "8045f894c03d1bc6", "42057fd10b04b6dc"),
    "fq1p75": ("0c83bae2730eed22", "3823b65679864942", "5f1f83991f93a490"),
    "fq2": ("7049d735be08f3ce", "2a5f57fa69077c9a", "1fd13502b998c38e"),
    "fq2p5": ("d2317eb2897cf5b9", "087894fa0e419b06", "e84dca785e10115f"),
    "fq3": ("0058c66473e856b9", "ee18324b41df77b7", "81bdbf6015ed8088"),
    "fq3p5": ("798bdbc502329de4", "6acfe721df318d9b", "e8cff4448b81587b"),
    "fq4": ("cba908ecff26861c", "46b883f0d16147b2", "6e6c9b795cb8ffb1"),
    "fq4p5": ("74adc82d45f07c60", "c3455c3c25ff9274", "66c75aeb58ab3946"),
    "fq5": ("0ba037af22e7e102", "cf6a925e05a331b9", "896a52e743263949"),
    "fq5p5": ("892e16325c5761d9", "7e646abb4aef76f8", "82da68982a772956"),
    "fq6": ("380201c357e5f8a0", "029cb005a8837cd8", "28ae24bc1db65cd9"),
}
# The same of the values of the test vectors of rings shorter than a tile: (code, values).
SHORT_RINGS = {
    ("fq0p5", 64): "6f6e39c58139fb66",
    ("fq0p75", 192): "44c68b1d8cd41f14",
    ("fq1", 160): "2fb0bd800db4ff21",
    ("fq5p5", 128): "f367341652c530b8",
}


def digest(data) -> str:
    return hashlib.sha256(bytes(data)).hexdigest()[:16]


def vector(code: FitqCode, count: int = 256) -> List[int]:
    """The words of FITQ's test vector of a ring of ``count`` values, 256 a tile."""
    steps = count // code.values
    coded = -(-steps * code.bits // 32)
    plain = -(-steps * code.plain // 8)
    names = [f"fitq20-golden:{code.name}:{count}:{i}" for i in range(coded + plain)]
    digests = [hashlib.sha256(name.encode()).digest() for name in names]
    words = [int.from_bytes(d[:4], "little") for d in digests]
    unused = 32 * coded - steps * code.bits
    words[coded - 1] = words[coded - 1] >> unused << unused
    return words


def ring_values(code: FitqCode, words: List[int], count: int):
    """The values of a ring shorter than a tile through the decoder of whole tiles, and how
    many of them it gave: a tile that holds the ring's stream again and again has the
    ring's values from the first step on whose window does not reach the tile's end."""
    steps, bits = count // code.values, count // code.values * code.bits
    coded = -(-bits // 32)
    ring = "".join(f"{w:032b}" for w in words[:coded])[:bits]
    stream = (ring * (256 // count + 1))[: 32 * code.coded_words]
    tile = [int(stream[i : i + 32], 2) for i in range(0, len(stream), 32)]
    # the plain words of the short rings of the test vectors repeat as whole words
    tile += (words[coded:] * (256 // count))[: code.plain_words]
    q = fitq_matrix.decode_words(code.type_id, torch.tensor(tile)).view(-1, code.values)
    found = {}
    for step in range(-(-code.window // code.bits) - 1, code.steps):
        found.setdefault(step % steps, q[step].tolist())
    return sum((found[i] for i in sorted(found)), []), len(found) * code.values


def _stream(tag: str, size: int) -> np.ndarray:
    """uint32 [size] that FITQ's test matrices are made from."""
    blocks = range(-(-size // 8))
    data = [hashlib.sha256(f"fitq2-e2e:{tag}:{i}".encode()).digest() for i in blocks]
    return np.frombuffer(b"".join(data), dtype="<u4")[:size]


def _flags(tag: str, size: int) -> torch.Tensor:
    words = torch.from_numpy(_stream(tag, size // 32).astype(np.int64))
    return ((words[:, None] >> torch.arange(32)) & 1).bool().flatten()


def golden_matrix(code: FitqCode) -> torch.Tensor:
    """uint8 [256, row bytes]: FITQ's test matrix of 256 x 512 of the code, packed. Its
    rotations tie 128 rows and 128 columns together."""
    n, k = 256, 512
    streams = _stream(f"streams:{code.name}", n * k // 256 * code.words)
    # the order of FITQ's files: tiles by columns first
    words = torch.from_numpy(streams.astype(np.int64)).view(k // 16, n // 16, -1)
    part = (_stream(f"srow:{code.name}", n) & 0xFFFF).astype(np.float32)
    scale = np.float32(0.04) + np.float32(0.12) * (part / np.float32(65535.0))
    return fitq_matrix.pack(
        code.type_id,
        words.transpose(0, 1),
        torch.from_numpy(scale),
        _flags(f"out_signs:{code.name}", n),
        _flags("sign_in", k),
        code.default_unit,
        input_block=128,
    )


def random_matrices(
    ggml_type: int,
    experts: int,
    n: int,
    k: int,
    gen: torch.Generator,
    in_signs: Optional[torch.Tensor] = None,
    input_block: Optional[int] = None,
) -> torch.Tensor:
    """uint8 [experts, n, row bytes]: random words (every word is a legal stream), scales
    of both signs, random out signs, and the given in signs or random ones a matrix.
    ``input_block``: the columns the input rotation ties together, by default the widest
    the kernels rotate."""
    if ggml_type == fitq.FITQ_2BIT:
        assert input_block in (None, fitq.input_block(k))
        return fitq_reference.random_matrices(experts, n, k, gen, in_signs)
    code = fitq_matrix.code_of(ggml_type)
    device = gen.device
    out = []
    for _ in range(experts):
        size = (n // 16, k // 16, code.words)
        words = torch.randint(0, 1 << 32, size, generator=gen, device=device)
        scale = torch.rand(n, generator=gen, device=device) * 0.02 + 0.005
        minus = torch.rand(n, generator=gen, device=device) < 0.1
        signs = in_signs
        if signs is None:
            signs = torch.rand(k, generator=gen, device=device) < 0.5
        out.append(
            fitq_matrix.pack(
                ggml_type,
                words,
                torch.where(minus, -scale, scale),
                torch.rand(n, generator=gen, device=device) < 0.5,
                signs,
                code.default_unit,
                input_block,
            )
        )
    return torch.stack(out)


def random_layer(
    ggml_type: int,
    experts: int,
    inter: int,
    hidden: int,
    gen: torch.Generator,
    in_signs: Optional[torch.Tensor] = None,
    input_blocks: tuple = (None, None),
):
    """(w13, w2) of a layer's group: every gate and up matrix with the same in signs.
    Give the groups of one layer one ``in_signs`` (bool [hidden]) and, of ``input_blocks``
    (gate and up, down), one first entry."""
    if in_signs is None:
        in_signs = torch.rand(hidden, generator=gen, device=gen.device) < 0.5
    first, second = input_blocks
    halves = [
        random_matrices(ggml_type, experts, inter, hidden, gen, in_signs, first)
        for _ in range(2)
    ]
    down = random_matrices(ggml_type, experts, hidden, inter, gen, None, second)
    return torch.cat(halves, 1), down


def activations(x: torch.Tensor, in_signs: torch.Tensor, input_block: int) -> Rows:
    """The rotated 8-bit rows of ``x`` [rows, K] (fp32) for in signs bool [K] or [rows, K],
    one scale a row, as fitq_reference.activations with a given input block."""
    x = torch.where(in_signs, -x.float(), x.float())
    x = fitq.rotate(x, input_block)
    peak = x.abs().amax(-1, keepdim=True).clamp_min(1e-8)
    # tensors on both sides: torch divides by a scalar with a multiplication
    most = torch.full_like(peak, 127.0)
    codes = torch.round(x * (most / peak)).clamp(-127, 127).to(torch.int32)
    return Rows(codes, (peak / most)[..., 0])


def rotated_rows(ggml_type: int, act: Rows, packed: torch.Tensor) -> torch.Tensor:
    """fp32 [rows, N]: every activation row through one matrix, still rotated."""
    if ggml_type == fitq.FITQ_2BIT:
        return fitq_reference.rotated_rows(act, packed)
    m = fitq_matrix.unpack(ggml_type, packed)
    q = fitq_matrix.values(ggml_type, m.words)
    sums = (act.codes.double() @ q.double().T).to(torch.int64)
    total = act.codes.sum(-1, keepdim=True, dtype=torch.int64)
    twice = 2 * sums - FITQ_CODES[ggml_type].twice_centre * total
    return twice.float() * 0.5 * act.scale[:, None] * (m.row_scale * m.unit)


def rows(ggml_type: int, rotated: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
    """bf16 [rows, N] from the rotated rows of one matrix."""
    signs = fitq_matrix.unpack(ggml_type, packed).out_signs
    y = fitq.rotate(rotated, fitq.ROW_BLOCK)
    return torch.where(signs, -y, y).bfloat16()
