# SPDX-License-Identifier: Apache-2.0
"""numpy references of ik_llama.cpp's Gyro trellis dequantisers, and blocks that reach
every part of the format.

Written from ggml-quants.c at 789e8921 (dequantize_row_tq2_t, dequantize_row_tqk_impl,
dequantize_row_tqp_impl and their tqk_state, tqp_state, tq2t_hyb_index), state by state
as the C code does it: three stream bytes a state and their circular indices, where the
GPU dequantiser (dequant/tq.cuh) reads one window for several steps. Each value is one
fp32 product of two halves, so numpy's float32 arithmetic gives ik's bits.

The codebook is read from the GPU header, so that there is one table in the tree;
``CODEBOOK_SHA256`` is the hash of ik's own (tq2t_lut_f16 in ggml-common.h, 4096
little-endian halves).
"""

from __future__ import annotations

import functools
import hashlib
import os
import re

import numpy as np

F32 = np.float32
TQ_TYPE_IDS = (162, 163, 164, 165, 166, 167)
# id -> (new bits a step, steps a block of 128 values); TQ2_T keeps a byte a step
STREAMS = {
    162: (6, 32),
    163: (7, 32),
    164: (8, 32),
    165: (5, 64),
    166: (6, 64),
    167: (7, 64),
}
CODEBOOK_SHA256 = "ee481f151d8947ce8b08817fdf89d0a56d647b6435ceb3df0f079ea748e0e588"
HEADER = "jit/include/sgl_kernel/quantization/gguf/dequant/tq.cuh"


@functools.lru_cache(maxsize=1)
def codebook() -> np.ndarray:
    """tq2t_lut_f16 as uint16 bit patterns [4096], from the GPU header."""
    import sglang.kernels

    path = os.path.join(os.path.dirname(sglang.kernels.__file__), HEADER)
    with open(path, encoding="utf-8") as f:
        text = f.read()
    body = text[text.index("tq_codebook[kTqPoints] = {") :]
    body = body[: body.index("};")]
    points = np.array(
        [int(v, 16) for v in re.findall(r"0x([0-9a-f]{8})u", body)], "<u4"
    )
    return points.view("<u2")


def codebook_sha256() -> str:
    return hashlib.sha256(codebook().tobytes()).hexdigest()


# ik's int8 copy of the codebook, which its GPU matmul kernels read (tq_lut_i8 and
# TQ_LUT_I8_SCALE, ggml/src/tq-lut-i8.h): 2048 little-endian words, first value low.
CODEBOOK_I8_SHA256 = "9a702390687bfdeac811ecc649a17ece332d09cd11c8f64f30ad8e124f1fee5a"
CODEBOOK_I8_SCALE = F32(3.984375) / F32(127.0)
HEADER_I8 = "jit/include/sgl_kernel/quantization/gguf/tq_types.cuh"


def codebook_i8() -> np.ndarray:
    """tq_lut_i8 as int8 [4096], from the header of the matmul kernels."""
    import sglang.kernels

    path = os.path.join(os.path.dirname(sglang.kernels.__file__), HEADER_I8)
    with open(path, encoding="utf-8") as f:
        text = f.read()
    body = text[text.index("tq_codebook_i8[dequant::kTqPoints] = {") :]
    body = body[: body.index("};")]
    points = np.array(
        [int(v, 16) for v in re.findall(r"0x([0-9a-f]{4})u", body)], "<u2"
    )
    return points.view(np.int8)


def gyro_int8_weights(rows, type_id: int):
    """The weights the matmul kernels multiply, float64 of the shape of the values:
    a block's scale times the codebook's scale times the int8 value. ``rows``: packed
    rows, a uint8 tensor [..., row bytes] on the GPU. The int8 value is the dequantised
    one over both scales, rounded: the two codebooks are the same points."""
    import torch

    from sglang.kernels.ops.quantization.gguf_dequantize import gguf_dequantize

    flat = rows.reshape(-1, rows.shape[-1]).contiguous()
    k, steps = STREAMS[type_id]
    blocks = flat.view(flat.shape[0], -1, 2 + steps * k // 8).clone()
    d = blocks[..., :2].contiguous().view(torch.float16).double()
    one = torch.ones(1, dtype=torch.float16, device=rows.device).view(torch.uint8)
    blocks[..., :2] = one
    halves = gguf_dequantize(blocks.view(flat.shape), type_id, torch.float32).double()
    scale = float(CODEBOOK_I8_SCALE)
    values = torch.round(halves / scale) * scale
    values = values.view(flat.shape[0], -1, 128) * d
    return values.view(*rows.shape[:-1], -1)


def states(type_id: int, qs: np.ndarray) -> np.ndarray:
    """Code bytes uint8 [..., bytes] -> the 16 bits of every step, int64 [..., steps]."""
    k, steps = STREAMS[type_id]
    q = qs.astype(np.int64)
    t = np.arange(steps)
    if type_id == 164:
        return (q[..., (t + 31) % 32] << 8) | q[..., t]
    nbytes = steps * k // 8
    off = (steps - 1 - t) * k
    i0 = off >> 3
    w = (
        q[..., i0]
        | (q[..., (i0 + 1) % nbytes] << 8)
        | (q[..., (i0 + 2) % nbytes] << 16)
    )
    return (w >> (off & 7)) & 0xFFFF


def dequantize_tq(type_id: int, blocks: np.ndarray) -> np.ndarray:
    """Blocks uint8 [..., block bytes] -> float32 [..., 128]."""
    d = np.ascontiguousarray(blocks[..., 0:2]).view("<f2")[..., 0].astype(F32)
    s = states(type_id, blocks[..., 2:])
    x = ((s & 0x7FFF) * 0x9E3779B1) & 0xFFFFFFFF
    points = [x >> 21]
    if STREAMS[type_id][1] == 32:
        points.append((x >> 10) & 2047)
    lut = codebook().view("<f2").astype(F32).reshape(2048, 2)
    v = np.stack([lut[p] for p in points], axis=-2)  # [..., steps, pairs, 2]
    y = d[..., None, None, None] * v
    return y.reshape(*blocks.shape[:-1], 128)


def blocks_of(type_id: int, scale, codes: np.ndarray) -> np.ndarray:
    """uint8 [n, code bytes] with a half scale (one, or one a block) -> blocks."""
    n = codes.shape[0]
    d = np.broadcast_to(np.asarray(scale, "<f2"), (n,)).copy()
    return np.concatenate([d.view(np.uint8).reshape(n, 2), codes], axis=1)


def state_codes(type_id: int, step: int, values: np.ndarray, fill=0) -> np.ndarray:
    """Code bytes [n, code bytes] whose step ``step`` reads the 16 bits ``values[i]``;
    every other bit of the stream is ``fill``."""
    k, steps = STREAMS[type_id]
    nbytes = steps * k // 8
    bits = np.full((len(values), nbytes * 8), fill, np.uint8)
    at = ((steps - 1 - step) * k + np.arange(16)) % (nbytes * 8)
    bits[:, at] = (np.asarray(values, np.int64)[:, None] >> np.arange(16)) & 1
    stream = np.packbits(bits, axis=1, bitorder="little")
    # TQ2_T is the same stream with K = 8 and its bytes in the opposite order
    return stream[:, ::-1].copy() if type_id == 164 else stream


def constructed_rows(type_id: int) -> np.ndarray:
    """Blocks uint8 [n, block bytes]: every state, at steps whose window wraps around
    the stream and at steps where it does not; streams of zeros and of ones; the scales
    1, -1, 0, -0, the smallest and the largest finite half."""
    k, steps = STREAMS[type_id]
    nbytes = steps * k // 8
    every = np.arange(1 << 15)
    parts = [
        blocks_of(type_id, 1.0, state_codes(type_id, steps // 2 + 1, every)),
        blocks_of(type_id, -0.0123, state_codes(type_id, 0, every, fill=1)),
        # the highest of the 16 bits a step covers is no part of the state
        blocks_of(type_id, 0.5, state_codes(type_id, 1, every | 0x8000)),
    ]
    some = np.array([0, 1, 0x7FFF, 0x8000, 0xFFFF, 0x5555, 0xAAAA, 0x4000, 0x00FF])
    for step in range(steps):
        parts.append(blocks_of(type_id, 0.75, state_codes(type_id, step, some)))
    flat = np.zeros((1, nbytes), np.uint8)
    for scale in (1.0, -1.0, 0.0, -0.0, 2.0**-24, -(2.0**-24), 65504.0, -65504.0):
        parts.append(blocks_of(type_id, scale, flat))
        parts.append(blocks_of(type_id, scale, flat + 255))
    return np.concatenate(parts)
