# SPDX-License-Identifier: Apache-2.0
"""Bit-exact numpy references for Q2_0, Q8_K_R16 and IQ3_KS_R16, and the packed sources
the GGUF loader re-encodes (Q1_0_G128, PQ2_0, PTQ1_0, their 8-row repacks, I2_S).

``ggml_quant_reference`` registers the first three (``TYPES``, ``dequantize``,
``random_rows``); the functions here follow ik_llama.cpp's CPU dequantisers at
789e8921 (ggml-quants.c dequantize_row_q2_0, iqk/iqk_quantize.cpp
dequantize_row_q8_k_r16 and dequantize_row_iq3ks_r16), keeping their float
operations in the same order. They import nothing from ``ggml_quant_reference``.

* Q8_K_R16 is ``d * u + m`` with ``m = -128 * d`` and ``u`` the unsigned code:
  fused (one rounding, what GCC writes for a CPU with FMA, as ik's library of
  789e8921 built for such a CPU does) it is ``d * (u - 128)`` rounded once, but
  +0.0 where ``u`` is 128 (``d * 0`` would be -0.0 for a negative ``d``);
  unfused the product and the sum round apart.
* IQ3_KS_R16: rows come as bands of 16: 16 float scales, then blocks of 16 rows
  x 32 columns in 204 bytes; a row's share of a band is ``4 + k / 256 * 102``
  bytes (ggml_row_size).
"""

from __future__ import annotations

import numpy as np

F32 = np.float32
QK_K = 256
IQ3NL = np.array(
    [-63, -40, -23, -10, 1, 13, 28, 47, -59, -36, -19, -6, 5, 17, 32, 51], np.int64
)


def _f16(b: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(b).view("<f2")[..., 0].astype(F32)


def _f32(b: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(b).view("<f4")[..., 0]


def _put_f16(dst: np.ndarray, vals: np.ndarray) -> None:
    dst[...] = vals.astype("<f2").reshape(*vals.shape, 1).view(np.uint8)


def _put_f32(dst: np.ndarray, vals: np.ndarray) -> None:
    dst[...] = vals.astype("<f4").reshape(*vals.shape, 1).view(np.uint8)


def _scales(rng: np.random.Generator, shape, lo: float, hi: float) -> np.ndarray:
    mag = np.exp(rng.uniform(np.log(lo), np.log(hi), size=shape))
    return (mag * rng.choice([-1.0, 1.0], size=shape)).astype(F32)


# --------------------------------------------------------------------------- Q2_0
def q2_0(b: np.ndarray, fused: bool) -> np.ndarray:
    """block_q2_0 uint8 [..., 18] -> float32 [..., 64]: (q - 1) * d. A block_pq2_0 [..., 34]
    has the same fields for 128 values."""
    del fused
    d = _f16(b[..., 0:2])[..., None]
    q = (b[..., 2:, None].astype(np.int64) >> (2 * np.arange(4))) & 3
    q = q.reshape(*b.shape[:-1], -1)
    return (q - 1).astype(F32) * d


# --------------------------------------------------------------------------- Q8_K_R16
def q8_k_r16(g: np.ndarray, k: int, fused: bool = True) -> np.ndarray:
    """g: uint8 [G, nb * (64 + 16 * 256)] (sixteen rows) -> float32 [G, 16, k]."""
    G = g.shape[0]
    nb = k // QK_K
    blk = g.reshape(G, nb, 64 + 16 * QK_K)
    d = _f32(blk[..., 0:64].reshape(G, nb, 16, 4))  # [G, nb, row]
    u = (
        blk[..., 64:].reshape(G, nb, QK_K // 4, 16, 4).astype(np.int64)
    )  # [G, nb, ib, row, i]
    dd = d[:, :, None, :, None]
    m = (F32(-128.0) * dd).astype(F32)
    if fused:  # fma(d, u, m): the exact d * u + m rounded once (+0.0 where it is zero)
        v = (dd.astype(np.float64) * u + m.astype(np.float64)).astype(F32)
    else:
        v = (dd * u.astype(F32)).astype(F32) + m
    return np.moveaxis(v.astype(F32), 3, 1).reshape(G, 16, k)


# --------------------------------------------------------------------------- IQ3_KS_R16
def iq3_ks_r16(g: np.ndarray, k: int, fused: bool = False) -> np.ndarray:
    """g: uint8 [G, 16 * (4 + k / 256 * 102)] (a band of sixteen rows) -> float32 [G, 16, k]."""
    del fused
    G = g.shape[0]
    nbl = k // 32
    d = _f32(g[:, 0:64].reshape(G, 16, 4))  # [G, row]
    blk = g[:, 64 : 64 + nbl * 204].reshape(G, nbl, 204)
    extra = blk[..., 0:4].copy().view("<u4")[..., 0].astype(np.int64)  # [G, nbl]
    sc = blk[..., 4:12].astype(np.int64)
    qs = blk[..., 12:140].astype(np.int64)
    qh = blk[..., 140:204].astype(np.int64)
    r = np.arange(16)
    ul = ((sc[..., r & 7] >> (4 * (r >> 3))) & 0xF) | (
        ((extra[..., None] >> r) & 1) << 4
    )
    dl = (d[:, None, :] * (ul - 16).astype(F32)).astype(F32)  # [G, nbl, row]
    page = ((extra[..., None] >> (16 + r)) & 1) << 3
    c = np.arange(32)
    byte = (
        4 * r[:, None] + (c & 3)[None, :] + np.where(c >= 16, 64, 0)[None, :]
    )  # [row, c]
    pair = (c >> 2) & 3
    qhb = 4 * r[:, None] + (c & 3)[None, :]
    idx = ((qs[..., byte] >> (2 * pair)) & 3) | (((qh[..., qhb] >> (c >> 2)) & 1) << 2)
    v = IQ3NL[idx + page[..., None]]  # [G, nbl, row, c]
    y = (dl[..., None] * v.astype(F32)).astype(F32)
    return np.moveaxis(y, 2, 1).reshape(G, 16, k)


def iq3_ks_r16_row_bytes(k: int) -> int:
    if k % QK_K:
        raise ValueError(f"IQ3_KS_R16: k = {k} is not a multiple of {QK_K}")
    return 4 + k // QK_K * 102


# --------------------------------------------------------------------------- random rows
def random_rows(
    type_id: int, nrows: int, k: int, rng: np.random.Generator
) -> np.ndarray:
    """Valid packed rows uint8 [nrows, row_bytes] of 42, 142, 397 or 346: random bytes, finite scales."""
    if type_id == 142:
        return random_source("PQ2_0", nrows, k, rng, False)
    if type_id == 42:
        nb = k // 64
        a = rng.integers(0, 256, size=(nrows, nb, 18), dtype=np.uint8)
        _put_f16(a[..., 0:2], _scales(rng, (nrows, nb), 1e-3, 1e-2))
        return a.reshape(nrows, nb * 18)
    if nrows % 16:
        raise ValueError("rows come in groups of 16")
    G = nrows // 16
    if type_id == 397:
        nb = k // QK_K
        a = rng.integers(0, 256, size=(G, nb, 64 + 16 * QK_K), dtype=np.uint8)
        _put_f32(
            a[..., 0:64].reshape(G, nb, 16, 4), _scales(rng, (G, nb, 16), 1e-4, 1e-2)
        )
        return a.reshape(nrows, nb * 260)
    if type_id == 346:
        rb = iq3_ks_r16_row_bytes(k)
        a = rng.integers(0, 256, size=(G, 16 * rb), dtype=np.uint8)
        _put_f32(a[:, 0:64].reshape(G, 16, 4), _scales(rng, (G, 16), 1e-4, 1e-2))
        return a.reshape(nrows, rb)
    raise KeyError(type_id)


# --------------------------------------------------------------------------- sources
def random_source(
    name: str, nrows: int, k: int, rng: np.random.Generator, one_scale: bool
) -> np.ndarray:
    """Packed rows of a source type the loader re-encodes, every byte random but the
    half scales (finite; one value a row when ``one_scale``)."""
    blk = 64 if name in ("Q2_0", "Q2_0_R8") else 128
    nb = k // blk
    if one_scale:
        d = np.repeat(_scales(rng, (nrows, 1), 1e-3, 1e-2), nb, axis=1)
    else:
        d = _scales(rng, (nrows, nb), 1e-3, 1e-2)
    size = {"Q2_0": 18, "PQ2_0": 34, "Q1_0_G128": 18, "PTQ1_0": 28}[
        name.replace("_R8", "")
    ]
    if not name.endswith("_R8"):
        a = rng.integers(0, 256, size=(nrows, nb, size), dtype=np.uint8)
        off = 26 if name == "PTQ1_0" else 0
        _put_f16(a[..., off : off + 2], d)
        return a.reshape(nrows, nb * size)
    if nrows % 8:
        raise ValueError("rows come in groups of 8")
    G = nrows // 8
    a = rng.integers(0, 256, size=(G, nb, 8 * size), dtype=np.uint8)
    dg = d.reshape(G, 8, nb).transpose(0, 2, 1)  # [G, nb, row]
    _put_f16(a[..., 0:16].reshape(G, nb, 8, 2), dg)
    return a.reshape(nrows, nb * size)


def random_i2s(n_elems: int, rng: np.random.Generator) -> np.ndarray:
    """An I2_S tensor: n / 4 bytes of codes, one finite float scale, 28 bytes after it."""
    a = rng.integers(0, 256, size=n_elems // 4 + 32, dtype=np.uint8)
    _put_f32(a[n_elems // 4 : n_elems // 4 + 4], _scales(rng, (), 1e-3, 1e-1))
    return a
