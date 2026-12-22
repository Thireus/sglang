# SPDX-License-Identifier: Apache-2.0
"""IQ1_S_R4, IQ1_M_R4, Q8_K_R8, Q8_K_R16, IQ3_KS_R16: row groups to self-contained rows.

Five ik_llama.cpp types store 4, 8 or 16 rows together and are not a base type
regrouped (``types.NOT_REPACKS``): IQ1_S_R4, IQ1_M_R4 and IQ3_KS_R16 are
quantisers of their own, Q8_K_R8 keeps a half scale where Q8_K has a float,
Q8_K_R16 a float scale and unsigned codes without Q8_K's block sums. On disk a
group is the scales of its rows, then blocks that hold the bytes of all its rows:

* IQ1_S_R4: 4 half scales; a block of 32 values is ``qs[4 * i + k]`` (group of
  8 ``i``, row ``k``) and ``qh[k]`` (u16), 24 bytes for the 4 rows;
* IQ1_M_R4: 4 half scales; a block of 32 values is ``qs[8 * i + 4 * h + k]``
  (run of 16 ``i``, half ``h``, row ``k``), ``qh[4 * i + k]`` and ``scales[k]``,
  28 bytes for the 4 rows;
* Q8_K_R8: no row header; a block of 256 values is 8 half scales and
  ``qs[32 * ib + 4 * k + i]`` (4 values ``i`` of the run ``ib`` of row ``k``);
* Q8_K_R16: no row header; a block of 256 values is 16 float scales and
  ``qs[64 * ib + 4 * k + i]``; a row's block becomes [float d][256 codes];
* IQ3_KS_R16: 16 float scales, then blocks of 32 values of the 16 rows (204
  bytes); a row becomes its float scale and IQ3_KS's blocks of 256 values (102
  bytes each): the bits of eight such blocks are rearranged (a bit
  permutation, ``_iq3_ks_r16_bits``), so its rows must be whole blocks of 256.

The rest of the GGUF path moves, selects and splits ROWS (an embedding lookup,
the head reorder of an architecture, tensor-parallel shards, MoE experts), so
``split_row_groups`` rewrites a group as its rows one after the other: each row
gets its own scale and the bytes of its own blocks, in the order ik reads them.
A row then has exactly ``ggml_row_size`` bytes, as the group's share had, and
no bit changes meaning: it is a byte (for IQ3_KS_R16 a bit) permutation, and
``join_row_groups`` is its inverse. The GPU dequantisers of these types read the row layout
(kernels/jit/include/sgl_kernel/quantization/gguf/dequant).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from sglang.srt.model_loader.gguf_ik.types import (
    QK_K,
    ROW_GROUPS,
    GGMLType,
    GGMLTypeError,
    by_id,
    row_size,
)

_CHUNK_BYTES = 8 << 20


def _iq1_s_r4() -> np.ndarray:
    # block_iq1_s_r4 { uint8_t qs[16]; uint16_t qh[4]; } -> row k: qs of its 4 groups, its qh
    return np.array(
        [[4 * i + k for i in range(4)] + [16 + 2 * k, 17 + 2 * k] for k in range(4)]
    )


def _iq1_m_r4() -> np.ndarray:
    # block_iq1_m_r4 { uint8_t qs[16]; uint8_t qh[8]; uint8_t scales[4]; }
    # -> row k: qs of (run 0: half 0, half 1), (run 1: half 0, half 1), qh of run 0 and 1, scales
    return np.array(
        [[k, 4 + k, 8 + k, 12 + k, 16 + k, 20 + k, 24 + k] for k in range(4)]
    )


def _q8_k_r8() -> np.ndarray:
    # block_q8_k_r8 { ggml_half d[8]; int8_t qs[8 * 256]; } -> row k: its d, its 256 values
    return np.array(
        [
            [2 * k, 2 * k + 1]
            + [16 + 32 * ib + 4 * k + i for ib in range(64) for i in range(4)]
            for k in range(8)
        ]
    )


def _q8_k_r16() -> np.ndarray:
    # block_q8_k_r16 { float d[16]; uint8_t qs[16 * 256]; } -> row k: its d, its 256 values
    return np.array(
        [
            [4 * k + j for j in range(4)]
            + [64 + 64 * ib + 4 * k + i for ib in range(64) for i in range(4)]
            for k in range(16)
        ]
    )


def _iq3_ks_r16_bits() -> np.ndarray:
    """IQ3_KS_R16 -> rows of IQ3_KS blocks, as a map of BITS: for each of the 16
    rows, the source bit (inside the 8 blocks of 32 columns that make 256 values,
    8 x 204 bytes) of every bit of its block_iq3_ks {u16 extra; scales[4];
    qs[64]; qh[32]} (102 bytes).

    block_iq3_ks_r16 {u32 extra: bit k = scale bit 4 of row k, bit 16 + k = its
    codebook page; scales[8]: scale bits 0-3 of row k in byte k % 8, nibble k / 8;
    qs[128]: bits 2 ((c / 4) % 4) of byte 4 k + c % 4 + 64 (c >= 16) are the low
    bits of column c; qh[64]: bit c / 4 of byte 4 k + c % 4 is its high bit}
    (dequantize_row_iq3ks_r16). In block_iq3_ks, sub-block s of 32 (s = 4 i + b)
    has its scale bit 4 at extra bit s, its page at bit 8 + s, scale bits 0-3 in
    nibble s / 4 of scales[s % 4], the low bits of value 128 i + 32 b + j at bits
    2 b of qs[32 i + j], the high bit at bit s of qh[j] (dequantize_row_iq3_ks).
    """
    src = np.empty((16, 102 * 8), np.int64)
    for k in range(16):
        for s in range(8):
            base = 8 * 204 * s  # first bit of the source block of sub-block s
            src[k, s] = base + 8 * 0 + k  # extra: scale bit 4
            src[k, 8 + s] = base + 16 + k  # extra: page
            for b in range(4):  # scale bits 0-3
                src[k, 8 * (2 + s % 4) + 4 * (s // 4) + b] = (
                    base + 8 * (4 + k % 8) + 4 * (k // 8) + b
                )
            i, sb = divmod(s, 4)
            for c in range(32):
                qsb = 4 * k + c % 4 + (64 if c >= 16 else 0)
                for e in range(2):
                    src[k, 8 * (6 + 32 * i + c) + 2 * sb + e] = (
                        base + 8 * (12 + qsb) + 2 * ((c >> 2) & 3) + e
                    )
                src[k, 8 * (70 + c) + s] = base + 8 * (140 + 4 * k + c % 4) + (c >> 2)
    return src


# name -> (row header bytes, bytes a block of ONE row, source offset of every
# byte of a row's block inside the group's block [rows, block bytes], or of every
# bit [rows, 8 * block bytes] for the layouts in _BIT_LAYOUTS)
_LAYOUT: Dict[str, Tuple[int, int, np.ndarray]] = {}
_BIT_LAYOUTS = frozenset({"IQ3_KS_R16"})


def _layout(name: str) -> Tuple[int, int, np.ndarray]:
    if name not in _LAYOUT:
        hdr, src = {
            "IQ1_S_R4": (2, _iq1_s_r4),
            "IQ1_M_R4": (2, _iq1_m_r4),
            "Q8_K_R8": (0, _q8_k_r8),
            "Q8_K_R16": (0, _q8_k_r16),
            "IQ3_KS_R16": (4, _iq3_ks_r16_bits),
        }[name]
        src = src()
        rows, blk = src.shape
        assert rows == ROW_GROUPS[name]
        assert sorted(src.reshape(-1).tolist()) == list(range(rows * blk)), name
        if name in _BIT_LAYOUTS:
            blk //= 8
        _LAYOUT[name] = (hdr, blk, src)
    return _LAYOUT[name]


def _gather_blocks(name: str, blocks: np.ndarray, src: np.ndarray) -> np.ndarray:
    """[n, nb, R * blk] group blocks -> [n, nb, R, blk] row blocks."""
    if name not in _BIT_LAYOUTS:
        return blocks[:, :, src]
    bits = np.unpackbits(blocks, axis=-1, bitorder="little")[:, :, src]
    return np.packbits(bits, axis=-1, bitorder="little")


def _scatter_blocks(name: str, rows: np.ndarray, src: np.ndarray) -> np.ndarray:
    """[G, nb, R, blk] row blocks -> [G, nb, R * blk] group blocks."""
    G, nb, R, blk = rows.shape
    if name not in _BIT_LAYOUTS:
        body = np.empty((G, nb, R * blk), np.uint8)
        body[:, :, src.reshape(-1)] = rows.reshape(G, nb, R * blk)
        return body
    bits = np.unpackbits(rows.reshape(G, nb, R * blk), axis=-1, bitorder="little")
    body = np.empty_like(bits)
    body[:, :, src.reshape(-1)] = bits
    return np.packbits(body, axis=-1, bitorder="little")


def check_row_groups(t: GGMLType, name: str, shape) -> None:
    """Refuse, by its name, a tensor of a row-group type that ``split_row_groups`` cannot
    regroup. ``shape`` is the tensor's in GGUF order (values a row, rows, matrices)."""
    hdr, blk, _ = _layout(t.name)
    group = ROW_GROUPS[t.name]
    k, rows = int(shape[0]), int(shape[1]) if len(shape) > 1 else 1
    if (row_size(t, k) - hdr) % blk or rows % group:
        values = QK_K if blk > 32 else 32  # a row's block of these types
        raise GGMLTypeError(
            f"GGUF tensor {name}: type {t.name} (ggml id {int(t)}) stores its rows in "
            f"groups of {group}, which are rewritten as single rows at load: {rows} rows "
            f"of {k} values are not whole groups of rows of whole blocks of {values} "
            f"values"
        )


def _plan(tensor_type, data: np.ndarray):
    t = tensor_type if isinstance(tensor_type, GGMLType) else by_id(int(tensor_type))
    if t.name not in ROW_GROUPS:
        raise GGMLTypeError(f"{t.name} is not stored as interleaved row groups")
    hdr, blk, src = _layout(t.name)
    R = ROW_GROUPS[t.name]
    data = np.ascontiguousarray(data, dtype=np.uint8)
    shape = data.shape
    if len(shape) < 2:
        raise GGMLTypeError(f"{t.name}: expected [rows, row_bytes], got {shape}")
    nrows, row_bytes = int(np.prod(shape[:-1])), shape[-1]
    if (row_bytes - hdr) % blk or nrows % R or shape[-2] % R:
        raise GGMLTypeError(
            f"{t.name}: {shape[-2]} rows of {row_bytes} bytes do not form whole "
            f"groups of {R} rows with blocks of {blk} bytes a row"
        )
    return t, hdr, blk, src, R, data, shape, nrows // R, (row_bytes - hdr) // blk


def split_row_groups(tensor_type, data: np.ndarray) -> np.ndarray:
    """Interleaved groups as ik stores them -> self-contained rows.

    ``data`` is uint8 ``[..., rows, row_bytes]`` (any leading dims, e.g. experts);
    returns a new uint8 array of the same shape.
    """
    _t, hdr, blk, src, R, data, shape, G, nb = _plan(tensor_type, data)
    row_bytes = shape[-1]
    d = data.reshape(G, R * row_bytes)
    out = np.empty((G, R, row_bytes), np.uint8)
    step = max(1, _CHUNK_BYTES // (R * row_bytes))
    for g0 in range(0, G, step):
        c = d[g0 : g0 + step]
        n = c.shape[0]
        if hdr:
            out[g0 : g0 + n, :, :hdr] = c[:, : R * hdr].reshape(n, R, hdr)
        blocks = _gather_blocks(
            _t.name, c[:, R * hdr :].reshape(n, nb, R * blk), src
        )  # [n, nb, R, blk]
        out[g0 : g0 + n, :, hdr:] = blocks.transpose(0, 2, 1, 3).reshape(n, R, nb * blk)
    return out.reshape(shape)


def join_row_groups(tensor_type, data: np.ndarray) -> np.ndarray:
    """The inverse of ``split_row_groups``: rows -> groups as ik stores them."""
    _t, hdr, blk, src, R, data, shape, G, nb = _plan(tensor_type, data)
    row_bytes = shape[-1]
    d = data.reshape(G, R, row_bytes)
    out = np.empty((G, R * row_bytes), np.uint8)
    if hdr:
        out[:, : R * hdr] = d[:, :, :hdr].reshape(G, R * hdr)
    blocks = (
        d[:, :, hdr:].reshape(G, R, nb, blk).transpose(0, 2, 1, 3)
    )  # [G, nb, R, blk]
    body = _scatter_blocks(_t.name, np.ascontiguousarray(blocks), src)
    out[:, R * hdr :] = body.reshape(G, nb * R * blk)
    return out.reshape(shape)
