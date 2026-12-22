# SPDX-License-Identifier: Apache-2.0
"""The 2-bit, 1-bit and base-3 types of ik_llama.cpp, re-encoded at load onto served types.

Every one of these types stores a weight as a small integer code times a half
scale (one a block of 64 or 128 values) or, for I2_S, times one float scale for
the whole tensor:

* Q2_0 (42): blocks of 64 in 18 bytes: half d, 16 bytes of 2-bit codes q,
  value (q - 1) * d (ggml-quants.c dequantize_row_q2_0);
* PQ2_0 (142): blocks of 128 in 34 bytes, the same codes and value
  (dequantize_row_pq2_0); one block is two Q2_0 blocks with the same d;
* Q1_0_G128 (41, gguf-py's Q1_0): blocks of 128 in 18 bytes: half d, one bit a
  value, value +d or -d (iqk_quantize.cpp dequantize_row_q1_0_g128);
* PTQ1_0 (143): blocks of 128 in 28 bytes: 24 bytes of five base-3 digits, 2
  bytes of four, half d last, value (digit - 1) * d (dequantize_row_ptq1_0);
* Q2_0_R8 (354), PQ2_0_R8 (160), Q1_0_G128_R8 (159), PTQ1_0_R8 (161): eight
  rows of the type before, interleaved (dequantize_row_<type>_r8);
* I2_S (36, Microsoft BitNet): 2-bit codes in blocks of 128 over the whole
  tensor, then one float d after them, value (q - 1) * d (dequantize_row_ms_i2s;
  the tensor is n / 4 + 32 bytes, ggml_nbytes).

ik_llama.cpp has GPU kernels for Q2_0 and PQ2_0 only. Here a tensor is decoded
into its codes and block scales and written again, exactly, in a type SGLang
serves (``recode``):

* every row of one scale (all its block scales the same half; always for I2_S):
  IQ2_BN, an fp32 row scale and 2-bit codes, value (q - 1) * d; for PTQ1_0 and
  PTQ1_0_R8, whose codes are base-3, IQ1_BN, a half row scale and base-3 codes.
  Both have matmul kernels (dense and MoE);
* otherwise Q2_0 for the sources in blocks of 64 and PQ2_0 for those in blocks of
  128, with the half scale of the block they come from (a Q2_0 or PQ2_0 tensor is
  served as it is). Both have matmul kernels too.

The values are the same products of the same two numbers as ik's CPU
dequantiser computes, so each weight is bit for bit the same.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import numpy as np

from sglang.srt.model_loader.gguf_ik.types import (
    BY_NAME,
    IK_SOURCE,
    GGMLType,
    GGMLTypeError,
    served_today,
    why_not_served,
)

# The ids this module serves (source name -> values a block, rows a group).
SOURCES: Dict[str, Tuple[int, int]] = {
    "Q2_0": (64, 1),
    "PQ2_0": (128, 1),
    "Q1_0_G128": (128, 1),
    "PTQ1_0": (128, 1),
    "Q2_0_R8": (64, 8),
    "PQ2_0_R8": (128, 8),
    "Q1_0_G128_R8": (128, 8),
    "PTQ1_0_R8": (128, 8),
    "I2_S": (128, 1),
}
# Sources whose codes are base-3 digits (no value +2): IQ1_BN takes their one-scale rows.
_BASE3 = frozenset({"PTQ1_0", "PTQ1_0_R8"})

# The meaning ids 142 and 143 had in ik_llama.cpp before 5c42877a (2024-10-24):
# name, values a block, bytes a block, row header bytes.
OLD_MEANINGS: Dict[int, Tuple[str, int, int, int]] = {
    142: ("IQ2_TN", 256, 64, 4),
    143: ("IQ1_TN", 256, 52, 2),
}
PRISM_KEY = "prism.hadamard.version"
HADAMARD_MODULE = "sglang.srt.model_loader.gguf_hadamard"

_CHUNK_BYTES = 8 << 20
_POW3 = np.array([1, 3, 9, 27, 81, 243], np.int64)
_IQ1BN_MULT = np.array([81, 27, 9, 3, 1], np.int64)


def is_source(t) -> bool:
    return isinstance(t, GGMLType) and t.name in SOURCES


def i2s_bytes(n_elems: int) -> int:
    """Bytes of an I2_S tensor of ``n_elems`` values (ik's ggml_nbytes)."""
    return n_elems // 4 + 32


# ------------------------------------------------------------------ decoders
# Each takes uint8 rows [n, row_bytes] (the rows of whole groups for the _R8
# types) and returns (codes int8 [n, k] in -1..2, d uint16 [n, k / block]: the
# half scale of every block as its bits).
def _trit(q: np.ndarray, mult) -> np.ndarray:
    v = (q.astype(np.int64) * mult) & 0xFF
    return ((v * 3) >> 8) - 1


def _crumbs(qs: np.ndarray) -> np.ndarray:
    """uint8 [..., m] -> int8 [..., m, 4]: the four 2-bit fields of each byte, low first."""
    q = qs.astype(np.int64)[..., None] >> (2 * np.arange(4))
    return (q & 3).astype(np.int8)


def _u16(b: np.ndarray) -> np.ndarray:
    b = b.astype(np.uint16)
    return b[..., 0] | (b[..., 1] << 8)


def _dec_q2_0(rows: np.ndarray, blk: int):
    n = rows.shape[0]
    b = rows.reshape(n, -1, 2 + blk // 4)
    codes = (
        _crumbs(b[..., 2:]).reshape(n, -1) - 1
    )  # value j: byte j / 4, bits 2 (j % 4)
    return codes.astype(np.int8), _u16(b[..., 0:2])


def _dec_q1_0_g128(rows: np.ndarray, blk: int):
    n = rows.shape[0]
    b = rows.reshape(n, -1, 18)
    bits = np.unpackbits(b[..., 2:], axis=-1, bitorder="little").reshape(n, -1)
    return (2 * bits.astype(np.int8) - 1), _u16(b[..., 0:2])


def _ptq1_0_trits(qs: np.ndarray, qh: np.ndarray) -> np.ndarray:
    """qs uint8 [..., 24], qh [..., 2] -> codes [..., 128] in ik's value order."""
    lead = qs.shape[:-1]
    n5 = np.arange(5)
    a = _trit(qs[..., :16, None], _POW3[n5])  # [.., m, n]: value 16 n + m
    b = _trit(qs[..., 16:24, None], _POW3[n5])  # value 80 + 8 n + m
    c = _trit(qh[..., :, None], _POW3[np.arange(4)])  # value 120 + 2 n + h
    return np.concatenate(
        [
            np.swapaxes(a, -1, -2).reshape(*lead, 80),
            np.swapaxes(b, -1, -2).reshape(*lead, 40),
            np.swapaxes(c, -1, -2).reshape(*lead, 8),
        ],
        -1,
    )


def _dec_ptq1_0(rows: np.ndarray, blk: int):
    n = rows.shape[0]
    b = rows.reshape(n, -1, 28)
    codes = _ptq1_0_trits(b[..., 0:24], b[..., 24:26]).reshape(n, -1)
    return codes.astype(np.int8), _u16(b[..., 26:28])


def _iq1_bn_codes(b: np.ndarray) -> np.ndarray:
    """block_iq1_bn uint8 [..., 13] -> codes [..., 64] (dequantize_row_iq1_bn)."""
    lead = b.shape[:-1]
    ql = b[..., 0:12].reshape(*lead, 4, 3)
    main = _trit(ql[..., None], _IQ1BN_MULT).reshape(*lead, 4, 15)
    last = _trit(b[..., 12, None], _IQ1BN_MULT[:4])
    return np.concatenate([main, last[..., None]], -1).reshape(*lead, 64)


def _groups(rows: np.ndarray, nbytes: int):
    """Rows of whole groups of 8 -> [G, nb, nbytes] blocks and the group count."""
    G = rows.shape[0] // 8
    return rows.reshape(G, -1, nbytes), G


def _dec_q2_0_r8(rows: np.ndarray, blk: int):
    # block_q2_0_r8 {d[8]; qs[128]}: row k, half p, run i: qs[64 p + 32 h + 4 k + i]
    # holds values 32 p + 16 h + 4 t + i in bits 2 t (repack_q2_0)
    g, G = _groups(rows, 16 + 128)
    nb = g.shape[1]
    d = _u16(g[..., 0:16].reshape(G, nb, 8, 2))  # [G, nb, k]
    q = _crumbs(g[..., 16:].reshape(G, nb, 2, 2, 8, 4))  # [G, nb, p, h, k, i, t]
    q = q.transpose(0, 4, 1, 2, 3, 6, 5).reshape(G * 8, nb * 64)
    return (q - 1).astype(np.int8), d.transpose(0, 2, 1).reshape(G * 8, nb)


def _dec_pq2_0_r8(rows: np.ndarray, blk: int):
    # block_pq2_0_r8 {d[8]; qs[256]}: qs[64 j + 32 h + 4 k + i] holds values
    # 32 j + 16 h + 4 s + i of row k in bits 2 s (repack_pq2_0_r8)
    g, G = _groups(rows, 16 + 256)
    nb = g.shape[1]
    d = _u16(g[..., 0:16].reshape(G, nb, 8, 2))
    q = _crumbs(g[..., 16:].reshape(G, nb, 4, 2, 8, 4))  # [G, nb, j, h, k, i, s]
    q = q.transpose(0, 4, 1, 2, 3, 6, 5).reshape(G * 8, nb * 128)
    return (q - 1).astype(np.int8), d.transpose(0, 2, 1).reshape(G * 8, nb)


def _dec_q1_0_g128_r8(rows: np.ndarray, blk: int):
    # block_q1_0_g128_r8 {d[8]; qs[128]}: bit 2 i + e of qs[32 l + 4 k + j] is
    # value 32 l + 8 i + 4 e + j of row k (dequantize_row_q1_0_g128_r8)
    g, G = _groups(rows, 16 + 128)
    nb = g.shape[1]
    d = _u16(g[..., 0:16].reshape(G, nb, 8, 2))
    bits = np.unpackbits(g[..., 16:], axis=-1, bitorder="little")
    bits = bits.reshape(G, nb, 4, 8, 4, 4, 2)  # [G, nb, l, k, j, i, e]
    q = bits.transpose(0, 3, 1, 2, 5, 6, 4).reshape(G * 8, nb * 128)
    return (2 * q.astype(np.int8) - 1), d.transpose(0, 2, 1).reshape(G * 8, nb)


def _dec_ptq1_0_r8(rows: np.ndarray, blk: int):
    # block_ptq1_0_r8 {d[8]; block_iq1_bn qs[16]}: value 4 j + i of row k is code
    # 32 j + 4 k + i of the 16 IQ1_BN blocks (dequantize_row_ptq1_0_r8)
    g, G = _groups(rows, 16 + 208)
    nb = g.shape[1]
    d = _u16(g[..., 0:16].reshape(G, nb, 8, 2))
    c = _iq1_bn_codes(g[..., 16:].reshape(G, nb, 16, 13)).reshape(G, nb, 32, 8, 4)
    q = c.transpose(0, 3, 1, 2, 4).reshape(G * 8, nb * 128)
    return q.astype(np.int8), d.transpose(0, 2, 1).reshape(G * 8, nb)


_DECODERS: Dict[str, Callable] = {
    "Q2_0": _dec_q2_0,
    "PQ2_0": _dec_q2_0,
    "Q1_0_G128": _dec_q1_0_g128,
    "PTQ1_0": _dec_ptq1_0,
    "Q2_0_R8": _dec_q2_0_r8,
    "PQ2_0_R8": _dec_pq2_0_r8,
    "Q1_0_G128_R8": _dec_q1_0_g128_r8,
    "PTQ1_0_R8": _dec_ptq1_0_r8,
}


def decode(name: str, rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """uint8 rows [n, row_bytes] of a source type -> (codes int8 [n, k], half scales uint16 [n, k / block])."""
    blk, _group = SOURCES[name]
    return _DECODERS[name](np.ascontiguousarray(rows, dtype=np.uint8), blk)


def decode_i2s(data: np.ndarray, n_elems: int) -> Tuple[np.ndarray, np.float32]:
    """The bytes of a whole I2_S tensor -> (codes int8 [n_elems] in -1..2, its float scale)."""
    a = np.ascontiguousarray(data, dtype=np.uint8).reshape(-1)
    x = a[: n_elems // 4].reshape(
        -1, 32
    )  # block of 128: value 32 g + j at bits 6 - 2 g of byte j
    q = (x[:, None, :].astype(np.int64) >> (6 - 2 * np.arange(4))[None, :, None]) & 3
    d = a[n_elems // 4 : n_elems // 4 + 4].view("<f4")[0]
    return (q.reshape(-1) - 1).astype(np.int8), np.float32(d)


# ------------------------------------------------------------------ encoders
def encode_iq2_bn(codes: np.ndarray, d32: np.ndarray) -> np.ndarray:
    """codes int8 [n, k] in -1..2, row scales float32 [n] -> IQ2_BN rows uint8 [n, 4 + k / 4]."""
    n, k = codes.shape
    q = (
        (codes + 1).astype(np.uint8).reshape(n, k // 64, 4, 16)
    )  # value 16 s + j: byte j, bits 2 s
    body = q[:, :, 0] | (q[:, :, 1] << 2) | (q[:, :, 2] << 4) | (q[:, :, 3] << 6)
    out = np.empty((n, 4 + k // 4), np.uint8)
    out[:, 0:4] = np.ascontiguousarray(d32, "<f4").reshape(n, 1).view(np.uint8)
    out[:, 4:] = body.reshape(n, k // 4)
    return out


def _pack_1bn(t: np.ndarray) -> np.ndarray:
    """digits uint8 [..., 64] in 0..2 -> block_iq1_bn [..., 13] (IQ1BNQuantizer::pack_1bn)."""
    lead = t.shape[:-1]
    t = t.astype(np.int64).reshape(*lead, 4, 16)
    idx = (t[..., :15].reshape(*lead, 4, 3, 5) * _POW3[:5]).sum(-1)  # [.., 4, 3]
    ql = (256 * idx + 242) // 243
    v13 = (t[..., 15] * _POW3[:4]).sum(-1)
    extra = (256 * v13 + 242) // 243
    out = np.empty((*lead, 13), np.uint8)
    out[..., 0:12] = ql.reshape(*lead, 12)
    out[..., 12] = extra
    return out


def encode_iq1_bn(codes: np.ndarray, d16: np.ndarray) -> np.ndarray:
    """codes int8 [n, k] in -1..1, half row scales uint16 [n] -> IQ1_BN rows uint8 [n, 2 + 13 k / 64]."""
    n, k = codes.shape
    blocks = _pack_1bn((codes + 1).reshape(n, k // 64, 64))
    out = np.empty((n, 2 + 13 * (k // 64)), np.uint8)
    out[:, 0:2] = np.ascontiguousarray(d16, "<u2").reshape(n, 1).view(np.uint8)
    out[:, 2:] = blocks.reshape(n, -1)
    return out


def encode_q2(codes: np.ndarray, d16: np.ndarray) -> np.ndarray:
    """codes int8 [n, k] in -1..2, half scales uint16 [n, k / B] -> rows of blocks of B
    values, uint8 [n, k / B * (2 + B / 4)]: Q2_0 for B = 64, PQ2_0 for B = 128."""
    n, k = codes.shape
    nb = d16.shape[1]
    q = (
        (codes + 1).astype(np.uint8).reshape(n, nb, k // nb // 4, 4)
    )  # value j: byte j / 4, bits 2 (j % 4)
    out = np.empty((n, nb, 2 + k // nb // 4), np.uint8)
    out[..., 0:2] = np.ascontiguousarray(d16, "<u2").reshape(n, nb, 1).view(np.uint8)
    out[..., 2:] = q[..., 0] | (q[..., 1] << 2) | (q[..., 2] << 4) | (q[..., 3] << 6)
    return out.reshape(n, -1)


def _f16_to_f32(d16: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(d16, np.uint16).view(np.float16).astype(np.float32)


# ------------------------------------------------------------------ the plan of a tensor
def _rows_of(t: GGMLType, tensor) -> Tuple[Tuple[int, ...], int]:
    """(leading shape of the rows, k) of a ReaderTensor of a source type."""
    ne = [int(x) for x in tensor.shape]
    return tuple(reversed(ne[1:])), ne[0]


def _fail(tensor, t: GGMLType, why: str) -> GGMLTypeError:
    return GGMLTypeError(
        f"GGUF tensor {tensor.name}: type {t.name} (ggml id {int(t)}, {IK_SOURCE}): {why}."
    )


def _scan(t: GGMLType, tensor) -> bool:
    """Whether every row of the tensor has one scale throughout (all its block
    scales the same bits). Reads only the scale fields."""
    lead, k = _rows_of(t, tensor)
    data = np.asarray(tensor.data)
    if t.name == "I2_S":
        return True
    rows = data.reshape(-1, data.shape[-1])
    blk, group = SOURCES[t.name]
    nb = k // blk
    if group == 1:
        off = 26 if t.name == "PTQ1_0" else 0
        d = rows.reshape(rows.shape[0], nb, -1)[..., off : off + 2]
        d = np.ascontiguousarray(d).reshape(rows.shape[0], nb * 2).view("<u2")
        return bool((d == d[:, :1]).all())
    gb = rows.shape[1] * 8 // nb  # bytes a group block
    d = rows.reshape(-1, nb, gb)[..., 0:16].reshape(-1, nb, 8, 2)
    d = np.ascontiguousarray(d).view("<u2")[..., 0]  # [G, nb, k]
    return bool((d == d[:, :1, :]).all())


def _choice(name: str, one_scale: bool) -> str:
    if not one_scale:
        return "Q2_0" if SOURCES[name][0] == 64 else "PQ2_0"
    return "IQ1_BN" if name in _BASE3 else "IQ2_BN"


def _check_shape(t: GGMLType, tensor) -> None:
    lead, k = _rows_of(t, tensor)
    blk, group = SOURCES[t.name]
    if k % 64:
        raise _fail(
            tensor, t, f"a row of {k} values is not a whole number of blocks of 64"
        )
    if t.name == "I2_S":
        n = k * int(np.prod(lead, dtype=np.int64))
        if n % 128 or len(lead) > 1:
            raise _fail(
                tensor,
                t,
                f"{n} values in {len(lead) + 1} dims: an I2_S tensor is a matrix of whole blocks of 128",
            )
        return
    if k % blk:
        raise _fail(
            tensor, t, f"a row of {k} values is not a whole number of blocks of {blk}"
        )
    if group > 1 and (not lead or lead[-1] % group):
        raise _fail(
            tensor,
            t,
            f"{lead[-1] if lead else 1} rows do not form whole groups of {group}",
        )


def served_type_of(t: GGMLType, tensor):
    """The type ``recode`` gives this tensor (raises if SGLang cannot serve it)."""
    _check_shape(t, tensor)
    target = BY_NAME[_choice(t.name, _scan(t, tensor))]
    if not served_today(target):
        raise _fail(tensor, t, f"served as {target.name}, and {why_not_served(target)}")
    return target


def recode(t: GGMLType, tensor) -> Tuple[GGMLType, np.ndarray]:
    """(served type, uint8 rows [..., rows, served row bytes]) of a ReaderTensor of a source type."""
    target = served_type_of(t, tensor)
    lead, k = _rows_of(t, tensor)
    if t.name == "I2_S":
        codes, d = decode_i2s(tensor.data, k * int(np.prod(lead, dtype=np.int64)))
        codes = codes.reshape(-1, k)
        out = encode_iq2_bn(codes, np.full(codes.shape[0], d, np.float32))
        return target, out.reshape(*lead, out.shape[-1])
    if target.name == t.name:
        return target, np.asarray(tensor.data)
    data = np.asarray(tensor.data)
    rows = data.reshape(-1, data.shape[-1])
    n = rows.shape[0]
    _blk, group = SOURCES[t.name]
    step = max(group, _CHUNK_BYTES // max(1, rows.shape[1]) // group * group)
    parts = []
    for r0 in range(0, n, step):
        codes, d16 = decode(t.name, rows[r0 : r0 + step])
        if target.name == "IQ2_BN":
            parts.append(encode_iq2_bn(codes, _f16_to_f32(d16[:, 0])))
        elif target.name == "IQ1_BN":
            parts.append(encode_iq1_bn(codes, d16[:, 0]))
        else:
            parts.append(encode_q2(codes, d16))
    out = np.concatenate(parts, 0)
    return target, out.reshape(*lead, out.shape[-1])


# ------------------------------------------------------------------ reader checks
def check_ids_by_size(reader, tensors) -> None:
    """Ids 142 and 143 meant IQ2_TN / IQ1_TN in ik_llama.cpp before 2024-10-24.

    The file does not say which; the bytes a tensor takes do: each tensor of
    these ids must take exactly the bytes of its PQ2_0 / PTQ1_0 rows (up to
    the file's alignment) and not those of the old type. Raises otherwise.
    """
    if not any(
        int(getattr(x.tensor_type, "value", -1)) in OLD_MEANINGS for x in tensors
    ):
        return
    align = int(getattr(reader, "alignment", 32))
    starts = sorted({int(x.data_offset) for x in tensors})
    end = len(reader.data)
    for x in tensors:
        tid = int(getattr(x.tensor_type, "value", -1))
        if tid not in OLD_MEANINGS:
            continue
        i = int(np.searchsorted(starts, int(x.data_offset), side="right"))
        extent = (starts[i] if i < len(starts) else end) - int(x.data_offset)
        name, blk, size, meta = OLD_MEANINGS[tid]
        ne = [int(v) for v in x.shape]
        old = None
        if ne[0] % blk == 0:
            old = int(np.prod(ne[1:], dtype=np.int64)) * (meta + ne[0] // blk * size)
        fits_new = int(x.n_bytes) <= extent < int(x.n_bytes) + align
        fits_old = old is not None and old <= extent < old + align
        if fits_new and not fits_old:
            continue
        t = x.tensor_type
        if fits_new:
            why = (
                f"a tensor of this shape takes the same bytes as {name}, the type id "
                f"{tid} meant before ik_llama.cpp 5c42877a: refusing rather than guessing"
            )
        elif fits_old:
            why = (
                f"its bytes are those of {name}, the type id {tid} meant before "
                f"ik_llama.cpp 5c42877a, which SGLang does not read; requantise the file"
            )
        else:
            why = f"it takes {extent} bytes, not the {x.n_bytes} of its {t.name} rows"
        raise GGMLTypeError(f"{x.name}: ggml type id {tid} ({t.name}): {why}")


def check_prism(reader) -> None:
    """Refuse a file of Hadamard-rotated weights while SGLang has no code to undo the rotation."""
    if reader.fields.get(PRISM_KEY) is None:
        return
    import importlib.util

    if importlib.util.find_spec(HADAMARD_MODULE) is None:
        raise GGMLTypeError(
            f"this GGUF declares {PRISM_KEY}: its weights are stored Hadamard-rotated "
            f"and are served only with the rotations applied, which this SGLang "
            f"cannot do ({HADAMARD_MODULE} is missing)"
        )


def i2s_tensor_bytes(t, ne) -> Optional[int]:
    """The bytes of an I2_S tensor (ik's ggml_nbytes), None for any other type."""
    if not (isinstance(t, GGMLType) and t.name == "I2_S"):
        return None
    return i2s_bytes(int(np.prod([int(v) for v in ne], dtype=np.int64)))
