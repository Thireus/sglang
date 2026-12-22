# SPDX-License-Identifier: Apache-2.0
"""The exact columns of ik_llama.cpp's nibble trellis types IQ4_NT and IQ3_NT.

When llama-quantize writes an NT tensor with an imatrix, it leaves the four input
columns of largest importance out of the code search and keeps their error in two
companion tensors: ``<name>.nt_cols`` (int32, the four columns of each matrix) and
``<name>.nt_vals`` (bf16, for each matrix, column and row: the source weight minus
the dequantised code). ik_llama.cpp adds ``vals[j] * x[cols[j]]`` to the product
of the matrix (GGML_OP_ADD_EXACT_COLS). Without them the codes alone are wrong on
exactly those columns.

The loader appends both to every row of the tensor, so that a row carries them
through merged layers, expert stacking and row splits: ``NT_EXACT_BYTES`` bytes,
four little-endian uint16 columns, then the four bf16 corrections of the row. A
tensor without companions (quantised without an imatrix) gets zero corrections;
the dequantiser adds a correction to its column unless it is zero. The loader also
zeroes the bytes between the block scales and the codes, as ik's quantiser writes
them: the symbol stream of a row starts from zeros, so a kernel may read the word
before the codes as that start.

Limits of the trailer, each refused by name: at most four exact columns a
matrix, bf16 values, and rows of at most 65,536 values when the companions are
given (a column is 16 bits). The companions must have the shapes ik_llama.cpp
requires (cols [n, matrices], vals [rows, n, matrices]).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from sglang.srt.model_loader.gguf_ik.types import (
    NT_EXACT_BYTES,
    NT_EXACT_COLUMNS,
    NT_TYPES,
    GGMLType,
    GGMLTypeError,
    row_size,
)

COLS_SUFFIX = ".nt_cols"
VALS_SUFFIX = ".nt_vals"
# the trailer keeps a column in 16 bits: rows with exact columns hold at most
# NT_MAX_COLUMN + 1 values
NT_MAX_COLUMN = 0xFFFF


def companion_names(name: str):
    """(cols, vals) tensor names llama-quantize gives the companions of ``name``."""
    base = name[: -len(".weight")] if name.endswith(".weight") else name
    return base + COLS_SUFFIX, base + VALS_SUFFIX


def with_exact_columns(
    t: GGMLType, name: str, data: np.ndarray, cols=None, vals=None
) -> np.ndarray:
    """Rows uint8 [..., row_size] of an NT tensor -> uint8 [..., row_size + NT_EXACT_BYTES].

    ``data`` is [rows, row_bytes] for a matrix or [matrices, rows, row_bytes] for
    stacked experts. ``cols`` / ``vals`` are the companion ReaderTensors (both or
    neither).
    """
    if t.name not in NT_TYPES:
        raise ValueError(f"{name}: {t.name} is not an NT type")
    if data.ndim not in (2, 3):
        raise GGMLTypeError(f"{name}: an NT tensor of {data.ndim} dimensions")
    rows, rb = data.shape[-2], data.shape[-1]
    mats = data.shape[0] if data.ndim == 3 else 1
    k = _columns(t, rb, name)
    out = np.zeros(data.shape[:-1] + (rb + NT_EXACT_BYTES,), np.uint8)
    out[..., :rb] = data
    nb = k // t.blck_size
    out[..., 4 + nb : _pad4(4 + nb + 2)] = 0
    if cols is None and vals is None:
        return out
    cname, vname = companion_names(name)
    if cols is None or vals is None:
        raise GGMLTypeError(
            f"{name}: {t.name} has only one of its exact-column companions: "
            f"{(vals if cols is None else cols).name}, not "
            f"{vname if vals is None else cname}"
        )
    cname, vname = cols.name, vals.name
    if int(vals.tensor_type) != 30:
        raise GGMLTypeError(
            f"{vname}: exact-column values of type "
            f"{getattr(vals.tensor_type, 'name', int(vals.tensor_type))}; SGLang "
            f"reads the bf16 values llama-quantize writes"
        )
    if int(cols.tensor_type) != 26:
        raise GGMLTypeError(f"{cname}: exact columns must be int32")
    # ik_llama.cpp's create_nt_companions: cols ne = [n, matrices], vals ne =
    # [rows, n, matrices] (ggml order, missing dimensions are 1)
    cne, vne = _ne(cols), _ne(vals)
    n = cne[0]
    if cne[1:] != (mats, 1, 1) or vne != (rows, n, mats, 1):
        raise GGMLTypeError(
            f"{name}: exact-column companions of unexpected shapes: {cname} "
            f"{list(cne[: max(1, len(cols.shape))])} and {vname} "
            f"{list(vne[: max(1, len(vals.shape))])}, expected [n, {mats}] and "
            f"[{rows}, n, {mats}]"
        )
    if n == 0:
        raise GGMLTypeError(f"{cname}: no exact columns")
    if n > NT_EXACT_COLUMNS:
        raise GGMLTypeError(
            f"{name}: {n} exact columns a matrix in {cname}; SGLang carries at "
            f"most {NT_EXACT_COLUMNS}"
        )
    if k > NT_MAX_COLUMN + 1:
        raise GGMLTypeError(
            f"{name}: rows of {k} values with exact columns; SGLang keeps a column "
            f"in 16 bits, so rows with exact columns are at most "
            f"{NT_MAX_COLUMN + 1} values"
        )
    c = np.asarray(cols.data).astype(np.int64)
    if c.size != mats * n:
        raise GGMLTypeError(f"{cname}: {c.size} columns, expected {mats} x {n}")
    c = c.reshape(mats, n)
    if (c < 0).any() or (c >= k).any():
        raise GGMLTypeError(f"{cname}: a column outside [0, {k})")
    v = np.ascontiguousarray(vals.data).view("<u2")
    if v.size != mats * n * rows:
        raise GGMLTypeError(f"{vname}: {v.size} values, expected {mats} x {n} x {rows}")
    v = v.reshape(mats, n, rows)
    trailer = np.zeros((mats, rows, 2 * NT_EXACT_COLUMNS), "<u2")
    trailer[:, :, :n] = c[:, None, :]
    trailer[:, :, NT_EXACT_COLUMNS : NT_EXACT_COLUMNS + n] = v.transpose(0, 2, 1)
    out[..., rb:] = trailer.view(np.uint8).reshape(out.shape[:-1] + (NT_EXACT_BYTES,))
    return out


def _pad4(x: int) -> int:
    return (x + 3) // 4 * 4


def _ne(tensor) -> tuple:
    """A ReaderTensor's ggml shape (ne0 first), padded with ones to 4 dimensions."""
    ne = tuple(int(d) for d in tensor.shape)
    return ne + (1,) * (4 - len(ne))


def _columns(t: GGMLType, row_bytes: int, name: Optional[str] = None) -> int:
    """Values in a row of ``row_bytes`` bytes (the file's layout) of NT type ``t``."""
    nb = max(1, (row_bytes - 6) // (NT_TYPES[t.name] + 1))
    for b in range(max(1, nb - 2), nb + 3):
        if row_size(t, b * t.blck_size) == row_bytes:
            return b * t.blck_size
    raise GGMLTypeError(f"{name or t.name}: {row_bytes} bytes is not a row of {t.name}")
