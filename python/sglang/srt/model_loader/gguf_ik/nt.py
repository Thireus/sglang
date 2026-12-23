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
    if cols is None or vals is None:
        raise GGMLTypeError(
            f"{name}: {t.name} has only one of its exact-column companions "
            f"({COLS_SUFFIX}, {VALS_SUFFIX})"
        )
    if int(vals.tensor_type) != 30:
        raise GGMLTypeError(
            f"{name}{VALS_SUFFIX}: exact-column values of type "
            f"{getattr(vals.tensor_type, 'name', int(vals.tensor_type))}; SGLang "
            f"reads the bf16 values llama-quantize writes"
        )
    c = np.asarray(cols.data).astype(np.int64)
    n = c.size // mats if mats else 0
    if int(cols.tensor_type) != 26 or n == 0 or c.size != mats * n:
        raise GGMLTypeError(
            f"{name}{COLS_SUFFIX}: expected int32 columns for {mats} matrices"
        )
    if n > NT_EXACT_COLUMNS:
        raise GGMLTypeError(
            f"{name}: {n} exact columns a matrix; SGLang carries at most "
            f"{NT_EXACT_COLUMNS}"
        )
    c = c.reshape(mats, n)
    if (c < 0).any() or (c >= k).any():
        raise GGMLTypeError(f"{name}{COLS_SUFFIX}: a column outside [0, {k})")
    v = np.ascontiguousarray(vals.data).view("<u2")
    if v.size != mats * n * rows:
        raise GGMLTypeError(
            f"{name}{VALS_SUFFIX}: {v.size} values, expected {mats} x {n} x {rows}"
        )
    v = v.reshape(mats, n, rows)
    trailer = np.zeros((mats, rows, 2 * NT_EXACT_COLUMNS), "<u2")
    trailer[:, :, :n] = c[:, None, :]
    trailer[:, :, NT_EXACT_COLUMNS : NT_EXACT_COLUMNS + n] = v.transpose(0, 2, 1)
    out[..., rb:] = trailer.view(np.uint8).reshape(out.shape[:-1] + (NT_EXACT_BYTES,))
    return out


def _pad4(x: int) -> int:
    return (x + 3) // 4 * 4


def _columns(t: GGMLType, row_bytes: int, name: Optional[str] = None) -> int:
    """Values in a row of ``row_bytes`` bytes (the file's layout) of NT type ``t``."""
    nb = max(1, (row_bytes - 6) // (NT_TYPES[t.name] + 1))
    for b in range(max(1, nb - 2), nb + 3):
        if row_size(t, b * t.blck_size) == row_bytes:
            return b * t.blck_size
    raise GGMLTypeError(f"{name or t.name}: {row_bytes} bytes is not a row of {t.name}")
