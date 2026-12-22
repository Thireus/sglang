# SPDX-License-Identifier: Apache-2.0
"""Which GGUF rows a row-parallel layer may cut along K under tensor parallelism.

A row-parallel layer gives each rank a contiguous slice of the packed bytes of
every row. That is a slice of the row's values only when the row is whole blocks
of a fixed size. A type whose rows start with a row header (ggml's
``row_meta_size``: the row scales of the _KS / _KT types, the block scales of
IQ4_NT / IQ3_NT, ...) does not cut that way: the ranks after the first get no
header, and the bytes of a shard are not a row of its width. IQ4_NT / IQ3_NT
rows also carry their exact columns in a trailer in the coordinates of the whole
row, and decode each value from the symbols before it in the row. Such a layer
is refused at load, by name, instead of being served wrong. Column-parallel
layers cut whole rows and are not affected.
"""

from __future__ import annotations

from typing import Optional

from sglang.srt.model_loader.gguf_ik.types import NT_TYPES, GGMLTypeError, by_id


def row_split_refusal(weight_type: int) -> Optional[str]:
    """Why rows of GGUF type ``weight_type`` cannot be cut along K, or None."""
    try:
        t = by_id(int(weight_type))
    except (GGMLTypeError, KeyError, ValueError):
        return None
    if t.name in NT_TYPES:
        return (
            f"{t.name} rows hold a header, a symbol stream decoded from the row's "
            f"start and their exact columns"
        )
    if t.row_meta > 0:
        return f"{t.name} rows start with a {t.row_meta}-byte row header"
    return None


def check_row_split(weight_type: int, layer: str, tp_size: int) -> None:
    """Refuse a row-parallel layer that would cut rows of ``weight_type`` in ``tp_size``."""
    if tp_size <= 1:
        return
    why = row_split_refusal(weight_type)
    if why is not None:
        raise GGMLTypeError(
            f"{layer or 'a row-parallel layer'}: cannot split GGUF rows along K "
            f"into {tp_size} tensor-parallel shards: {why}; serve this layer "
            f"without tensor parallelism or with a type of whole blocks"
        )
