# SPDX-License-Identifier: Apache-2.0
"""GGUF files of the Gyro trellis types TQ2_T, TQK6, TQK7, TQP5, TQP6 and TQP7.

The encoder of these types writes them under the ids 144 to 149, which mean IQ4_KS,
IQ2_KS, IQ4_KSS, Q8_K16, Q8_K32 and Q8_KR8 in ik_llama.cpp, and says so with the
metadata key ``agention.trellis.state_bits``. ik_llama.cpp renumbers the tensors to
the ids 162 to 167 as soon as it has read their infos (ggml.c gguf_init_from_file),
for states of 15 bits only. ``renumbering`` is that rule; the reader applies it before
it sizes a tensor, so nothing after it sees the ids of the file.

``check_sizes`` holds each renumbered tensor to the bytes the file gives it. The key
can be wrong: ``llama-quantize`` copies the metadata of its source, so a Gyro file
requantised to IQ4_KS keeps the key, and its tensors would be read as TQ2_T.

``check_architecture`` refuses the files the types come in. They declare the
architecture ``qwen4exp``; SGLang has the model (models/qwen4_exp.py) for Hugging Face
checkpoints, but no config, tensor names or weight conventions for it in the GGUF
model path.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from sglang.srt.model_loader.gguf_ik.types import (
    BY_ID,
    TRELLIS_REMAP,
    TRELLIS_REMAP_KEY,
    TRELLIS_STATE_BITS,
    GGMLTypeError,
    row_size,
)

ARCHITECTURE_KEY = "general.architecture"
REFUSED_ARCHITECTURES = {
    "qwen4exp": "SGLang's Qwen4-Exp model loads Hugging Face checkpoints only; the "
    "GGUF model path has no config, tensor name map or weight conventions for this "
    "architecture"
}


def file_name(reader) -> str:
    return str(getattr(reader.data, "filename", None) or "this GGUF")


def check_architecture(reader) -> None:
    """Refuse a file of an architecture known to have no GGUF model path here."""
    field = reader.fields.get(ARCHITECTURE_KEY)
    arch = None if field is None else field.contents()
    why = REFUSED_ARCHITECTURES.get(arch) if isinstance(arch, str) else None
    if why is not None:
        raise GGMLTypeError(
            f"{file_name(reader)} declares the architecture {arch!r}: {why}"
        )


def renumbering(reader, first=None) -> Dict[int, int]:
    """Type id in the file -> type id it means: ``TRELLIS_REMAP`` for a file with the
    key, nothing for any other file. ``first`` is the reader of the first shard of a
    split set, which holds the metadata of the whole set."""
    field = reader.fields.get(TRELLIS_REMAP_KEY)
    if field is None and first is not None:
        field = first.fields.get(TRELLIS_REMAP_KEY)
    if field is None:
        return {}
    bits, types = field.contents(), [t.name for t in field.types]
    if types != ["UINT32"] or bits != TRELLIS_STATE_BITS:
        raise GGMLTypeError(
            f"{file_name(reader)}: {TRELLIS_REMAP_KEY} is {bits!r} "
            f"({'/'.join(types).lower()}); the trellis types TQ2_T, TQK6, TQK7 and "
            f"TQP5 to TQP7 are defined for states of {TRELLIS_STATE_BITS} bits (a "
            f"uint32 key), the only width ik_llama.cpp and SGLang read"
        )
    return TRELLIS_REMAP


def check_sizes(reader, start: int, fields, remap: Dict[int, int]) -> None:
    """Every renumbered tensor takes the bytes of its type, up to the alignment."""
    if not remap:
        return
    offsets = sorted({int(f.parts[5][0]) for f in fields})
    end = len(reader.data) - int(start)
    align = int(reader.alignment)
    for f in fields:
        _nl, name_data, _nd, dims, raw_dtype, offset = f.parts
        raw = int(raw_dtype[0])
        if raw not in remap:
            continue
        name = str(bytes(name_data), encoding="utf-8")
        t = BY_ID[remap[raw]]
        ne = [int(d) for d in dims.tolist()]
        try:
            need = row_size(t, ne[0])
        except GGMLTypeError as e:
            raise GGMLTypeError(f"{name}: {e}") from None
        for d in ne[1:]:
            need *= d
        i = int(np.searchsorted(offsets, int(offset[0]), side="right"))
        room = (offsets[i] if i < len(offsets) else end) - int(offset[0])
        if not need <= room < need + align:
            raise GGMLTypeError(
                f"{name}: ggml type id {raw} is {t.name} in a file with "
                f"{TRELLIS_REMAP_KEY}, and {t.name} {ne} takes {need} bytes, but the "
                f"file has {room} there: the tensor is of another type (the key is "
                f"kept when such a file is requantised) or the file is damaged"
            )
