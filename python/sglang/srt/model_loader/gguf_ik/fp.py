# SPDX-License-Identifier: Apache-2.0
"""The FP4 and FP8 tensors of GGUF files: MXFP4, NVFP4 and the FP8 E4M3 types.

The GGUF model path serves four of these layouts as they are (ik_llama.cpp
789e8921, ggml-common.h and ggml.c):

* MXFP4 (39): blocks of 32 values in 17 bytes, an E8M0 exponent then 16 bytes of
  E2M1 nibbles (value j in the low nibble of byte j, value j + 16 in the high one).
* NVFP4_KS (168): a float row scale, then blocks of 64 values in 36 bytes: four
  UE4M3 scales (one for 16 values) then 32 bytes of E2M1 nibbles.
* F8_E4M3_KS (169): a 16-byte row header whose first four bytes are a float row
  scale (the rest zero), then one E4M3 byte a value.
* F8_E4M3_B128 (170): blocks of 128 values, a float scale then 128 E4M3 bytes.

Two more are converted at load, as ik_llama.cpp's loader converts them
(llama-model-loader.cpp import_nvfp4, import_f8_e4m3, read_nvfp4_rows):

* NVFP4 (40, the type llama.cpp writes): the same 36-byte blocks without a row
  scale; ``<base>.scale`` (one value, or one an expert) is the row scale, and the
  rows become NVFP4_KS rows.
* F8_E4M3 (43): one E4M3 byte a value without a scale; ``<base>.scale`` (one value,
  one an expert, or one a row) is the row scale, and the rows become F8_E4M3_KS rows.

MXFP4_R8 (353) is MXFP4 regrouped by 8 rows and is restored to MXFP4 (repack.py).
``<base>.input_scale`` is the activation scale of a W4A4 / W8A8 checkpoint.
ik_llama.cpp uses it by default (precision ``auto``): it quantises the activations
of such a weight to FP4 or FP8. The GGUF path here keeps every activation in 16
bits, so these tensors are not used, and the log says how many a file has.
A ``.scale`` beside a type that carries its own scales is refused: ik_llama.cpp
folds such scales into the rows only for its inkling2 and minimax-m3 models. A
``.scale`` or ``.input_scale`` that belongs to no FP weight of the model is refused
or named in the log (``check_companions``). E4M3 bytes 0x7f and 0xff are NaN in
every reader and are refused.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np

from sglang.srt.model_loader.gguf_ik.types import (
    BY_NAME,
    FP_LOAD_AS,
    GGMLType,
    GGMLTypeError,
    row_size,
)

logger = logging.getLogger(__name__)

SCALE_SUFFIX = ".scale"
INPUT_SCALE_SUFFIX = ".input_scale"

# The served types (ggml ids) whose rows this module hands to the GGUF model path.
FP_SERVED_IDS = frozenset({39, 168, 169, 170})
# Every type of this module (ggml ids): the served ones, the converted ones and MXFP4_R8.
FP_IDS = FP_SERVED_IDS | frozenset({40, 43, 353})

F8_KS_HEADER = 16


def companion_names(name: str) -> Tuple[str, str]:
    """(scale, input_scale) tensor names of the weight ``name`` (ik: the name up to
    its last dot, plus the suffix)."""
    base = name[: name.rfind(".")] if "." in name else name
    return base + SCALE_SUFFIX, base + INPUT_SCALE_SUFFIX


def is_companion(name: str) -> bool:
    return name.endswith((SCALE_SUFFIX, INPUT_SCALE_SUFFIX))


def companions_of(tensor, found: dict) -> Optional[Tuple]:
    """The (scale, input_scale) ReaderTensors of an FP tensor among ``found``, or
    None when ``tensor`` is not of an FP type."""
    t = tensor.tensor_type
    if int(t) not in FP_IDS:
        return None
    s, i = companion_names(tensor.name)
    return found.get(s), found.get(i)


def _own_scales(name: str, t) -> GGMLTypeError:
    return GGMLTypeError(
        f"GGUF tensor {name}: type {t.name} carries its own scales and has a "
        f"{SCALE_SUFFIX} companion as well; ik_llama.cpp folds such per-expert "
        f"scales into the rows only for its inkling2 and minimax-m3 models, "
        f"which this loader does not do"
    )


def check_companions(path: str, companions: dict, taken: dict) -> None:
    """Say what becomes of every ``.scale`` / ``.input_scale`` tensor of a file.

    ``companions`` maps such a name to its tensor, ``taken`` the name of every tensor
    the model takes to its ggml type. A scale the rows of an NVFP4 / F8_E4M3 weight
    are converted with passes; the activation scales of FP weights are counted in the
    log; a scale of a weight that is served without it is refused; the scales of
    weights this model does not take are named in the log.
    """
    activation, unused = [], []
    for name in companions:
        if name in taken or not is_companion(name):
            continue
        base, suffix = name[: name.rfind(".")], name[name.rfind(".") :]
        t = taken.get(base + ".weight")
        if t is None:
            unused.append(name)
        elif suffix == INPUT_SCALE_SUFFIX:
            (activation if int(t) in FP_IDS else unused).append(name)
        elif t.name not in FP_LOAD_AS:
            if int(t) in FP_IDS:
                raise _own_scales(base + ".weight", t)
            raise GGMLTypeError(
                f"GGUF tensor {name}: a scale of {base}.weight, whose type {t.name} "
                f"SGLang serves without one; refusing to drop it"
            )
    if activation:
        logger.info(
            "%s: %d %s tensors (activation scales of FP4 / FP8 weights) are not "
            "used: activations stay in 16 bits",
            path,
            len(activation),
            INPUT_SCALE_SUFFIX,
        )
    if unused:
        logger.warning(
            "%s: %d scale tensors belong to no FP4 / FP8 weight of this model and are "
            "not used: %s",
            path,
            len(unused),
            ", ".join(sorted(unused)),
        )


def check_shape(t: GGMLType, tensor) -> None:
    """Refuse, by the tensor's name, a shape of an FP type its rows cannot have."""
    ne = [int(d) for d in tensor.shape]
    if t.name == "MXFP4_R8" and (len(ne) < 2 or ne[1] % 8):
        raise GGMLTypeError(
            f"GGUF tensor {tensor.name}: MXFP4_R8 holds groups of 8 rows; "
            f"its shape is {ne}"
        )
    if t.name in ("F8_E4M3", "F8_E4M3_KS") and ne[0] % 8:
        raise GGMLTypeError(
            f"GGUF tensor {tensor.name}: a {t.name} row of {ne[0]} values; the "
            f"dequantiser reads units of 8"
        )


def _values(name: str, tensor) -> np.ndarray:
    """A scale companion as float32 values (F32, F16 or BF16, as ik's read_scale)."""
    tid = int(tensor.tensor_type)
    raw = np.ascontiguousarray(tensor.data)
    if tid == 0:
        return raw.view(np.float32).reshape(-1).astype(np.float32)
    if tid == 1:
        return raw.view(np.float16).reshape(-1).astype(np.float32)
    if tid == 30:
        u = raw.view(np.uint16).reshape(-1).astype(np.uint32) << 16
        return u.view(np.float32)
    raise GGMLTypeError(
        f"GGUF tensor {name}: a scale of ggml type {tid}; SGLang reads F32, F16 "
        f"and BF16 scales"
    )


def _row_scales(name: str, scale, shape, allow_rows: bool) -> np.ndarray:
    """One float32 scale for every row of a tensor of byte shape ``shape``, from its
    ``.scale`` companion: one value, one an expert (ik's valid_scale_shape), or
    (F8_E4M3 only) one a row. ik reads the scale of row r as
    ``scales[r]`` when there is one a row, else ``scales[(r / ne1) % n]``."""
    rows = shape[-2]
    mats = int(np.prod(shape[:-2])) if len(shape) > 2 else 1
    if scale is None:
        return np.ones(mats * rows, np.float32)
    v = _values(companion_names(name)[0], scale)
    dims = [int(d) for d in scale.shape]
    one_dim = int(np.prod(dims)) == dims[0]
    if one_dim and v.size == 1:
        return np.full(mats * rows, v[0], np.float32)
    if one_dim and v.size == mats:
        return np.repeat(v, rows)
    if allow_rows and v.size == mats * rows:
        return v.astype(np.float32)
    raise GGMLTypeError(
        f"GGUF tensor {name}: its {SCALE_SUFFIX} has {v.size} values of shape "
        f"{dims}; expected one value or one for each of {mats} experts"
        + (f" or one for each of {mats * rows} rows" if allow_rows else "")
    )


def _refuse_nan(name: str, t: GGMLType, e4m3: np.ndarray) -> None:
    if ((e4m3 & 0x7F) == 0x7F).any():
        n = int(((e4m3 & 0x7F) == 0x7F).sum())
        raise GGMLTypeError(
            f"GGUF tensor {name}: type {t.name} holds {n} E4M3 NaN codes "
            f"(0x7f / 0xff); refusing a weight that is not a number"
        )


def nvfp4_to_ks(name: str, data: np.ndarray, scale=None) -> np.ndarray:
    """NVFP4 rows uint8 [..., rows, K / 64 * 36] -> NVFP4_KS rows [..., rows, 4 + K / 64 * 36]."""
    s = _row_scales(name, scale, data.shape, allow_rows=False)
    out = np.empty(data.shape[:-1] + (4 + data.shape[-1],), np.uint8)
    out[..., 4:] = data
    out[..., :4] = s.reshape(data.shape[:-1] + (1,)).astype("<f4").view(np.uint8)
    return out


def f8_to_ks(name: str, data: np.ndarray, scale=None) -> np.ndarray:
    """F8_E4M3 rows uint8 [..., rows, K] -> F8_E4M3_KS rows [..., rows, 16 + K]."""
    s = _row_scales(name, scale, data.shape, allow_rows=True)
    if not np.isfinite(s).all():
        raise GGMLTypeError(f"GGUF tensor {name}: its {SCALE_SUFFIX} is not finite")
    out = np.zeros(data.shape[:-1] + (F8_KS_HEADER + data.shape[-1],), np.uint8)
    out[..., F8_KS_HEADER:] = data
    out[..., :4] = s.reshape(data.shape[:-1] + (1,)).astype("<f4").view(np.uint8)
    return out


def served_rows(t: GGMLType, name: str, data: np.ndarray, pair=None) -> np.ndarray:
    """The rows of an FP tensor of type ``t`` as the GGUF model path serves them.

    ``data`` is uint8 [..., rows, row_bytes] as the file stores it; ``pair`` the
    (scale, input_scale) companions (``companions_of``) or None.
    """
    scale = pair[0] if pair else None
    data = np.asarray(data)
    if data.ndim < 2:
        raise GGMLTypeError(
            f"GGUF tensor {name}: an FP tensor of {data.ndim} dimension"
        )
    if t.name == "MXFP4_R8":
        from sglang.srt.model_loader.gguf_ik.repack import undo_repack

        t, data = BY_NAME["MXFP4"], undo_repack(t, data)[1]
    if t.name in FP_LOAD_AS:
        if t.name == "NVFP4":
            return nvfp4_to_ks(name, data, scale)
        _refuse_nan(name, t, data)
        return f8_to_ks(name, data, scale)
    if scale is not None:
        raise _own_scales(name, t)
    if t.name == "F8_E4M3_KS":
        _refuse_nan(name, t, data[..., F8_KS_HEADER:])
    elif t.name == "F8_E4M3_B128":
        blocks = data.reshape(data.shape[:-1] + (-1, 132))
        _refuse_nan(name, t, blocks[..., 4:])
    return data


def served_row_bytes(t: GGMLType, k: int) -> int:
    """Bytes of a served row of ``k`` values of FP type ``t``."""
    return row_size(BY_NAME[FP_LOAD_AS.get(t.name, t.name)], k)
