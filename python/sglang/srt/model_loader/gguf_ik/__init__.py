# SPDX-License-Identifier: Apache-2.0
"""GGUF files with ik_llama.cpp quant types, split sets and row-interleaved repacks.

* ``types``  - the ggml / ik type table (ids, blocks, row headers, repacks).
* ``reader`` - ``IkGGUFReader``: gguf-py's reader plus the ik types.
* ``split``  - ``open_gguf``: one file, or a ``-NNNNN-of-MMMMM`` split set.
* ``repack`` - ``undo_repack``: ``_R4`` / ``_R8`` / ``_R16`` rows back to the base type.
* ``rowgroups`` - ``split_row_groups``: the three types stored as interleaved
  row groups that are not repacks, regrouped into self-contained rows.
* ``nt`` - ``with_exact_columns``: the rows of IQ4_NT / IQ3_NT with their
  exact-column companions appended.
* ``tq`` - the Gyro trellis types: the renumbering of their files' type ids.

``served_type`` / ``served_tensor`` are what the GGUF model loader calls: a
classic tensor passes through untouched, a repack is restored to its base
type, IQ1_S_R4 / IQ1_M_R4 / Q8_K_R8 rows are regrouped, IQ4_NT / IQ3_NT rows get
their exact columns appended, and a type the GGUF model path cannot serve is
refused with a message naming the tensor, the type and the reason.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from sglang.srt.model_loader.gguf_ik.nt import companion_names, with_exact_columns
from sglang.srt.model_loader.gguf_ik.reader import (
    IkGGUFReader,
    TensorInfo,
    is_ik_type,
    resolve_type,
)
from sglang.srt.model_loader.gguf_ik.repack import undo_repack
from sglang.srt.model_loader.gguf_ik.rowgroups import split_row_groups
from sglang.srt.model_loader.gguf_ik.split import (
    GGUFFile,
    GGUFSplit,
    GGUFSplitError,
    open_gguf,
)
from sglang.srt.model_loader.gguf_ik.types import (
    IK_SOURCE,
    NT_TYPES,
    QK_K,
    REPACKS,
    ROW_GROUPS,
    GGMLType,
    GGMLTypeError,
    served_today,
    why_not_served,
)

__all__ = [
    "GGMLType",
    "GGMLTypeError",
    "GGUFFile",
    "GGUFSplit",
    "GGUFSplitError",
    "IkGGUFReader",
    "TensorInfo",
    "companion_names",
    "open_gguf",
    "served_tensor",
    "served_type",
    "split_row_groups",
    "undo_repack",
]

_TRELLIS = ("IQ1_KT", "IQ2_KT", "IQ3_KT", "IQ4_KT")
# Ids that newer gguf-py releases know (MXFP4, NVFP4, Q1_0) but whose tensors the
# GGUF model path serves through the ik table, as ik_llama.cpp reads them: such a
# tensor is handled like the ik type of the same id and layout.
_IK_READ_IDS = frozenset({39, 40, 41})


def _as_ik(t):
    if not is_ik_type(t) and int(t) in _IK_READ_IDS:
        from sglang.srt.model_loader.gguf_ik.types import by_id

        return by_id(int(t))
    return t


def _refuse(name: str, t: GGMLType) -> GGMLTypeError:
    return GGMLTypeError(
        f"GGUF tensor {name}: type {t.name} (ggml id {int(t)}, {IK_SOURCE}): "
        f"{why_not_served(t)}."
    )


def served_type(tensor):
    """The type the GGUF model path will see for ``tensor`` (a ReaderTensor or TensorInfo).

    Classic types are returned as they are. A repack whose base type is served
    is returned as the base type (gguf-py's member, or the ``GGMLType`` of an
    ik base type). An ik type that is served is returned as it is. Anything
    else raises.
    """
    t = _as_ik(tensor.tensor_type)
    if not is_ik_type(t):
        return t
    from sglang.srt.model_loader.gguf_ik.ternary import is_source, served_type_of

    if is_source(t):
        # the 2-bit, 1-bit and base-3 types: written again at load in a served type
        return served_type_of(t, tensor)
    st = resolve_type(int(t.repack_of[0])) if t.name in REPACKS else t
    if t.name in ("NVFP4", "F8_E4M3"):
        from sglang.srt.model_loader.gguf_ik.types import BY_NAME, FP_LOAD_AS

        st = BY_NAME[FP_LOAD_AS[t.name]]
    if int(st) in (39, 169):
        from sglang.srt.model_loader.gguf_ik import fp

        fp.check_shape(t, tensor)
    if not served_today(st):
        raise _refuse(tensor.name, t)
    ne0 = int(tensor.shape[0])
    if is_ik_type(st) and st.name in _TRELLIS and ne0 % QK_K:
        raise GGMLTypeError(
            f"GGUF tensor {tensor.name}: type {t.name} (ggml id {int(t)}, "
            f"{IK_SOURCE}): a row of {ne0} values ends in the 32-value tail "
            f"blocks of the trellis types, which SGLang's dequantiser does not "
            f"read (it reads whole blocks of {QK_K})."
        )
    if t.name in ROW_GROUPS:
        from sglang.srt.model_loader.gguf_ik.rowgroups import check_row_groups

        check_row_groups(t, tensor.name, tensor.shape)
    return st


def served_tensor(tensor, exact: Optional[Tuple] = None) -> Tuple[object, np.ndarray]:
    """(type, data) of a ReaderTensor as the GGUF model path loads it.

    ``exact`` is the pair of companion ReaderTensors of the tensor, or None when
    the file has none: (cols, vals) of an IQ4_NT / IQ3_NT tensor
    (``companion_names``), (scale, input_scale) of an FP4 / FP8 tensor
    (``fp.companions_of``; either may be None).
    """
    t = _as_ik(tensor.tensor_type)
    if not is_ik_type(t):
        return t, tensor.data
    from sglang.srt.model_loader.gguf_ik.ternary import is_source, recode

    if is_source(t):
        return recode(t, tensor)
    st = served_type(tensor)
    if int(st) in (39, 168, 169, 170):
        from sglang.srt.model_loader.gguf_ik import fp

        return st, fp.served_rows(t, tensor.name, tensor.data, exact)
    if t.name in NT_TYPES:
        return st, with_exact_columns(
            t, tensor.name, tensor.data, *(exact or (None, None))
        )
    if t.name in REPACKS:
        _base, data = undo_repack(t, tensor.data)
        return st, data
    if t.name in ROW_GROUPS:
        return st, split_row_groups(t, tensor.data)
    return st, tensor.data
