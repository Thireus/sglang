# SPDX-License-Identifier: Apache-2.0
"""The ggml quant types of ik_llama.cpp: ids, block sizes, row headers, repacks.

gguf-py (the ``gguf`` package) knows the mainline ggml types only: no id above
41 and no row header. ik_llama.cpp adds about seventy types, and several of
them start every row with a few bytes of scales (the "row header", ggml's
``row_meta_size``) before the blocks. A GGUF file of such a type cannot be
sized, let alone read, with ``GGML_QUANT_SIZES``.

This table is the one SGLang uses for those files. ``_ROWS`` is copied from the
ik_llama.cpp source named in ``IK_SOURCE`` (``ggml.h`` enum ggml_type,
``ggml.c`` type_traits, ``ggml-common.h`` block sizes); the unit test
``test_gguf_ik_types.py`` parses that source again when it is available and
checks every id, block and size, and checks ``row_size`` against
``ggml_row_size`` of ik's libggml.

``REPACKS`` lists the row-interleaved types (``_R4`` / ``_R8`` / ``_R16``) that
hold the bytes of a base type regrouped by 4, 8 or 16 rows. ik makes them by quantising
with the base type and then repacking, so the base layout can be restored
exactly (``repack.py``). IQ1_S_R4 and IQ1_M_R4 are quantisers of their own and
are types, not repacks.
"""

from __future__ import annotations

import functools
from typing import Dict, Optional, Tuple

IK_SOURCE = "ik_llama.cpp 789e8921"

QK_K = 256

# (id, name, values a block, bytes a block, row header bytes)
_ROWS: Tuple[Tuple[int, str, int, int, int], ...] = (
    (0, "F32", 1, 4, 0),
    (1, "F16", 1, 2, 0),
    (2, "Q4_0", 32, 18, 0),
    (3, "Q4_1", 32, 20, 0),
    (6, "Q5_0", 32, 22, 0),
    (7, "Q5_1", 32, 24, 0),
    (8, "Q8_0", 32, 34, 0),
    (9, "Q8_1", 32, 36, 0),
    (10, "Q2_K", 256, 84, 0),
    (11, "Q3_K", 256, 110, 0),
    (12, "Q4_K", 256, 144, 0),
    (13, "Q5_K", 256, 176, 0),
    (14, "Q6_K", 256, 210, 0),
    (15, "Q8_K", 256, 296, 0),
    (16, "IQ2_XXS", 256, 66, 0),
    (17, "IQ2_XS", 256, 74, 0),
    (18, "IQ3_XXS", 256, 98, 0),
    (19, "IQ1_S", 256, 50, 0),
    (20, "IQ4_NL", 32, 18, 0),
    (21, "IQ3_S", 256, 110, 0),
    (22, "IQ2_S", 256, 82, 0),
    (23, "IQ4_XS", 256, 136, 0),
    (24, "I8", 1, 1, 0),
    (25, "I16", 1, 2, 0),
    (26, "I32", 1, 4, 0),
    (27, "I64", 1, 8, 0),
    (28, "F64", 1, 8, 0),
    (29, "IQ1_M", 256, 56, 0),
    (30, "BF16", 1, 2, 0),
    (36, "I2_S", 1, 1, 0),
    (39, "MXFP4", 32, 17, 0),
    (40, "NVFP4", 64, 36, 0),
    (41, "Q1_0_G128", 128, 18, 0),
    (42, "Q2_0", 64, 18, 0),
    (43, "F8_E4M3", 1, 1, 0),
    (97, "Q8_0_X4", 32, 34, 0),
    (98, "Q8_1_X4", 32, 36, 0),
    (99, "Q8_2_X4", 32, 36, 0),
    (133, "Q6_0", 32, 26, 0),
    (134, "IQ1_BN", 64, 13, 2),
    (135, "IQ2_BN", 64, 16, 4),
    (136, "Q8_K64", 64, 68, 0),
    (137, "IQ2_K", 256, 76, 0),
    (138, "IQ3_K", 256, 110, 0),
    (139, "IQ4_K", 256, 144, 0),
    (140, "IQ5_K", 256, 176, 0),
    (141, "IQ6_K", 256, 212, 0),
    (142, "PQ2_0", 128, 34, 0),
    (143, "PTQ1_0", 128, 28, 0),
    (144, "IQ4_KS", 256, 136, 4),
    (145, "IQ2_KS", 256, 70, 2),
    (146, "IQ4_KSS", 256, 128, 4),
    (147, "Q8_K16", 64, 64, 20),
    (148, "Q8_K32", 256, 296, 0),
    (149, "Q8_KR8", 256, 296, 0),
    (150, "Q8_K128", 128, 144, 0),
    (151, "Q8_KV", 32, 32, 8),
    (152, "IQ5_KS", 256, 168, 4),
    (153, "IQ2_KT", 256, 68, 4),
    (154, "IQ3_KT", 256, 100, 4),
    (155, "IQ4_KT", 256, 128, 4),
    (156, "IQ3_KS", 256, 102, 2),
    (157, "IQ2_KL", 256, 86, 2),
    (158, "IQ1_KT", 256, 56, 4),
    (159, "Q1_0_G128_R8", 128, 18, 0),
    (160, "PQ2_0_R8", 128, 34, 0),
    (161, "PTQ1_0_R8", 128, 28, 0),
    (162, "TQK6", 128, 26, 0),
    (163, "TQK7", 128, 30, 0),
    (164, "TQ2_T", 128, 34, 0),
    (165, "TQP5", 128, 42, 0),
    (166, "TQP6", 128, 50, 0),
    (167, "TQP7", 128, 58, 0),
    (168, "NVFP4_KS", 64, 36, 4),
    (169, "F8_E4M3_KS", 1, 1, 16),
    (170, "F8_E4M3_B128", 128, 132, 0),
    (171, "IQ4_NT", 128, 65, 4),
    (172, "IQ3_NT", 128, 49, 4),
    (202, "Q4_0_R8", 32, 18, 0),
    (206, "Q5_0_R4", 32, 22, 0),
    (208, "Q8_0_R8", 32, 34, 0),
    (210, "Q2_K_R4", 256, 84, 0),
    (211, "Q3_K_R4", 256, 110, 0),
    (212, "Q4_K_R4", 256, 144, 0),
    (213, "Q5_K_R4", 256, 176, 0),
    (214, "Q6_K_R4", 256, 210, 0),
    (216, "IQ2_XXS_R4", 256, 66, 0),
    (217, "IQ2_XS_R4", 256, 74, 0),
    (218, "IQ3_XXS_R4", 256, 98, 0),
    (219, "IQ1_S_R4", 32, 6, 2),
    (220, "IQ4_NL_R4", 32, 18, 0),
    (221, "IQ3_S_R4", 256, 110, 0),
    (222, "IQ2_S_R4", 256, 82, 0),
    (223, "IQ4_XS_R8", 256, 136, 0),
    (229, "IQ1_M_R4", 32, 7, 2),
    (230, "BF16_R16", 1, 2, 0),
    (233, "Q6_0_R4", 32, 26, 0),
    (335, "IQ2_BN_R4", 64, 16, 4),
    (337, "IQ2_K_R4", 256, 76, 0),
    (338, "IQ3_K_R4", 256, 110, 0),
    (339, "IQ4_K_R4", 256, 144, 0),
    (340, "IQ5_K_R4", 256, 176, 0),
    (344, "IQ4_KS_R4", 256, 136, 4),
    (345, "IQ4_KS_R16", 32, 17, 4),
    (346, "IQ3_KS_R16", 32, 13, 4),
    (347, "IQ5_KS_R16", 32, 21, 4),
    (352, "IQ5_KS_R4", 256, 168, 4),
    (353, "MXFP4_R8", 32, 17, 0),
    (354, "Q2_0_R8", 64, 18, 0),
    (395, "Q8_K128_R16", 128, 132, 0),
    (396, "Q8_0_R16", 32, 36, 0),
    (397, "Q8_K_R16", 256, 260, 0),
    (398, "Q8_KV_R8", 32, 32, 4),
    (399, "Q8_K_R8", 256, 258, 0),
)

# Row-interleaved types that are a base type's bytes regrouped by ROWS rows:
# name -> (base name, rows); repack.py restores the base. These are 25 of the
# 31 repacked types of ik's run-time repack table (iqk_quantize.cpp
# get_repack_info; BF16 and F16 both give BF16_R16), with ik's row counts, plus IQ4_KS_R16 and IQ5_KS_R16, which
# ik's quantiser writes as the base rows repacked (quantize_iq4_ks_r16): the ones
# whose inverse is written and proven bit for bit. Of the other six,
# Q8_K_R8 is no regrouping (NOT_REPACKS below), MXFP4_R8 goes with MXFP4, and
# the four repacks of the 2-bit, 1-bit and base-3 types (Q2_0_R8, PQ2_0_R8,
# Q1_0_G128_R8, PTQ1_0_R8) are decoded with their base types and written again
# in a served type (ternary.py). IQ3_KS_R16 (an fp32 scale a row and blocks of
# 32, not IQ3_KS regrouped) and Q8_K_R16 (written by llama-quantize since ik's
# request 2765) are quantisers of their own stored as groups of 16 rows
# (ROW_GROUPS); Q8_0_R16 is an activation-side type that no file holds.
REPACKS: Dict[str, Tuple[str, int]] = {
    "Q4_0_R8": ("Q4_0", 8),
    "MXFP4_R8": ("MXFP4", 8),
    "Q5_0_R4": ("Q5_0", 4),
    "Q6_0_R4": ("Q6_0", 4),
    "Q8_0_R8": ("Q8_0", 8),
    "Q2_K_R4": ("Q2_K", 4),
    "Q3_K_R4": ("Q3_K", 4),
    "Q4_K_R4": ("Q4_K", 4),
    "Q5_K_R4": ("Q5_K", 4),
    "Q6_K_R4": ("Q6_K", 4),
    "IQ2_XXS_R4": ("IQ2_XXS", 4),
    "IQ2_XS_R4": ("IQ2_XS", 4),
    "IQ2_S_R4": ("IQ2_S", 4),
    "IQ3_XXS_R4": ("IQ3_XXS", 4),
    "IQ3_S_R4": ("IQ3_S", 4),
    "IQ4_NL_R4": ("IQ4_NL", 4),
    "IQ4_XS_R8": ("IQ4_XS", 8),
    "IQ2_K_R4": ("IQ2_K", 4),
    "IQ3_K_R4": ("IQ3_K", 4),
    "IQ4_K_R4": ("IQ4_K", 4),
    "IQ5_K_R4": ("IQ5_K", 4),
    "IQ4_KS_R4": ("IQ4_KS", 4),
    "IQ5_KS_R4": ("IQ5_KS", 4),
    "IQ2_BN_R4": ("IQ2_BN", 4),
    "IQ4_KS_R16": ("IQ4_KS", 16),
    "IQ5_KS_R16": ("IQ5_KS", 16),
    "Q8_KV_R8": ("Q8_KV", 8),
    "BF16_R16": ("BF16", 16),
}

# Types that look like repacks by name but are not a byte-exact regrouping of
# a base type: what each one is instead. They have dequantisers of their own.
NOT_REPACKS: Dict[str, str] = {
    "IQ1_S_R4": "is a quantiser of its own (block of 32, an fp16 scale a row), "
    "not IQ1_S regrouped by rows",
    "IQ1_M_R4": "is a quantiser of its own (block of 32, an fp16 scale a row), "
    "not IQ1_M regrouped by rows",
    "Q8_K_R8": "stores each block scale as fp16 where Q8_K has fp32 and drops "
    "the block sums, so no Q8_K bytes can be restored from it",
}

# The rows these three types store together, interleaved (name -> rows a
# group). rowgroups.py regroups them at load into one row after the other, of
# the same ``row_size``, so that a row is self-contained like any other type's.
ROW_GROUPS: Dict[str, int] = {"IQ1_S_R4": 4, "IQ1_M_R4": 4, "Q8_K_R8": 8}

# Ids a reader cannot size without knowing which ik_llama.cpp a file came from.
AMBIGUOUS_IDS: Dict[int, str] = {
    # none at present: ids 142 and 143, which meant IQ2_TN and IQ1_TN before ik
    # 5c42877a, are told apart by the bytes their tensors take (ternary.py)
}

# Ids ggml and ik_llama.cpp retired (commented out of ik's enum ggml_type): no
# tool writes them any more and no ggml loads them.
RETIRED_IDS: Dict[int, str] = {
    31: "Q4_0_4_4",
    32: "Q4_0_4_8",
    33: "Q4_0_8_8",
}

# A GGUF metadata key whose presence means ids 144-149 are the Gyro trellis types:
# ik renumbers them at load (ggml.c gguf_init_from_file) and refuses states of any
# other width than TRELLIS_STATE_BITS; the reader does the same (tq.py).
TRELLIS_REMAP_KEY = "agention.trellis.state_bits"
TRELLIS_STATE_BITS = 15
# id in such a file -> TQ2_T, TQK6, TQK7, TQP5, TQP6, TQP7
TRELLIS_REMAP = {144: 164, 145: 162, 146: 163, 147: 165, 148: 166, 149: 167}

# Types the GGUF model path serves today (layers/quantization/gguf.py:
# UNQUANTIZED_TYPES | STANDARD_QUANT_TYPES | KQUANT_TYPES | IMATRIX_QUANT_TYPES).
GGUF_SERVED_IDS = frozenset(
    {0, 1, 30, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14}
    | {16, 17, 18, 19, 20, 21, 22, 23, 29}
)

# Types the hot/cold cold tier serves (hotcold_manifest.COLD_GGML_TYPES).
HOTCOLD_COLD_IDS = frozenset(
    {22, 137, 144, 145, 146, 152, 153, 154, 155, 156, 157, 158}
)

# Types with no matmul kernel of their own that the GGUF model path serves by
# dequantising on the GPU at every call and multiplying dense
# (kernels/ops/quantization/gguf_dequantize.py GGUF_DEQUANTIZE_TYPES; a test
# keeps the two equal). SGLANG_GGUF_DEQUANT_TYPES names the ones in use.
GGUF_DEQUANT_IDS = frozenset(
    {133, 134, 135, 137, 138, 139, 140, 141, 144, 145, 146, 151, 152}
    | {153, 154, 155, 156, 157, 158, 171, 172, 219, 229, 399}
)
DEQUANT_SWITCH = "SGLANG_GGUF_DEQUANT_TYPES"

# Types of GGUF_DEQUANT_IDS that also multiply straight from the packed rows
# where a layer has such a kernel (the GGUF MoE vector and MMQ kernels: a cold
# tier, an all-GGUF MoE layer, a dense layer at decode-size batches); the rest
# of the model stays on the dequantise path. SGLANG_GGUF_NATIVE_TYPES names the
# ones in use.
GGUF_NATIVE_IDS = frozenset({137, 144, 145, 146, 152, 153, 154, 155, 156, 157, 158})
NATIVE_SWITCH = "SGLANG_GGUF_NATIVE_TYPES"
# The Gyro trellis types TQK6, TQK7, TQ2_T, TQP5, TQP6 and TQP7 (dequant/tq.cuh).
GGUF_DEQUANT_IDS |= frozenset({162, 163, 164, 165, 166, 167})
# The wider members of the K family (IQ3_K, IQ4_K, IQ5_K, IQ6_K) have the kernels
# of IQ2_K and are cold types as it is.
_K_FAMILY_NATIVE_IDS = frozenset({138, 139, 140, 141})
HOTCOLD_COLD_IDS |= _K_FAMILY_NATIVE_IDS
GGUF_NATIVE_IDS |= _K_FAMILY_NATIVE_IDS
# The scalar types Q6_0 and Q8_KV (one scale times an integer code) have them too.
_SCALAR_NATIVE_IDS = frozenset({133, 151})
HOTCOLD_COLD_IDS |= _SCALAR_NATIVE_IDS
GGUF_NATIVE_IDS |= _SCALAR_NATIVE_IDS
# ggml's classic types are cold types too: the GGUF MoE vector kernel serves every
# one of them and the MoE MMQ kernel's classic table (GGUF_MOE_MMQ_CLASSIC_TYPES)
# too, on a GPU of sm_80 or newer.
_CLASSIC_COLD_IDS = frozenset(
    {2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 23, 29}
)
HOTCOLD_COLD_IDS |= _CLASSIC_COLD_IDS
# The nibble trellis types IQ4_NT and IQ3_NT: a cold tier stores their rows as the
# kernels read them, the exact columns in every row (``served_row_size``).
_NT_NATIVE_IDS = frozenset({171, 172})
HOTCOLD_COLD_IDS |= _NT_NATIVE_IDS
GGUF_NATIVE_IDS |= _NT_NATIVE_IDS
# Types with such kernels in the GGUF model path only (a dense layer, an all-GGUF MoE
# layer), not in a hot/cold cold tier. The row-group formats IQ1_S_R4, IQ1_M_R4 and
# Q8_K_R8: their kernels read the rows the loader regroups, and a cold tier stores rows
# as the quantiser writes them (groups). The ternary types IQ1_BN and IQ2_BN: a model
# trained ternary is served whole, no cold tier is made of them.
GGUF_ONLY_NATIVE_IDS = frozenset({134, 135, 219, 229, 399})
GGUF_NATIVE_IDS |= GGUF_ONLY_NATIVE_IDS
# Q2_0 and PQ2_0, the ternary values with a scale a 64 or a 128 values, have them too.
_Q2_NATIVE_IDS = frozenset({42, 142})
GGUF_DEQUANT_IDS |= _Q2_NATIVE_IDS
GGUF_ONLY_NATIVE_IDS |= _Q2_NATIVE_IDS
GGUF_NATIVE_IDS |= _Q2_NATIVE_IDS
# The 2-bit, 1-bit and base-3 types (Q2_0, PQ2_0, Q1_0_G128, PTQ1_0, their 8-row
# repacks, I2_S) are written again at load as IQ2_BN or IQ1_BN where every row has
# one scale, else as Q2_0 or PQ2_0 (ternary.py; ids 142 and 143 after a size check, as
# they meant IQ2_TN and IQ1_TN before 2024-10-24): all four have matmul kernels.
# Q8_K_R16 and IQ3_KS_R16 are regrouped at load into self-contained rows
# (rowgroups.py); both have matmul kernels on those rows (GGUF_NATIVE_IDS below).
GGUF_DEQUANT_IDS |= frozenset({42, 346, 397})
ROW_GROUPS.update({"Q8_K_R16": 16, "IQ3_KS_R16": 16})
# as the other row groups: kernels in the GGUF model path, no cold tier of them
_R16_NATIVE_IDS = frozenset({346, 397})
GGUF_ONLY_NATIVE_IDS |= _R16_NATIVE_IDS
GGUF_NATIVE_IDS |= _R16_NATIVE_IDS
NOT_REPACKS.update(
    {
        "Q8_K_R16": "stores each block scale as a float and the codes unsigned, "
        "without Q8_K's block sums, so no Q8_K bytes can be restored from it",
        "IQ3_KS_R16": "is a quantiser of its own (a float scale a row, blocks of "
        "32), not IQ3_KS regrouped by rows",
    }
)

_KT_TAIL = {"IQ1_KT", "IQ2_KT", "IQ3_KT", "IQ4_KT"}

# The Gyro trellis types have such kernels too, and are not cold types: no quantiser
# but their maker's writes them.
_GYRO_NATIVE_IDS = frozenset({162, 163, 164, 165, 166, 167})
GGUF_ONLY_NATIVE_IDS |= _GYRO_NATIVE_IDS
GGUF_NATIVE_IDS |= _GYRO_NATIVE_IDS

# The nibble trellis types. A row is a float scale, one byte of block scale for
# every block of 128 values, two bytes and the padding to 4 bytes, then the codes
# (ggml_row_size); a block's scale byte is counted in its type_size but stored in
# the row header, so a row is not the header plus whole blocks.
NT_TYPES = {"IQ4_NT": 64, "IQ3_NT": 48}  # name -> code bytes a block
# Bytes the loader appends to every row of these types (``nt.with_exact_columns``):
# the exact columns llama-quantize keeps beside an NT tensor quantised with an
# imatrix (``<name>.nt_cols`` / ``.nt_vals``), four uint16 columns then four bf16
# corrections, so that a row carries them through merges, expert stacking and
# row splits. The dequantiser adds the corrections to their columns.
NT_EXACT_BYTES = 16
NT_EXACT_COLUMNS = 4

# The FP4 and FP8 types (gguf_ik/fp.py). MXFP4, NVFP4_KS, F8_E4M3_KS and
# F8_E4M3_B128 are served by dequantising; NVFP4 and F8_E4M3 are converted at load
# into NVFP4_KS and F8_E4M3_KS rows with their ``.scale`` companions, as ik_llama.cpp
# converts them; MXFP4_R8 is restored to MXFP4 (REPACKS).
GGUF_DEQUANT_IDS |= frozenset({39, 168, 169, 170})
FP_LOAD_AS = {"NVFP4": "NVFP4_KS", "F8_E4M3": "F8_E4M3_KS"}
# MXFP4 and NVFP4_KS have the matmul kernels as well, in the GGUF model path only.
GGUF_ONLY_NATIVE_IDS |= frozenset({39, 168})
GGUF_NATIVE_IDS |= GGUF_ONLY_NATIVE_IDS


class GGMLType(int):
    """One ggml type: an int (its id) that also carries the table's facts.

    It stands in for a ``gguf.GGMLQuantizationType`` member where gguf-py has
    none: ``int(t)``, ``t.name`` and ``torch.tensor(t)`` work the same way.
    """

    name: str
    blck_size: int
    type_size: int
    row_meta: int

    def __new__(cls, tid: int, name: str, blck: int, size: int, meta: int):
        obj = super().__new__(cls, tid)
        obj.name = name
        obj.blck_size = blck
        obj.type_size = size
        obj.row_meta = meta
        return obj

    @property
    def value(self) -> int:
        return int(self)

    @property
    def bits_per_weight(self) -> float:
        return self.type_size * 8 / self.blck_size

    @property
    def repack_of(self) -> Optional[Tuple[GGMLType, int]]:
        """(base type, rows) when this type is a row-interleaved base type."""
        r = REPACKS.get(self.name)
        return None if r is None else (BY_NAME[r[0]], r[1])

    def __repr__(self) -> str:
        return f"<GGMLType {self.name}: {int(self)}>"

    def __reduce__(self):
        return (by_id, (int(self),))


BY_ID: Dict[int, GGMLType] = {r[0]: GGMLType(*r) for r in _ROWS}
BY_NAME: Dict[str, GGMLType] = {t.name: t for t in BY_ID.values()}


class GGMLTypeError(ValueError):
    """A ggml type id SGLang cannot read or serve; the message says why."""


def by_id(tid: int) -> GGMLType:
    tid = int(tid)
    if tid in AMBIGUOUS_IDS:
        raise GGMLTypeError(
            f"ggml type id {tid} is {AMBIGUOUS_IDS[tid]}; refusing rather than "
            f"guessing the layout"
        )
    if tid in RETIRED_IDS:
        raise GGMLTypeError(
            f"ggml type id {tid} is {RETIRED_IDS[tid]}, a type ggml and "
            f"ik_llama.cpp retired ({IK_SOURCE} no longer loads it); requantise "
            f"the file from its source weights"
        )
    t = BY_ID.get(tid)
    if t is None:
        raise GGMLTypeError(
            f"ggml type id {tid} is unknown to gguf-py and to the type table "
            f"SGLang carries ({IK_SOURCE})"
        )
    return t


def by_name(name: str) -> GGMLType:
    t = BY_NAME.get(name.upper())
    if t is None:
        raise GGMLTypeError(
            f"ggml type {name!r} is not in the type table SGLang carries ({IK_SOURCE})"
        )
    return t


def _pad(x: int, n: int) -> int:
    return (x + n - 1) // n * n


def row_blck_size(t: GGMLType) -> int:
    """The unit a row length must be a multiple of (ik's ggml_row_blck_size)."""
    if t.name in _KT_TAIL or t.name in ("Q8_K", "Q8_K_R16"):
        return 32
    return t.blck_size


def row_size(t, ne0: int) -> int:
    """Bytes of one row of ``ne0`` values, row header included (ggml_row_size)."""
    if not isinstance(t, GGMLType):
        t = by_id(int(t))
    if ne0 % row_blck_size(t):
        raise GGMLTypeError(
            f"{t.name}: a row of {ne0} values is not a multiple of the block "
            f"of {row_blck_size(t)}"
        )
    if t.name in ("Q8_K", "Q8_K_R16"):
        nb256, ntail = ne0 // QK_K, (ne0 % QK_K) // 32
        if t.name == "Q8_K":
            return nb256 * t.type_size + ntail * (2 * 4 + 2 * 2 + 32)
        return nb256 * t.type_size + (0 if ntail == 0 else 4 + 32 * ntail)
    if t.name == "IQ3_KS_R16":
        return _pad(64 + (ne0 // 32) * 204, 16) // 16
    if t.name in NT_TYPES:
        nb = ne0 // t.blck_size
        return _pad(t.row_meta + nb + 2, 4) + nb * NT_TYPES[t.name]
    if t.name in _KT_TAIL:
        nt = (ne0 % QK_K) // 32
        if t.name == "IQ1_KT":
            tail = 8 + 4 * nt + min(4 * nt, 16) if nt > 0 else 0
        elif t.name == "IQ2_KT":
            tail = 4 + 8 * nt if nt > 0 else 0
        elif t.name == "IQ3_KT":
            tail = (nt + 1) // 2 + 12 * nt
        else:
            tail = 16 * nt
        return _pad(t.row_meta + t.type_size * (ne0 // QK_K) + tail, 4)
    return t.row_meta + t.type_size * ne0 // t.blck_size


def served_row_size(t, ne0: int) -> int:
    """Bytes of one row as the GGUF loader hands it to the layers: ``row_size``,
    plus the exact-column bytes the loader appends to a row of an NT type."""
    if not isinstance(t, GGMLType):
        t = by_id(int(t))
    return row_size(t, ne0) + (NT_EXACT_BYTES if t.name in NT_TYPES else 0)


def dequant_served_ids() -> frozenset:
    """The ids of ``GGUF_DEQUANT_IDS`` that SGLANG_GGUF_DEQUANT_TYPES lets through.

    "all" (the default) is every one, "none" is none, anything else is a comma
    separated list of type names; a name that is not such a type is an error.
    """
    from sglang.srt.environ import envs

    value = (envs.SGLANG_GGUF_DEQUANT_TYPES.get() or "").strip()
    if value.lower() == "all":
        return GGUF_DEQUANT_IDS
    if value.lower() in ("", "none"):
        return frozenset()
    ids = set()
    for name in value.split(","):
        t = BY_NAME.get(name.strip().upper())
        if t is None or int(t) not in GGUF_DEQUANT_IDS:
            known = ", ".join(sorted(BY_ID[i].name for i in GGUF_DEQUANT_IDS))
            raise GGMLTypeError(
                f"{DEQUANT_SWITCH}={value!r}: {name.strip()!r} is not a type "
                f"served by dequantising; the types are {known}"
            )
        ids.add(int(t))
    return frozenset(ids)


@functools.lru_cache(maxsize=16)
def _native_ids(value: str) -> frozenset:
    if value.lower() == "all":
        return GGUF_NATIVE_IDS
    if value.lower() in ("", "none"):
        return frozenset()
    ids = set()
    for name in value.split(","):
        t = BY_NAME.get(name.strip().upper())
        if t is None or int(t) not in GGUF_NATIVE_IDS:
            known = ", ".join(sorted(BY_ID[i].name for i in GGUF_NATIVE_IDS))
            raise GGMLTypeError(
                f"{NATIVE_SWITCH}={value!r}: {name.strip()!r} is not a type with "
                f"matmul kernels of its own; the types are {known}"
            )
        ids.add(int(t))
    return frozenset(ids)


def native_served_ids() -> frozenset:
    """The ids of ``GGUF_NATIVE_IDS`` that SGLANG_GGUF_NATIVE_TYPES keeps on
    their own matmul kernels.

    "all" (the default) is every one, "none" is none (dequantise-and-multiply
    everywhere), anything else is a comma separated list of type names; a name
    that is not such a type is an error.
    """
    from sglang.srt.environ import envs

    return _native_ids((envs.SGLANG_GGUF_NATIVE_TYPES.get() or "").strip())


def served_today(t) -> bool:
    """Whether SGLang's GGUF model path serves this (base) type: with kernels
    of its own, or by dequantising when the switch names it."""
    return int(t) in GGUF_SERVED_IDS or int(t) in dequant_served_ids()


def why_not_served(t) -> str:
    """The reason the GGUF model path cannot serve type ``t``."""
    if not isinstance(t, GGMLType):
        t = by_id(int(t))
    if t.name in REPACKS:
        base = BY_NAME[REPACKS[t.name][0]]
        return f"{t.name} is {base.name} regrouped by rows, and " + why_not_served(base)
    if int(t) in GGUF_DEQUANT_IDS:
        from sglang.srt.environ import envs

        return (
            f"{t.name} has no matmul kernel of its own; SGLang serves it by "
            f"dequantising on the GPU at every call, and {DEQUANT_SWITCH}="
            f"{envs.SGLANG_GGUF_DEQUANT_TYPES.get()!r} leaves it out"
        )
    return (
        f"{t.name} can be read, but SGLang has no dequantise or matmul kernel "
        f"for it in the GGUF model path yet"
    )
