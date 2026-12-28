# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4 hot/cold checkpoints: the manifest and the loader's name map.

A hot/cold checkpoint keeps every routed expert of a layer, split in two tiers:

* hot experts keep their native MXFP4 safetensors tensors, under their original
  names and expert ids (``layers.L.ffn.experts.E.{w1,w2,w3}.{weight,scale}``);
* cold experts are stored as ggml-quantised rows, one uint8 tensor per layer and
  projection, slot-major: ``layers.L.ffn.experts_cold.{w1,w3}.qweight``
  ``[C, moe_intermediate, row_bytes(hidden)]`` and ``.w2.qweight``
  ``[C, hidden, row_bytes(moe_intermediate)]``. A row is what
  ``ggml_quantize_chunk`` writes for it: the ik row header (IQ2_KS, IQ3_KS and
  IQ2_KL 2 bytes, IQ4_KS and the trellis types 4 bytes, IQ2_S and IQ2_K none) and
  then the blocks. IQ4_KSS and IQ5_KS rows start with 4 bytes too.
  A Q8_KV row starts with 8 bytes, a Q6_0 row with none, and so does a row of
  ggml's classic types (Q4_0 to Q8_0, the K types, the IQ1 to IQ4 i-quants).
  A row of the nibble trellis types IQ4_NT and IQ3_NT is what the kernels read: the
  quantiser's row with the bytes after its block scales zero, then the 16 bytes of the
  row's exact columns, which llama-quantize writes as companion tensors (four uint16
  columns, the same for every row of an expert's matrix, and the row's four bf16
  values; ``gguf_ik/nt.py`` with_exact_columns builds it). ``row_bytes`` counts them,
  so a checkpoint without them is refused.
  FITQ's codes (not ggml types: ids 1102 to 1124 for the fifteen of FITQ 2.0, 0.5 to 6
  bits, and 1020 for FITQ 1.0's 2-bit code) store a whole matrix, not rows: the bytes
  ``model_loader/fitq_matrix.py`` packs, ``[experts, N, row_bytes]``, with its row
  scales, row sums and signs behind the codes; ``row_bytes`` is ``K * bits / 8 + 12``
  (``K / 4 + 8`` for 1020). A group stores w1, w3 and w2 in one code. A checkpoint can
  have a group in every code, each code in one group; every w1 and w3 of a layer, of all
  these groups, has the same input signs and input rotation. Put these groups last in
  ``cold_groups``: the other groups then stay one range of slots, which one launch of
  their kernels takes.

``config.json`` names the manifest (``"hotcold": {"manifest": "hotcold.json"}``)
and keeps ``n_routed_experts`` at the full count, so the router is unchanged.
The slot of an expert is its position in its tier's list.

The hot count may differ between layers (more hot experts on a pipeline stage
with room): each layer's count is the length of its lists. ``num_hot`` /
``num_cold`` are then None and ``num_hot_of(layer)`` / ``num_cold_of(layer)``
give a layer's counts; a manifest with one (H, C) reads as before. Optional
top-level ``"H"`` / ``"C"`` are checked against the lists: an integer for every
layer, or ``"per-layer"`` with ``"H_by_layer"`` / ``"C_by_layer"``.

Format ``dsv41-hotcold/2`` gives the cold experts several ggml types: a top-level
``"cold_groups"`` list, each ``{"name", "ggml_type": {w1, w3, w2}, "row_bytes":
{...}}`` (``cold_quant`` is not used), and per layer a ``"cold_group"`` list as
long as ``"cold"`` naming each cold expert's group. A layer's cold slots are
group-major (the rank of (group index, expert id)), so each group is one slot range
[lo, hi) of the layer; a group may hold no expert in a layer. A group's tensors are
``layers.L.ffn.experts_cold.<group>.{w1,w3,w2}.qweight`` ``[C_g, rows,
row_bytes_g]``, each tagged with its group's type; a layer has none for a group it
does not use. A format 1 manifest reads as one group ``g0`` with the slots, names and
behaviour it always had.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import re
import struct
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from sglang.srt.model_loader import fitq_matrix
from sglang.srt.model_loader.fitq import FitqError
from sglang.srt.model_loader.fitq_matrix import FITQ_COLD_TYPES

logger = logging.getLogger(__name__)

MANIFEST_FORMAT = "dsv41-hotcold/1"
# Cold experts in groups of their own ggml types (module docstring).
MANIFEST_FORMAT_V2 = "dsv41-hotcold/2"
MANIFEST_FORMATS = (MANIFEST_FORMAT, MANIFEST_FORMAT_V2)
# The group a format 1 manifest's cold tier reads as.
V1_GROUP = "g0"

# ggml type id -> (row header bytes, bytes per 256-value block).
COLD_GGML_TYPES: Dict[int, Tuple[int, int]] = {
    22: (0, 82),  # IQ2_S
    137: (0, 76),  # IQ2_K
    138: (0, 110),  # IQ3_K
    139: (0, 144),  # IQ4_K
    140: (0, 176),  # IQ5_K
    141: (0, 212),  # IQ6_K
    144: (4, 136),  # IQ4_KS
    145: (2, 70),  # IQ2_KS
    146: (4, 128),  # IQ4_KSS
    152: (4, 168),  # IQ5_KS
    153: (4, 68),  # IQ2_KT
    154: (4, 100),  # IQ3_KT
    155: (4, 128),  # IQ4_KT
    156: (2, 102),  # IQ3_KS
    157: (2, 86),  # IQ2_KL
    158: (4, 56),  # IQ1_KT
    133: (0, 208),  # Q6_0 (eight blocks of 32 values)
    151: (8, 256),  # Q8_KV
    # ggml's classic types: whole blocks a row, no row header (the bytes of the
    # blocks of 32 values are given for eight of them)
    2: (0, 144),  # Q4_0
    3: (0, 160),  # Q4_1
    6: (0, 176),  # Q5_0
    7: (0, 192),  # Q5_1
    8: (0, 272),  # Q8_0
    10: (0, 84),  # Q2_K
    11: (0, 110),  # Q3_K
    12: (0, 144),  # Q4_K
    13: (0, 176),  # Q5_K
    14: (0, 210),  # Q6_K
    16: (0, 66),  # IQ2_XXS
    17: (0, 74),  # IQ2_XS
    18: (0, 98),  # IQ3_XXS
    19: (0, 50),  # IQ1_S
    20: (0, 144),  # IQ4_NL
    21: (0, 110),  # IQ3_S
    23: (0, 136),  # IQ4_XS
    29: (0, 56),  # IQ1_M
}
# ik_llama.cpp's nibble trellis types: ggml type id -> code bytes per block of 128
# values. Their rows are not a header and whole blocks (cold_row_bytes).
COLD_NT_TYPES: Dict[int, int] = {
    171: 64,  # IQ4_NT
    172: 48,  # IQ3_NT
}
COLD_NT_EXACT_BYTES = 16
COLD_PROJECTIONS = ("w1", "w3", "w2")

# Raw checkpoint names, before the model's renames.
_NATIVE_EXPERT_RE = re.compile(
    r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)$"
)
_COLD_RAW_RE = re.compile(r"^layers\.(\d+)\.ffn\.experts_cold\.(w[123])\.qweight$")
# Names after DeepseekV4ForCausalLM.remap_weight_name_to_dpsk_hf_format.
_COLD_HF_RE = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.experts_cold\.(gate_proj|up_proj|down_proj)\.qweight$"
)
# Format 2: a group name between experts_cold and the projection.
_GROUP_NAME = r"[a-z][a-z0-9_]{0,31}"
_GROUP_NAME_RE = re.compile(rf"^{_GROUP_NAME}$")
_COLD_RAW_GROUP_RE = re.compile(
    rf"^layers\.(\d+)\.ffn\.experts_cold\.({_GROUP_NAME})\.(w[123])\.qweight$"
)
_COLD_HF_GROUP_RE = re.compile(
    rf"^model\.layers\.(\d+)\.mlp\.experts_cold\.({_GROUP_NAME})\."
    r"(gate_proj|up_proj|down_proj)\.qweight$"
)
# Words of tensor names (or of the model's renames) a group name may not be.
_RESERVED_GROUP_NAMES = frozenset(
    {"w1", "w2", "w3", "qweight", "weight", "scale", "experts", "experts_cold"}
    | {"gate_proj", "up_proj", "down_proj", "mlp", "ffn", "attn", "self_attn"}
    | {"attn_norm", "ffn_norm", "gate", "bias", "tid2eid", "hot", "cold"}
)
_HOT_HF_RE = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$"
)

SHARD_TYPE_KEY = "hotcold.ggml_type.{name}"
# Group names that say a FITQ code: fq2 (FITQ 2.0) and fitq2 (1.0) are easy to mix up.
_FITQ_GROUP_NAMES = {**fitq_matrix.FITQ_CODE_IDS, "fitq2": fitq_matrix.FITQ_2BIT}


class HotColdManifestError(ValueError):
    """The checkpoint does not satisfy the hot/cold contract."""


def _is_cold_type(ggml_type: int) -> bool:
    return (
        ggml_type in COLD_GGML_TYPES
        or ggml_type in COLD_NT_TYPES
        or ggml_type in FITQ_COLD_TYPES
    )


def _cold_types_text() -> str:
    return str(sorted((*COLD_GGML_TYPES, *COLD_NT_TYPES, *FITQ_COLD_TYPES)))


def cold_row_bytes(ggml_type: int, k: int) -> int:
    """``ggml_row_size(type, k)`` for the cold types, row header included; for the
    nibble trellis types that and the 16 bytes of the row's exact columns, for FITQ's
    codes a row's share of the packed matrix."""
    if not _is_cold_type(int(ggml_type)):
        raise HotColdManifestError(
            f"unsupported cold ggml type {ggml_type}; supported: {_cold_types_text()}"
        )
    if k % 256:
        raise HotColdManifestError(f"cold rows need K % 256 == 0, got K={k}")
    if int(ggml_type) in COLD_NT_TYPES:
        blocks = k // 128
        codes = blocks * COLD_NT_TYPES[int(ggml_type)]
        return _nt_header_bytes(k) + codes + COLD_NT_EXACT_BYTES
    if int(ggml_type) in FITQ_COLD_TYPES:
        return fitq_matrix.row_bytes(int(ggml_type), k)
    meta, block = COLD_GGML_TYPES[int(ggml_type)]
    return meta + k // 256 * block


def _nt_header_bytes(k: int) -> int:
    """The bytes before a nibble trellis row's codes: a float, a scale byte a block of
    128 values, two bytes, padded to 4."""
    return (4 + k // 128 + 2 + 3) // 4 * 4


def check_cold_nt_rows(rows: torch.Tensor, k: int, name: str) -> None:
    """Refuse nibble trellis rows (uint8 [experts, rows, row bytes] of ``k`` values)
    the kernels would read wrong: the bytes between the block scales and the codes are
    the start of the row's symbol stream and must be zero, and every exact column must
    be a column of the row, the same ones for all rows of an expert's matrix (what
    llama-quantize writes, and what tells a trailer from other bytes)."""
    if rows.numel() == 0:
        return
    scales, codes = 4 + k // 128, _nt_header_bytes(k)
    if rows[..., scales:codes].any():
        raise HotColdManifestError(
            f"{name}: nibble trellis rows whose bytes {scales} to {codes - 1} are not "
            "zero; the builder writes them so (gguf_ik/nt.py with_exact_columns)"
        )
    trailer = rows[..., -COLD_NT_EXACT_BYTES:]
    low, high = trailer[..., 0:8:2].int(), trailer[..., 1:8:2].int()
    columns = low + 256 * high
    if int(columns.max()) >= k or (columns != columns[:, :1]).any():
        raise HotColdManifestError(
            f"{name}: the last {COLD_NT_EXACT_BYTES} bytes of its rows are not the "
            f"exact columns of a nibble trellis row (four columns below {k}, the same "
            "in every row of an expert, then the row's four bf16 values)"
        )


def check_cold_fitq(
    packed: torch.Tensor,
    ggml_type: int,
    name: str,
    shared_signs: bool = False,
    others: Sequence[Tuple[int, torch.Tensor]] = (),
) -> None:
    """Refuse matrices of a FITQ code (uint8 [experts, N, row bytes]) the kernels would
    read wrong (``fitq_matrix.check``). ``shared_signs``: gate or up matrices, which read
    one rotated copy of the layer's input, so all of them need the same input signs and
    input rotation, and so do ``others``, the layer's (type, matrices) loaded before:
    its other half and its groups in other codes."""
    if packed.shape[0] == 0:
        return
    try:
        fitq_matrix.check(ggml_type, packed, name)
    except FitqError as e:
        raise HotColdManifestError(str(e)) from e
    if not shared_signs:
        return
    block = fitq_matrix.input_block(ggml_type, packed)
    first = fitq_matrix.in_signs(ggml_type, packed[:1])
    for other_type, other in ((ggml_type, packed), *others):
        got = fitq_matrix.input_block(other_type, other)
        if got != block:
            raise HotColdManifestError(
                f"{name}: an input rotation of {block} columns, and {got} in the layer's "
                f"matrices of the type {other_type}; every gate and up matrix of a layer "
                "needs the same one"
            )
        if (fitq_matrix.in_signs(other_type, other) != first).any():
            raise HotColdManifestError(
                f"{name}: gate and up matrices with input signs of their own; every gate "
                "and up matrix of a layer needs the same ones"
            )


def cold_tensor_name(
    layer_id: int, projection: str, group: Optional[str] = None
) -> str:
    """A cold tensor's checkpoint name; ``group`` for a format 2 checkpoint."""
    if group is None:
        return f"layers.{layer_id}.ffn.experts_cold.{projection}.qweight"
    return f"layers.{layer_id}.ffn.experts_cold.{group}.{projection}.qweight"


@dataclasses.dataclass(frozen=True)
class ColdGroup:
    """One ggml type set of the cold tier (format 2's ``cold_groups`` entry)."""

    name: str
    ggml_type: Dict[str, int]
    row_bytes: Dict[str, int]

    @property
    def w13_type(self) -> int:
        return self.ggml_type["w1"]

    @property
    def w2_type(self) -> int:
        return self.ggml_type["w2"]


@dataclasses.dataclass(frozen=True)
class ColdGroupSlots:
    """A group's place in one layer: its types and its slot range [lo, hi)."""

    name: str
    w13_type: int
    w2_type: int
    lo: int
    hi: int

    @property
    def count(self) -> int:
        return self.hi - self.lo


@dataclasses.dataclass(frozen=True)
class HotColdLayer:
    hot: Tuple[int, ...]
    cold: Tuple[int, ...]
    forced_hot: Tuple[int, ...]
    hot_slot: Dict[int, int]
    cold_slot: Dict[int, int]
    # Format 2: each cold expert's group index (in ``cold``'s order) and each group's
    # slot range; a format 1 layer is all group 0, one range [0, C).
    cold_group: Tuple[int, ...] = ()
    group_ranges: Tuple[Tuple[int, int], ...] = ()


@dataclasses.dataclass(frozen=True)
class HotColdManifest:
    path: str
    n_routed_experts: int
    # The one (H, C) of a uniform manifest; None when the counts differ between layers.
    num_hot: Optional[int]
    num_cold: Optional[int]
    # The cold types of a one-group manifest (every format 1 manifest); empty when the
    # cold tier has several groups (groups_of gives each layer's).
    ggml_type: Dict[str, int]
    row_bytes: Dict[str, int]
    layers: Dict[int, HotColdLayer]
    raw: dict = dataclasses.field(repr=False, compare=False)
    version: int = 1
    groups: Tuple[ColdGroup, ...] = ()

    @property
    def format(self) -> str:
        return MANIFEST_FORMAT if self.version == 1 else MANIFEST_FORMAT_V2

    @property
    def w13_type(self) -> int:
        if "w1" not in self.ggml_type:
            raise HotColdManifestError(
                f"{self.path}: the cold tier has {len(self.groups)} groups of their own "
                "types; read a layer's with groups_of"
            )
        return self.ggml_type["w1"]

    @property
    def w2_type(self) -> int:
        if "w2" not in self.ggml_type:
            raise HotColdManifestError(
                f"{self.path}: the cold tier has {len(self.groups)} groups of their own "
                "types; read a layer's with groups_of"
            )
        return self.ggml_type["w2"]

    def layer(self, layer_id: int) -> Optional[HotColdLayer]:
        return self.layers.get(int(layer_id))

    def groups_of(self, layer_id: int) -> List[ColdGroupSlots]:
        """The groups that hold cold experts in this layer, in group order, with
        their slot ranges (contiguous from 0 to the layer's cold count)."""
        entry = self.layers[int(layer_id)]
        out = []
        for g, (lo, hi) in zip(self.groups, entry.group_ranges):
            if hi > lo:
                out.append(ColdGroupSlots(g.name, g.w13_type, g.w2_type, lo, hi))
        return out

    def cold_param_suffix(self, layer_id: int, group: str) -> str:
        """The cold tier's parameter names of a group in this layer: w13_qweight /
        w2_qweight when the layer has one group (any format), else
        w13_qweight_<group> / w2_qweight_<group>."""
        return "" if len(self.groups_of(layer_id)) == 1 else f"_{group}"

    def cold_tensors(self, layer_id: int) -> List[Tuple[str, str, str]]:
        """(group, projection, checkpoint name) of every cold tensor of a layer:
        the format 1 names for a format 1 manifest, else one set a group in use."""
        if self.version == 1:
            return [
                (V1_GROUP, p, cold_tensor_name(layer_id, p)) for p in COLD_PROJECTIONS
            ]
        return [
            (g.name, p, cold_tensor_name(layer_id, p, g.name))
            for g in self.groups_of(layer_id)
            for p in COLD_PROJECTIONS
        ]

    def slot_experts(self, layer_id: int) -> Tuple[int, ...]:
        """The cold experts of a layer in slot order (the imatrix collector's rows)."""
        entry = self.layers[int(layer_id)]
        order = sorted(entry.cold_slot.items(), key=lambda kv: kv[1])
        return tuple(e for e, _ in order)

    def num_hot_of(self, layer_id: int) -> int:
        """The hot slots of one layer (the hot FusedMoE's expert count there)."""
        return len(self.layers[int(layer_id)].hot)

    def num_cold_of(self, layer_id: int) -> int:
        """The cold slots of one layer (the leading dim of its cold tensors)."""
        return len(self.layers[int(layer_id)].cold)

    @property
    def uniform(self) -> bool:
        return self.num_hot is not None

    def counts_text(self, layer_ids: Optional[Iterable[int]] = None) -> str:
        """ "222 hot + 162 cold" for one size, else each size with its layer ranges."""
        ids = sorted(
            self.layers
            if layer_ids is None
            else (int(x) for x in layer_ids if int(x) in self.layers)
        )
        runs: List[Tuple[int, int, int, int]] = []  # (H, C, first, last)
        for i in ids:
            h, c = self.num_hot_of(i), self.num_cold_of(i)
            if runs and runs[-1][:2] == (h, c) and runs[-1][3] == i - 1:
                runs[-1] = (h, c, runs[-1][2], i)
            else:
                runs.append((h, c, i, i))
        if len({r[:2] for r in runs}) <= 1 and runs:
            return f"{runs[0][0]} hot + {runs[0][1]} cold"
        return ", ".join(f"layers {a}-{b}: {h} hot + {c} cold" for h, c, a, b in runs)

    def remap_tables(self, layer_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(remap_hot, remap_cold)``: int32 [n_routed_experts + 1], indexed by
        ``topk_ids + 1``. Entry 0 is the padded route (-1): hot -> H, cold -> -1.
        A cold expert maps to H in the hot table (out of the hot range), a hot
        expert to -1 in the cold table."""
        entry = self.layers[int(layer_id)]
        n = self.n_routed_experts
        remap_hot = torch.full((n + 1,), len(entry.hot), dtype=torch.int32)
        remap_cold = torch.full((n + 1,), -1, dtype=torch.int32)
        for expert, slot in entry.hot_slot.items():
            remap_hot[expert + 1] = slot
        for expert, slot in entry.cold_slot.items():
            remap_cold[expert + 1] = slot
        return remap_hot, remap_cold


def _strict_ascending(values: Sequence[int]) -> bool:
    return all(b > a for a, b in zip(values, values[1:]))


def parse_manifest(
    raw: dict,
    *,
    path: str = "<memory>",
    n_routed_experts: int,
    hidden_size: int,
    moe_intermediate_size: int,
    num_hidden_layers: Optional[int] = None,
) -> HotColdManifest:
    """Check the manifest against the model's shapes; every error is reported together."""
    errors: List[str] = []
    if not isinstance(raw, dict):
        raise HotColdManifestError(f"{path}: the manifest must be a JSON object")
    version = 2 if raw.get("format") == MANIFEST_FORMAT_V2 else 1
    if raw.get("format") not in MANIFEST_FORMATS:
        errors.append(f"format must be {MANIFEST_FORMAT!r}, got {raw.get('format')!r}")
    if raw.get("n_routed_experts") != n_routed_experts:
        errors.append(
            f"n_routed_experts {raw.get('n_routed_experts')!r} differs from the "
            f"config's {n_routed_experts}"
        )
    k_of = {"w1": hidden_size, "w3": hidden_size, "w2": moe_intermediate_size}
    groups: List[ColdGroup] = []
    if version == 1:
        if "cold_groups" in raw:
            errors.append(f"cold_groups needs format {MANIFEST_FORMAT_V2!r}")
        quant = raw.get("cold_quant") or {}
        ggml_type, row_bytes = _parse_cold_types(
            "cold_quant",
            quant.get("ggml_type") or {},
            quant.get("row_bytes") or {},
            k_of,
            errors,
        )
        groups.append(ColdGroup(V1_GROUP, ggml_type, row_bytes))
    else:
        groups = _parse_cold_groups(raw, k_of, errors)
        if len(groups) == 1:
            ggml_type, row_bytes = dict(groups[0].ggml_type), dict(groups[0].row_bytes)
        else:
            ggml_type, row_bytes = {}, {}
    group_index = {g.name: i for i, g in enumerate(groups)}

    layers_raw = raw.get("layers")
    layers: Dict[int, HotColdLayer] = {}
    sizes = set()
    if not isinstance(layers_raw, dict) or not layers_raw:
        errors.append("layers must be a non-empty object keyed by layer id")
        layers_raw = {}
    full = set(range(n_routed_experts))
    for key, entry in sorted(layers_raw.items(), key=lambda kv: str(kv[0])):
        where = f"layers[{key}]"
        try:
            layer_id = int(key)
        except (TypeError, ValueError):
            errors.append(f"{where}: the key is not a layer id")
            continue
        if num_hidden_layers is not None and not 0 <= layer_id < num_hidden_layers:
            errors.append(f"{where}: layer id outside [0, {num_hidden_layers})")
            continue
        if not isinstance(entry, dict):
            errors.append(f"{where}: must be an object")
            continue
        hot = entry.get("hot")
        cold = entry.get("cold")
        forced = entry.get("forced_hot", [])
        bad = [
            n
            for n, v in (("hot", hot), ("cold", cold), ("forced_hot", forced))
            if not isinstance(v, list) or not all(isinstance(x, int) for x in v)
        ]
        if bad:
            errors.append(f"{where}: {', '.join(bad)} must be lists of expert ids")
            continue
        if not _strict_ascending(hot):
            errors.append(f"{where}: hot is not strictly ascending")
        if not _strict_ascending(cold):
            errors.append(f"{where}: cold is not strictly ascending")
        overlap = sorted(set(hot) & set(cold))
        if overlap:
            errors.append(f"{where}: hot and cold overlap at {overlap[:8]}")
        union = set(hot) | set(cold)
        if union != full:
            missing = sorted(full - union)[:8]
            extra = sorted(union - full)[:8]
            errors.append(
                f"{where}: hot + cold must be range({n_routed_experts}); "
                f"missing {missing}, outside {extra}"
            )
        if not set(forced) <= set(hot):
            errors.append(
                f"{where}: forced_hot {sorted(set(forced) - set(hot))[:8]} not in hot"
            )
        if not hot or not cold:
            errors.append(f"{where}: both tiers need at least one expert")
        sizes.add((len(hot), len(cold)))
        if version == 1:
            if "cold_group" in entry:
                errors.append(
                    f"{where}: cold_group needs format {MANIFEST_FORMAT_V2!r}"
                )
            member = (0,) * len(cold)
        else:
            member = _parse_cold_group(where, entry, cold, group_index, errors)
        # group-major slots: each group one contiguous range (format 1: cold's order)
        order = sorted(range(len(cold)), key=lambda i: (member[i], cold[i]))
        cold_slot = {cold[i]: s for s, i in enumerate(order)}
        ranges, lo = [], 0
        for g in range(len(groups)):
            hi = lo + sum(1 for m in member if m == g)
            ranges.append((lo, hi))
            lo = hi
        layers[layer_id] = HotColdLayer(
            hot=tuple(hot),
            cold=tuple(cold),
            forced_hot=tuple(forced),
            hot_slot={e: s for s, e in enumerate(hot)},
            cold_slot=cold_slot,
            cold_group=tuple(member),
            group_ranges=tuple(ranges),
        )
    _check_declared_counts(raw, layers, errors)
    if errors:
        details = "\n".join(f"- {e}" for e in errors)
        raise HotColdManifestError(f"Invalid hot/cold manifest {path}:\n{details}")
    (num_hot, num_cold) = next(iter(sizes)) if len(sizes) == 1 else (None, None)
    return HotColdManifest(
        path=path,
        n_routed_experts=n_routed_experts,
        num_hot=num_hot,
        num_cold=num_cold,
        ggml_type=ggml_type,
        row_bytes=row_bytes,
        layers=layers,
        raw=raw,
        version=version,
        groups=tuple(groups),
    )


def _parse_cold_types(
    where: str, types: dict, rows: dict, k_of: Dict[str, int], errors: List[str]
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """A ggml type and row bytes for w1, w3 and w2 (format 1's cold_quant, a format 2
    group); w1 and w3 share one type."""
    ggml_type: Dict[str, int] = {}
    row_bytes: Dict[str, int] = {}
    if not isinstance(types, dict) or not isinstance(rows, dict):
        errors.append(f"{where}: ggml_type and row_bytes must be objects")
        return ggml_type, row_bytes
    for proj in COLD_PROJECTIONS:
        t = types.get(proj)
        if not isinstance(t, int) or not _is_cold_type(t):
            errors.append(
                f"{where}.ggml_type.{proj} must be one of {_cold_types_text()}, got {t!r}"
                + _fitq_name_text(t)
            )
            continue
        ggml_type[proj] = t
        if t in FITQ_COLD_TYPES:
            try:
                n = k_of["w1"] if proj == "w2" else k_of["w2"]
                fitq_matrix.check_shape(t, n, k_of[proj], f"{where}.ggml_type.{proj}")
            except FitqError as e:
                errors.append(str(e))
                continue
        expected = cold_row_bytes(t, k_of[proj])
        if rows.get(proj) != expected:
            errors.append(
                f"{where}.row_bytes.{proj} {rows.get(proj)!r} differs from "
                f"{expected}: the codes of {k_of[proj]} columns and a row's share of "
                f"the matrix's side data"
                if t in FITQ_COLD_TYPES
                else f"{where}.row_bytes.{proj} {rows.get(proj)!r} differs from "
                f"ggml_row_size({t}, {k_of[proj]}) = {expected}"
                if t not in COLD_NT_TYPES
                else f"{where}.row_bytes.{proj} {rows.get(proj)!r} differs from "
                f"{expected}: ggml_row_size({t}, {k_of[proj]}) and the "
                f"{COLD_NT_EXACT_BYTES} bytes of the row's exact columns"
            )
        row_bytes[proj] = expected
    if "w1" in ggml_type and "w3" in ggml_type and ggml_type["w1"] != ggml_type["w3"]:
        errors.append(
            "cold w1 and w3 must share one ggml type (they are one fused w13 tensor), "
            f"got {ggml_type['w1']} and {ggml_type['w3']}"
            + ("" if where == "cold_quant" else f" in {where}")
        )
    coded = any(t in FITQ_COLD_TYPES for t in ggml_type.values())
    if coded and len(ggml_type) == 3 and len(set(ggml_type.values())) != 1:
        errors.append(
            f"{where}: a FITQ code holds w1, w3 and w2 of an expert or none, got "
            f"{', '.join(f'{p} {t}' for p, t in ggml_type.items())}"
        )
    return ggml_type, row_bytes


def _fitq_name_text(t) -> str:
    """What to add where a FITQ code's name stands in the place of its type id."""
    if not isinstance(t, str):
        return ""
    if t in fitq_matrix.FITQ_CODE_IDS:
        return f" ({t} is the type {fitq_matrix.FITQ_CODE_IDS[t]})"
    if t in fitq_matrix.OLD_NAMES:
        return f" ({t} is a code of FITQ 1.0; only t2 is served, as the type 1020)"
    return ""


def _group_name_problem(name) -> Optional[str]:
    """Why a group name cannot name tensors, or None. It sits in the checkpoint's
    names and must come through the model's renames unchanged."""
    if not isinstance(name, str) or not _GROUP_NAME_RE.match(name):
        return f"must match {_GROUP_NAME_RE.pattern}, got {name!r}"
    if name in _RESERVED_GROUP_NAMES:
        return f"{name!r} is a word of the tensor names"
    from sglang.srt.model_loader.deepseek_v4_names import (
        remap_weight_name_to_dpsk_hf_format,
    )

    for raw_proj, hf_proj in (
        ("w1", "gate_proj"),
        ("w3", "up_proj"),
        ("w2", "down_proj"),
    ):
        renamed = remap_weight_name_to_dpsk_hf_format(
            cold_tensor_name(0, raw_proj, name)
        )
        if renamed != f"model.layers.0.mlp.experts_cold.{name}.{hf_proj}.qweight":
            return f"{name!r} does not come through the model's renames ({renamed})"
    return None


def _parse_cold_groups(raw: dict, k_of: Dict[str, int], errors: List[str]):
    """Format 2's cold_groups: a non-empty list of named type sets."""
    if "cold_quant" in raw:
        errors.append(
            f"a {MANIFEST_FORMAT_V2!r} manifest gives its cold types in cold_groups, "
            "not cold_quant"
        )
    entries = raw.get("cold_groups")
    if not isinstance(entries, list) or not entries:
        errors.append("cold_groups must be a non-empty list of groups")
        return []
    groups: List[ColdGroup] = []
    seen = set()
    for i, g in enumerate(entries):
        where = f"cold_groups[{i}]"
        if not isinstance(g, dict):
            errors.append(f"{where}: must be an object")
            continue
        name = g.get("name")
        problem = _group_name_problem(name)
        if problem is not None:
            errors.append(f"{where}.name {problem}")
            continue
        if name in seen:
            errors.append(f"{where}: group {name!r} named twice")
            continue
        seen.add(name)
        ggml_type, row_bytes = _parse_cold_types(
            where, g.get("ggml_type") or {}, g.get("row_bytes") or {}, k_of, errors
        )
        named = _FITQ_GROUP_NAMES.get(name)
        if named is not None and set(ggml_type.values()) - {named}:
            errors.append(
                f"{where}: a group named {name} holds the code of that name, the type "
                f"{named}, got {sorted(set(ggml_type.values()))}"
            )
        groups.append(ColdGroup(name, ggml_type, row_bytes))
    for t, text in FITQ_COLD_TYPES.items():
        coded = [g.name for g in groups if g.ggml_type.get("w1") == t]
        if len(coded) > 1:
            errors.append(
                f"cold_groups: one group at most in one FITQ code, got {', '.join(coded)} "
                f"in {text}"
            )
    return groups


def _parse_cold_group(
    where: str, entry: dict, cold: Sequence[int], group_index: Dict[str, int], errors
) -> Tuple[int, ...]:
    """A format 2 layer's cold_group: each cold expert's group index."""
    names = entry.get("cold_group")
    if not isinstance(names, list) or len(names) != len(cold):
        got = len(names) if isinstance(names, list) else names
        errors.append(
            f"{where}: cold_group must list one group a cold expert "
            f"({len(cold)}), got {got!r}"
        )
        return (0,) * len(cold)
    unknown = sorted({n for n in names if n not in group_index}, key=str)
    if unknown:
        errors.append(
            f"{where}: cold_group names groups not in cold_groups: {unknown[:8]}"
        )
        return (0,) * len(cold)
    return tuple(group_index[n] for n in names)


def _check_declared_counts(
    raw: dict, layers: Dict[int, HotColdLayer], errors: List[str]
) -> None:
    """Top-level "H" / "C" (optional, as the builder writes them) must agree with
    the layers' lists: an integer for every layer, or "per-layer" with
    "H_by_layer" / "C_by_layer" giving each layer's count."""
    for key, by_key, tier in (("H", "H_by_layer", "hot"), ("C", "C_by_layer", "cold")):
        declared = raw.get(key)
        if declared is None:
            continue
        if declared == "per-layer":
            by_layer = raw.get(by_key)
            if not isinstance(by_layer, dict):
                errors.append(f'{key} is "per-layer" but {by_key} is missing')
                continue
            for layer_id, entry in layers.items():
                want = by_layer.get(str(layer_id))
                if want != len(getattr(entry, tier)):
                    errors.append(
                        f"layers[{layer_id}]: {len(getattr(entry, tier))} {tier} experts, "
                        f"{by_key} says {want!r}"
                    )
        elif isinstance(declared, int) and not isinstance(declared, bool):
            bad = sorted(
                i for i, e in layers.items() if len(getattr(e, tier)) != declared
            )
            if bad:
                errors.append(
                    f"{key} is {declared} but layers {bad[:8]} hold "
                    f"{sorted({len(getattr(layers[i], tier)) for i in bad})} {tier} experts"
                )
        else:
            errors.append(f'{key} must be an integer or "per-layer", got {declared!r}')


def _read_safetensors_header(path: str) -> dict:
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n))


def check_checkpoint_index(model_dir: str, manifest: HotColdManifest) -> None:
    """Index-level checks that need no tensor data: every cold tensor is present
    with its type tag in its shard's metadata and its shape, and no native tensor
    of a cold expert is listed."""
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    if not os.path.exists(index_path):
        raise HotColdManifestError(f"{index_path} is missing")
    with open(index_path) as f:
        weight_map = json.load(f).get("weight_map") or {}
    errors: List[str] = []
    for name in weight_map:
        m = _NATIVE_EXPERT_RE.match(name)
        if m is None:
            continue
        entry = manifest.layer(int(m.group(1)))
        if entry is not None and int(m.group(2)) in entry.cold_slot:
            errors.append(f"{name}: a native tensor of cold expert {m.group(2)}")
            if len(errors) > 16:
                break
    if manifest.version != 1:
        # every cold tensor of the index is one the manifest names (a group's, in a
        # layer where the group holds experts); none has the format 1 name
        expected = {n for i in manifest.layers for _, _, n in manifest.cold_tensors(i)}
        for name in weight_map:
            if (
                _COLD_RAW_RE.match(name) or _COLD_RAW_GROUP_RE.match(name)
            ) and name not in expected:
                errors.append(f"{name}: a cold tensor the manifest does not name")
                if len(errors) > 16:
                    break
    groups = {g.name: g for g in manifest.groups}
    headers: Dict[str, dict] = {}
    for layer_id in sorted(manifest.layers):
        counts = {g.name: g.count for g in manifest.groups_of(layer_id)}
        for group, proj, name in manifest.cold_tensors(layer_id):
            want_type = groups[group].ggml_type[proj]
            want_rows = groups[group].row_bytes[proj]
            shard = weight_map.get(name)
            if shard is None:
                errors.append(f"{name}: missing from the index")
                continue
            if shard not in headers:
                headers[shard] = _read_safetensors_header(
                    os.path.join(model_dir, shard)
                )
            header = headers[shard]
            meta = header.get(name) or {}
            tag = (header.get("__metadata__") or {}).get(
                SHARD_TYPE_KEY.format(name=name)
            )
            if tag is None or str(tag) != str(want_type):
                errors.append(
                    f"{name}: shard type tag {tag!r} differs from the manifest's "
                    f"{want_type}"
                )
            if meta.get("dtype") != "U8":
                errors.append(f"{name}: dtype {meta.get('dtype')!r}, expected U8")
            rows = None
            shape = meta.get("shape")
            if isinstance(shape, list) and len(shape) == 3:
                rows = shape[2]
            num_cold = (
                manifest.num_cold_of(layer_id)
                if manifest.version == 1
                else counts[group]
            )
            if shape is None or shape[0] != num_cold or rows != want_rows:
                errors.append(
                    f"{name}: shape {shape} needs [{num_cold}, *, {want_rows}]"
                )
    if errors:
        details = "\n".join(f"- {e}" for e in errors[:32])
        raise HotColdManifestError(
            f"Hot/cold checkpoint {model_dir} refused:\n{details}"
        )


_CACHE: Dict[Tuple[str, int, int, int, Optional[int]], HotColdManifest] = {}


def load_manifest(
    path: str,
    *,
    n_routed_experts: int,
    hidden_size: int,
    moe_intermediate_size: int,
    num_hidden_layers: Optional[int] = None,
) -> HotColdManifest:
    key = (
        os.path.realpath(path),
        n_routed_experts,
        hidden_size,
        moe_intermediate_size,
        num_hidden_layers,
    )
    if key not in _CACHE:
        with open(path) as f:
            raw = json.load(f)
        _CACHE[key] = parse_manifest(
            raw,
            path=path,
            n_routed_experts=n_routed_experts,
            hidden_size=hidden_size,
            moe_intermediate_size=moe_intermediate_size,
            num_hidden_layers=num_hidden_layers,
        )
    return _CACHE[key]


def hotcold_manifest_path(config, model_path: Optional[str] = None) -> Optional[str]:
    """The manifest path a config names, or None for an ordinary checkpoint."""
    resolved = getattr(config, "hotcold_manifest_path", None)
    if resolved:
        return resolved
    spec = getattr(config, "hotcold", None)
    if not spec:
        return None
    if not isinstance(spec, dict) or not isinstance(spec.get("manifest"), str):
        raise HotColdManifestError(
            f'config "hotcold" must be {{"manifest": "<file>"}}, got {spec!r}'
        )
    path = spec["manifest"]
    if not os.path.isabs(path):
        base = model_path or getattr(config, "_name_or_path", None) or ""
        path = os.path.join(base, path)
    return path


def manifest_of_config(
    config, model_path: Optional[str] = None
) -> Optional[HotColdManifest]:
    path = hotcold_manifest_path(config, model_path)
    if path is None:
        return None
    return load_manifest(
        path,
        n_routed_experts=int(config.n_routed_experts),
        hidden_size=int(config.hidden_size),
        moe_intermediate_size=int(config.moe_intermediate_size),
        num_hidden_layers=int(config.num_hidden_layers),
    )


def groups_text(
    manifest: HotColdManifest, layer_ids: Optional[Iterable[int]] = None
) -> str:
    """ "g0 (22/22, 1640/738 B) 7061 experts in 40 layers; ..." over the layers given."""
    ids = sorted(
        manifest.layers
        if layer_ids is None
        else (int(x) for x in layer_ids if int(x) in manifest.layers)
    )
    parts = []
    for index, g in enumerate(manifest.groups):
        counts = [
            manifest.layers[i].group_ranges[index][1]
            - manifest.layers[i].group_ranges[index][0]
            for i in ids
        ]
        parts.append(
            f"{g.name} ({g.w13_type}/{g.w2_type}, {g.row_bytes['w1']}/"
            f"{g.row_bytes['w2']} B) {sum(counts)} experts in "
            f"{sum(1 for c in counts if c)} layers"
        )
    return "; ".join(parts)


def attach_hotcold_manifest(
    configs: Iterable, model_path: str
) -> Optional[HotColdManifest]:
    """Validate a hot/cold checkpoint at config time and record the resolved
    manifest path on every config object (they may be one object)."""
    configs = [c for c in configs if c is not None]
    owner = next((c for c in configs if getattr(c, "hotcold", None)), None)
    if owner is None:
        return None
    path = hotcold_manifest_path(owner, model_path)
    if not os.path.exists(path):
        raise HotColdManifestError(f"hot/cold manifest {path} does not exist")
    text = next(
        (c for c in configs if getattr(c, "n_routed_experts", None) is not None), owner
    )
    manifest = load_manifest(
        path,
        n_routed_experts=int(text.n_routed_experts),
        hidden_size=int(text.hidden_size),
        moe_intermediate_size=int(text.moe_intermediate_size),
        num_hidden_layers=int(text.num_hidden_layers),
    )
    indexed = os.path.isdir(model_path)
    if indexed:
        check_checkpoint_index(model_path, manifest)
    for c in configs:
        c.hotcold_manifest_path = path
    if manifest.version != 1:
        logger.info(
            "hot/cold manifest %s: format %s, %d layers, %s of %d routed "
            "experts a layer, cold groups %s, index %s",
            path,
            manifest.format,
            len(manifest.layers),
            manifest.counts_text(),
            manifest.n_routed_experts,
            groups_text(manifest),
            "checked" if indexed else "not checked",
        )
        return manifest
    logger.info(
        "hot/cold manifest %s: format %s, %d layers, %s of %d routed "
        "experts a layer, cold ggml types w1 %d w3 %d w2 %d, row bytes %d / %d / %d, "
        "index %s",
        path,
        MANIFEST_FORMAT,
        len(manifest.layers),
        manifest.counts_text(),
        manifest.n_routed_experts,
        manifest.ggml_type["w1"],
        manifest.ggml_type["w3"],
        manifest.ggml_type["w2"],
        manifest.row_bytes["w1"],
        manifest.row_bytes["w3"],
        manifest.row_bytes["w2"],
        "checked" if indexed else "not checked",
    )
    return manifest


class HotColdWeightMap:
    """The loader side of a hot/cold checkpoint for one model (not the draft).

    ``take`` sees each tensor after the model's renames and the stage filter:
    a hot expert ``model.layers.L.mlp.experts.E.{gate,up,down}_proj.{weight,
    weight_scale_inv}`` loads into slot S of the hot FusedMoE
    (``mlp.experts.hot.w13_*`` / ``w2_*``) through its own weight_loader; a
    native tensor of a cold expert is refused; the cold tensors
    ``model.layers.L.mlp.experts_cold.{gate,up,down}_proj.qweight`` load into
    ``mlp.experts.cold.{w13,w2}_qweight``. Anything else is not taken.
    ``check_complete`` proves the count: 6·H distinct hot tensors (H of that
    layer) and 3 cold ones per layer of this stage.

    Format 2: ``model.layers.L.mlp.experts_cold.<group>.{gate,up,down}_proj.qweight``
    load into ``mlp.experts.cold.{w13,w2}_qweight`` when the layer has one group,
    else into ``{w13,w2}_qweight_<group>``; 3 cold tensors a group in use.
    """

    _COLD_SHARD = {
        "gate_proj": ("w13_qweight", 0),
        "up_proj": ("w13_qweight", 1),
        "down_proj": ("w2_qweight", None),
    }
    _HOT_SHARD = {
        "gate_proj": ("w13_", "w1"),
        "up_proj": ("w13_", "w3"),
        "down_proj": ("w2_", "w2"),
    }

    def __init__(
        self, manifest: HotColdManifest, layer_range: Optional[Tuple[int, int]] = None
    ):
        self.manifest = manifest
        self.layer_range = layer_range
        self.hot_seen: Dict[int, set] = {}
        self.cold_loaded: Dict[int, set] = {}

    def _on_stage(self, layer_id: int) -> bool:
        if self.layer_range is None:
            return True
        start, end = self.layer_range
        return start <= layer_id < end

    def _param(self, params_dict: dict, param_name: str, name: str, layer_id: int):
        param = params_dict.get(param_name)
        if param is None:
            raise HotColdManifestError(
                f"{name}: layer {layer_id} has no {param_name}; the model was not "
                "built from this manifest"
            )
        return param

    def take(self, name: str, tensor: torch.Tensor, params_dict: dict) -> Optional[str]:
        """Load ``name`` if it belongs to a hot/cold layer of this stage; returns
        the parameter name it loaded, or None when the tensor is not taken."""
        m = _HOT_HF_RE.match(name)
        if m is not None:
            layer_id, expert = int(m.group(1)), int(m.group(2))
            entry = self.manifest.layer(layer_id)
            if entry is None or not self._on_stage(layer_id):
                return None
            if expert in entry.cold_slot:
                raise HotColdManifestError(
                    f"{name}: the checkpoint holds a native tensor of cold expert "
                    f"{expert} of layer {layer_id}"
                )
            if expert not in entry.hot_slot:
                raise HotColdManifestError(
                    f"{name}: expert {expert} is in neither tier"
                )
            slot = entry.hot_slot[expert]
            key = (slot, m.group(3), m.group(4))
            seen = self.hot_seen.setdefault(layer_id, set())
            if key in seen:
                raise HotColdManifestError(f"{name}: seen twice")
            seen.add(key)
            prefix, shard_id = self._HOT_SHARD[m.group(3)]
            param_name = f"model.layers.{layer_id}.mlp.experts.hot.{prefix}{m.group(4)}"
            param = self._param(params_dict, param_name, name, layer_id)
            param.weight_loader(
                param, tensor, param_name, shard_id=shard_id, expert_id=slot
            )
            return param_name
        m = _COLD_HF_RE.match(name)
        if m is not None:
            layer_id, proj = int(m.group(1)), m.group(2)
            if self.manifest.layer(layer_id) is None:
                raise HotColdManifestError(
                    f"{name}: layer {layer_id} is not in the manifest"
                )
            if self.manifest.version != 1:
                raise HotColdManifestError(
                    f"{name}: a format 1 cold tensor in a {self.manifest.format} "
                    "checkpoint (its cold tensors name their group)"
                )
            if not self._on_stage(layer_id):
                return None
            param_leaf, shard_id = self._COLD_SHARD[proj]
            param_name = f"model.layers.{layer_id}.mlp.experts.cold.{param_leaf}"
            param = self._param(params_dict, param_name, name, layer_id)
            seen = self.cold_loaded.setdefault(layer_id, set())
            if proj in seen:
                raise HotColdManifestError(f"{name}: seen twice")
            param.weight_loader(param, tensor, shard_id)
            seen.add(proj)
            return param_name
        m = _COLD_HF_GROUP_RE.match(name)
        if m is not None:
            layer_id, group, proj = int(m.group(1)), m.group(2), m.group(3)
            if self.manifest.layer(layer_id) is None:
                raise HotColdManifestError(
                    f"{name}: layer {layer_id} is not in the manifest"
                )
            if self.manifest.version == 1:
                raise HotColdManifestError(
                    f"{name}: a cold group's tensor in a {self.manifest.format} "
                    "checkpoint"
                )
            in_use = {g.name for g in self.manifest.groups_of(layer_id)}
            if group not in in_use:
                raise HotColdManifestError(
                    f"{name}: group {group!r} holds no cold expert of layer {layer_id}"
                )
            if not self._on_stage(layer_id):
                return None
            param_leaf, shard_id = self._COLD_SHARD[proj]
            suffix = self.manifest.cold_param_suffix(layer_id, group)
            param_name = (
                f"model.layers.{layer_id}.mlp.experts.cold.{param_leaf}{suffix}"
            )
            param = self._param(params_dict, param_name, name, layer_id)
            seen = self.cold_loaded.setdefault(layer_id, set())
            if (group, proj) in seen:
                raise HotColdManifestError(f"{name}: seen twice")
            param.weight_loader(param, tensor, shard_id)
            seen.add((group, proj))
            return param_name
        return None

    def check_complete(self) -> None:
        errors = []
        stage, hot_total, cold_total = [], 0, 0
        for layer_id in sorted(self.manifest.layers):
            if not self._on_stage(layer_id):
                continue
            expect_hot = 6 * self.manifest.num_hot_of(layer_id)
            expect_cold = len(self.manifest.cold_tensors(layer_id))
            hot = len(self.hot_seen.get(layer_id, ()))
            cold = len(self.cold_loaded.get(layer_id, ()))
            stage.append(layer_id)
            hot_total += hot
            cold_total += cold
            if hot != expect_hot or cold != expect_cold:
                errors.append(
                    f"layer {layer_id}: {hot} hot tensors (expected {expect_hot}), "
                    f"{cold} cold tensors (expected {expect_cold})"
                )
        if errors:
            details = "\n".join(f"- {e}" for e in errors)
            raise HotColdManifestError(f"Hot/cold load incomplete:\n{details}")
        if self.manifest.version != 1:
            logger.info(
                "hot/cold load: layers %s..%s (%d), %d hot tensors, %d cold tensors "
                "(3 a group in use); %s; cold groups %s",
                stage[0] if stage else "none",
                stage[-1] if stage else "none",
                len(stage),
                hot_total,
                cold_total,
                self.manifest.counts_text(stage),
                groups_text(self.manifest, stage),
            )
            return
        if not stage or len({self.manifest.num_hot_of(i) for i in stage}) == 1:
            # one size on this stage: the line the boot proof reads, unchanged
            h = self.manifest.num_hot_of(stage[0]) if stage else 0
            c = self.manifest.num_cold_of(stage[0]) if stage else 0
            logger.info(
                "hot/cold load: layers %s..%s (%d), %d hot tensors (%d a layer, %d slots), "
                "%d cold tensors (3 a layer, %d slots)",
                stage[0] if stage else "none",
                stage[-1] if stage else "none",
                len(stage),
                hot_total,
                6 * h,
                h,
                cold_total,
                c,
            )
        else:
            logger.info(
                "hot/cold load: layers %s..%s (%d), %d hot tensors, %d cold tensors (3 a layer); %s",
                stage[0],
                stage[-1],
                len(stage),
                hot_total,
                cold_total,
                self.manifest.counts_text(stage),
            )

    def _loaded_slice(self, params_dict: dict, name: str) -> Optional[torch.Tensor]:
        """The parameter slice a raw checkpoint tensor was loaded into: hot
        ``w13_*[slot]`` in FlashInfer's [up; gate] order (w3 rows, then w1),
        ``w2_*[slot]``; cold ``w13_qweight[:, :I]`` (w1), ``[:, I:]`` (w3),
        ``w2_qweight``. None for a tensor this map does not own."""
        m = _NATIVE_EXPERT_RE.match(name)
        if m is not None:
            layer_id, expert, proj, kind = (
                int(m.group(1)),
                int(m.group(2)),
                m.group(3),
                m.group(4),
            )
            entry = self.manifest.layer(layer_id)
            if entry is None or expert not in entry.hot_slot:
                return None
            leaf = "weight" if kind == "weight" else "weight_scale_inv"
            prefix = "w2_" if proj == "w2" else "w13_"
            param = params_dict.get(
                f"model.layers.{layer_id}.mlp.experts.hot.{prefix}{leaf}"
            )
            if param is None:
                return None
            rows = param.data[entry.hot_slot[expert]]
            if proj == "w2":
                return rows
            half = rows.shape[0] // 2
            return rows[:half] if proj == "w3" else rows[half:]
        m = _COLD_RAW_RE.match(name)
        g = None if m is not None else _COLD_RAW_GROUP_RE.match(name)
        if m is not None or g is not None:
            if m is not None:
                layer_id, proj, suffix = int(m.group(1)), m.group(2), ""
            else:
                layer_id, proj = int(g.group(1)), g.group(3)
                entry = self.manifest.layer(layer_id)
                if entry is None or g.group(2) not in {
                    s.name for s in self.manifest.groups_of(layer_id)
                }:
                    return None
                suffix = self.manifest.cold_param_suffix(layer_id, g.group(2))
            leaf = "w2_qweight" if proj == "w2" else "w13_qweight"
            param = params_dict.get(
                f"model.layers.{layer_id}.mlp.experts.cold.{leaf}{suffix}"
            )
            if param is None:
                return None
            if proj == "w2":
                return param.data
            half = param.data.shape[1] // 2
            return param.data[:, :half] if proj == "w1" else param.data[:, half:]
        return None

    def verify_against_shards(
        self, params_dict: dict, model_dir: str
    ) -> Dict[int, dict]:
        """Re-read every hot and cold tensor of this stage's hot/cold layers from
        the checkpoint's shards and compare its bytes with the parameter slice it
        was loaded into (``_loaded_slice``). Run after the load and before
        ``process_weights_after_loading``: the SM120 hot method interleaves its
        scales in place. One log line per layer (an error line on a mismatch);
        returns {layer: {"hot": (equal, total), "cold": (equal, total),
        "mismatch": [names]}}. Diagnostics (SGLANG_DSV41_HOTCOLD_VERIFY_LOAD)."""
        from safetensors import safe_open

        with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
            weight_map = json.load(f).get("weight_map") or {}
        by_layer: Dict[int, List[Tuple[str, str]]] = {}
        for name, shard in weight_map.items():
            m = (
                _NATIVE_EXPERT_RE.match(name)
                or _COLD_RAW_RE.match(name)
                or _COLD_RAW_GROUP_RE.match(name)
            )
            if m is None:
                continue
            layer_id = int(m.group(1))
            if self.manifest.layer(layer_id) is None or not self._on_stage(layer_id):
                continue
            by_layer.setdefault(layer_id, []).append((shard, name))
        handles = {}
        report: Dict[int, dict] = {}
        for layer_id in sorted(by_layer):
            counts = {"hot": [0, 0], "cold": [0, 0]}
            mismatch: List[str] = []
            for shard, name in sorted(by_layer[layer_id]):
                tier = (
                    "cold"
                    if _COLD_RAW_RE.match(name) or _COLD_RAW_GROUP_RE.match(name)
                    else "hot"
                )
                counts[tier][1] += 1
                if shard not in handles:
                    handles[shard] = safe_open(
                        os.path.join(model_dir, shard), framework="pt", device="cpu"
                    )
                dest = self._loaded_slice(params_dict, name)
                src = handles[shard].get_tensor(name)
                if dest is not None and _same_bytes(dest, src):
                    counts[tier][0] += 1
                else:
                    mismatch.append(
                        name if dest is not None else f"{name} (no parameter)"
                    )
            report[layer_id] = {
                "hot": tuple(counts["hot"]),
                "cold": tuple(counts["cold"]),
                "mismatch": mismatch,
            }
            line = (
                f"hot/cold verify layer {layer_id}: hot {counts['hot'][0]}/{counts['hot'][1]} and cold "
                f"{counts['cold'][0]}/{counts['cold'][1]} tensors byte-equal to the shards"
            )
            if mismatch:
                logger.error(
                    "%s; MISMATCH %d: %s", line, len(mismatch), ", ".join(mismatch[:8])
                )
            else:
                logger.info("%s", line)
        handles.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return report


def _same_bytes(dest: torch.Tensor, src: torch.Tensor) -> bool:
    """Whether a loaded parameter slice holds exactly the bytes of the checkpoint
    tensor (dtype ignored: E8M0 scales and packed FP4 compare as bytes)."""
    if (
        tuple(dest.shape) != tuple(src.shape)
        or dest.element_size() != src.element_size()
    ):
        return False
    if dest.element_size() == 1:
        a, b = dest.view(torch.uint8), src.view(torch.uint8)
    else:
        a, b = (
            dest.contiguous().view(-1).view(torch.uint8),
            src.contiguous().view(-1).view(torch.uint8),
        )
    return bool(torch.equal(a, b.to(a.device)))
