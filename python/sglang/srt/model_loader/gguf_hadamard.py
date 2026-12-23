# SPDX-License-Identifier: Apache-2.0
"""``prism.hadamard.*``: GGUF files whose weights are stored Hadamard-rotated.

Prism files (ternary Bonsai packs and others) store some weights pre-rotated
and say so in their metadata; ik_llama.cpp then rotates the activations those
weights read (src/llama-model-loader.cpp llm_load_hadamard, src/llama-build-
context.cpp llm_build_hadamard_rotate). Served without the rotation such a file
gives fluent-looking text from a broken model, so this module either serves the
rotation exactly as ik does or refuses the file.

The keys, as ik reads them:

* ``prism.hadamard.version`` (1 or 2; absent: no rotation),
* ``prism.hadamard.block_size`` (a power of two),
* ``prism.hadamard.weight_names`` and ``inverse_weight_names``: the tensors
  whose input is rotated (ik treats both lists alike; the token embedding
  table, if listed, has its rows rotated and is turned back after the lookup),
* ``prism.hadamard.sign_widths`` / ``sign_values``: one +1 / -1 vector a width,
  concatenated (none: no signs),
* ``prism.hadamard.gdn_v_grouped``: the input of a Gated-DeltaNet ``ssm_out``
  is rotated in the grouped (HF) value-head order, not in llama.cpp's.

What the fork does with them: the activation of every listed linear layer is
rotated (fp32, ik's exact transform, then the layer's dtype) right before its
product, a listed embedding table is looked up in fp32 and turned back, and a
tied output head rotates its input. The packed weights are not touched. ik reads
these keys for ``qwen35`` and ``qwen4exp`` only; the fork serves ``qwen35``.
Everything else is refused with the reason: another architecture, an unknown
version, a bad block size or sign vector, a listed weight whose width is not a
multiple of the block or has no sign vector, a merged layer with only some of
its parts listed, a listed tensor that is not a linear weight or an embedding,
a tensor-parallel split that cuts a block, and a rotated embedding table or
output head when a draft model would be handed it (speculative decoding other
than NGRAM and STANDALONE).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

KEY = "prism.hadamard."
VERSIONS = (1, 2)
# ik_llama.cpp's llama_model::hadamard_rotation honours the keys for these only
IK_ARCHS = ("qwen35", "qwen4exp")
SERVED_ARCHS = ("qwen35",)

# qwen3_5's load_weights: checkpoint parameter -> the fused module that holds it
_QWEN3_5_STACKED = (
    ("qkv_proj", "q_proj"),
    ("qkv_proj", "k_proj"),
    ("qkv_proj", "v_proj"),
    ("gate_up_proj", "gate_proj"),
    ("gate_up_proj", "up_proj"),
    ("in_proj_qkvz.", "in_proj_qkv."),
    ("in_proj_qkvz.", "in_proj_z."),
    ("in_proj_ba.", "in_proj_b."),
    ("in_proj_ba.", "in_proj_a."),
)
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


class PrismHadamardError(ValueError):
    """A ``prism.hadamard`` file the GGUF model path cannot serve exactly."""


@dataclass
class PrismTransform:
    """One listed tensor: the width its rotation spans and ik's GDN reshape."""

    width: int
    perm: Optional[Tuple[int, int, int]] = None  # (head dim, n groups, repeat)


@dataclass
class PrismHadamard:
    version: int
    block_size: int
    signs: Dict[int, np.ndarray]  # width -> fp32 +1 / -1
    gdn_v_grouped: bool
    tensors: Dict[str, PrismTransform]  # GGUF tensor name -> transform
    absent: List[str] = field(default_factory=list)  # listed, not in the file

    def signs_for(self, width: int) -> Optional[np.ndarray]:
        return self.signs.get(width) if self.signs else None


def _field(fields, key, default=None):
    f = fields.get(key)
    return default if f is None else f.contents()


def declares_prism_hadamard(fields) -> bool:
    return fields.get(KEY + "version") is not None


def rotated_tensors(fields) -> set:
    """The tensors a file says are stored rotated (none if it declares nothing)."""
    if not declares_prism_hadamard(fields):
        return set()
    return {
        str(name)
        for key in ("weight_names", "inverse_weight_names")
        for name in _field(fields, KEY + key, []) or []
    }


def read_prism_hadamard(
    fields,
    tensor_ne0: Dict[str, int],
    arch: str,
    gdn_heads: Optional[Tuple[int, int]] = None,
) -> Optional[PrismHadamard]:
    """The rotations a file declares, checked as ik checks them (stricter: where
    ik warns and goes on without them, this refuses).

    ``tensor_ne0`` maps every tensor of the file to its first dim (its input
    width); ``gdn_heads`` = (value heads, key heads) of the Gated-DeltaNet layers.
    """
    version = _field(fields, KEY + "version")
    if version is None:
        return None
    where = f"prism.hadamard (version {version}, architecture {arch!r})"
    if arch not in SERVED_ARCHS:
        raise PrismHadamardError(
            f"{where}: Hadamard-rotated weights are served for {list(SERVED_ARCHS)} "
            f"only (ik_llama.cpp reads these keys for {list(IK_ARCHS)}; the SGLang "
            "GGUF path has no qwen4exp model)"
        )
    version = int(version)
    if version not in VERSIONS:
        raise PrismHadamardError(
            f"{where}: unknown version (ik_llama.cpp knows {list(VERSIONS)})"
        )
    block = _field(fields, KEY + "block_size")
    if block is None or int(block) <= 0 or int(block) & (int(block) - 1):
        raise PrismHadamardError(f"{where}: block_size {block} is not a power of two")
    block = int(block)
    if block < 2:
        raise PrismHadamardError(f"{where}: block_size {block} is too small")

    weight_names = list(_field(fields, KEY + "weight_names", []) or [])
    inverse_names = list(_field(fields, KEY + "inverse_weight_names", []) or [])
    if not weight_names and not inverse_names:
        return None

    widths = [int(w) for w in (_field(fields, KEY + "sign_widths", []) or [])]
    values = [int(v) for v in (_field(fields, KEY + "sign_values", []) or [])]
    signs: Dict[int, np.ndarray] = {}
    off = 0
    for w in widths:
        if w <= 0 or w % block or off + w > len(values):
            raise PrismHadamardError(f"{where}: invalid sign width {w}")
        v = np.asarray(values[off : off + w], dtype=np.int64)
        if not np.all((v == 1) | (v == -1)):
            raise PrismHadamardError(f"{where}: sign values must be +1 or -1")
        signs[w] = v.astype(np.float32)  # a repeated width: the last one wins, as in ik
        off += w

    grouped = bool(_field(fields, KEY + "gdn_v_grouped", False))
    tensors: Dict[str, PrismTransform] = {}
    absent: List[str] = []
    for name in weight_names + inverse_names:
        if name in tensors:
            continue
        ne0 = tensor_ne0.get(name)
        if ne0 is None:
            # ik warns and leaves it alone: there is nothing to rotate
            absent.append(name)
            continue
        if ne0 <= 0 or ne0 % block:
            raise PrismHadamardError(
                f"{where}: {name} has {ne0} input columns, not a multiple of the "
                f"block {block}"
            )
        if signs and ne0 not in signs:
            raise PrismHadamardError(
                f"{where}: {name} has no sign vector of width {ne0} (the file has "
                f"{sorted(signs)})"
            )
        perm = None
        if grouped and ".ssm_out." in name and gdn_heads is not None:
            n_v, n_k = gdn_heads
            if n_v > 0 and n_k > 0 and ne0 % n_v == 0 and n_v % n_k == 0:
                perm = (ne0 // n_v, n_k, n_v // n_k)
        tensors[name] = PrismTransform(ne0, perm)
    return PrismHadamard(version, block, signs, grouped, tensors, absent)


def grouped_order(width: int, perm: Optional[Tuple[int, int, int]]) -> np.ndarray:
    """ik's GDN v-grouped reshape: tiled [hd, nk, rep] -> grouped [hd, rep, nk].

    Entry j of the result is the index of the input value that lands at j.
    """
    idx = np.arange(width, dtype=np.int64)
    if perm is None:
        return idx
    hd, nk, rep = perm
    if hd * nk * rep != width:
        raise PrismHadamardError(f"GDN reshape {perm} does not cover {width} columns")
    # ggml_reshape_4d(x, hd, nk, rep, n) then ggml_permute(0, 2, 1, 3): numpy's
    # axes are the reverse of ggml's
    return idx.reshape(rep, nk, hd).transpose(1, 0, 2).reshape(-1)


# ----------------------------------------------------------------------------
# the plan: GGUF names -> the model's modules


def qwen3_5_module_of(hf_name: str) -> Tuple[str, str]:
    """(module path, path of the unfused module) of a checkpoint parameter in the
    fork's qwen3_5 models (their load_weights renames)."""
    name = hf_name
    if name.startswith("language_model."):
        name = "model." + name
    name = name.replace("model.language_model.", "model.")
    name = name.replace(".self_attn", "")
    own = name.rpartition(".")[0]
    for fused, part in _QWEN3_5_STACKED:
        if part in name:
            return name.replace(part, fused).rpartition(".")[0], own
    return own, own


def _layer_id(path: str) -> Optional[int]:
    m = _LAYER_RE.search(path + ".")
    return None if m is None else int(m.group(1))


@dataclass
class _Target:
    module: object
    path: str
    names: List[str]  # the GGUF names it reads that are listed
    parts: List[str]  # every GGUF name of the file it reads
    transform: Optional[PrismTransform] = None


def plan_modules(
    prism: PrismHadamard,
    model,
    gguf_to_hf: Dict[str, str],
    file_names: Sequence[str],
    tied: bool,
) -> List[_Target]:
    """Which module rotates what; refuses a listed tensor the fork cannot rotate."""
    modules = dict(model.named_modules())
    hf_of = {g: h for g, h in gguf_to_hf.items()}
    present = set(file_names)

    def resolve(hf_name):
        fused, own = qwen3_5_module_of(hf_name)
        for path in (own, fused):
            if path in modules:
                return path
        return None

    # every module and the file tensors that feed it
    parts: Dict[str, List[str]] = {}
    for g in present:
        h = hf_of.get(g)
        if h is None:
            continue
        path = resolve(h)
        if path is not None:
            parts.setdefault(path, []).append(g)

    targets: Dict[str, _Target] = {}
    for g, t in prism.tensors.items():
        h = hf_of.get(g)
        if h is None:
            # the model never loads it (e.g. a draft head the target does not
            # build): nothing it computes reads the rotation
            logger.info("prism.hadamard: %s is not loaded by this model", g)
            continue
        path = resolve(h)
        if path is None:
            lid = _layer_id(h)
            inner = getattr(model, "model", model)
            start = getattr(inner, "start_layer", None)
            end = getattr(inner, "end_layer", None)
            if lid is not None and start is not None and not (start <= lid < end):
                continue  # a layer of another pipeline stage
            raise PrismHadamardError(f"prism.hadamard: {g} ({h}) has no module here")
        tgt = targets.get(path)
        if tgt is None:
            tgt = targets[path] = _Target(modules[path], path, [], parts.get(path, []))
        if tgt.transform is not None and (
            tgt.transform.width != t.width or tgt.transform.perm != t.perm
        ):
            raise PrismHadamardError(
                f"prism.hadamard: the parts of {path} have different rotations"
            )
        tgt.transform = t
        tgt.names.append(g)

    for tgt in targets.values():
        missing = sorted(set(tgt.parts) - set(tgt.names))
        if missing:
            raise PrismHadamardError(
                f"prism.hadamard: {tgt.path} multiplies {sorted(tgt.parts)} as one "
                f"matrix but only {sorted(tgt.names)} are rotated (missing {missing})"
            )

    # a tied output head multiplies with the rotated embedding rows
    embed = "token_embd.weight"
    if tied and embed in prism.tensors and "output.weight" not in present:
        head = modules.get("lm_head")
        embed_path = resolve(hf_of.get(embed, "model.embed_tokens.weight"))
        if head is not None and (embed_path is None or modules[embed_path] is not head):
            targets["lm_head"] = _Target(
                head, "lm_head", [embed], [embed], prism.tensors[embed]
            )
    return list(targets.values())


# ----------------------------------------------------------------------------
# loader hooks


def prepare(local_model_path: str, hf_config, gguf_to_hf: Dict[str, str], transform):
    """Read the file's rotations (None if it declares none) and tell the weight
    transform which Gated-DeltaNet out_proj columns to keep in the file's order."""
    from sglang.srt.model_loader.gguf_ik import open_gguf

    gf = open_gguf(local_model_path)
    if not declares_prism_hadamard(gf.fields):
        return None
    arch = str(_field(gf.fields, "general.architecture", ""))
    infos = gf.tensor_infos()
    ne0 = {t.name: int(t.shape[0]) for t in infos}
    heads = None
    if transform is not None and hasattr(transform, "num_v_heads"):
        heads = (int(transform.num_v_heads), int(transform.num_k_heads))
    prism = read_prism_hadamard(gf.fields, ne0, arch, heads)
    if prism is None:
        return None
    rotated_out_proj = {
        gguf_to_hf[g].rpartition(".")[0]
        for g in prism.tensors
        if ".ssm_out." in g and g in gguf_to_hf
    }
    if rotated_out_proj:
        if transform is None or not hasattr(transform, "out_proj_input_columns"):
            raise PrismHadamardError(
                "prism.hadamard: rotated ssm_out tensors need the qwen35 weight transform"
            )
        transform.prism_out_proj = rotated_out_proj
    text_config = getattr(hf_config, "text_config", None) or hf_config
    tied = bool(getattr(text_config, "tie_word_embeddings", False)) or bool(
        getattr(hf_config, "tie_word_embeddings", False)
    )
    return _Prepared(prism, gguf_to_hf, [t.name for t in infos], tied, transform)


def keep_rotated_out_proj(transform, name: str, tensor):
    """The weight transform's out_proj hook: a rotated out_proj keeps the file's
    columns (its columns are rotated values, not value heads). None: not rotated."""
    rotated = getattr(transform, "prism_out_proj", None)
    if not rotated or name.rpartition(".")[0] not in rotated:
        return None
    transform._count("out_proj_rotated")
    return tensor


@dataclass
class _Prepared:
    prism: PrismHadamard
    gguf_to_hf: Dict[str, str]
    file_names: List[str]
    tied: bool
    transform: object

    def attach(self, model, device) -> int:
        """Give every rotated module its rotation (and an input gather where ik's
        activation order differs from the model's); returns how many."""
        targets = plan_modules(
            self.prism, model, self.gguf_to_hf, self.file_names, self.tied
        )
        refuse_shared_rotation(targets, _speculative_algorithm())
        for tgt in targets:
            attach_rotation(
                tgt.module, tgt.path, self.prism, tgt.transform, self.transform, device
            )
        logger.info(
            "prism.hadamard version %d: block %d, %d rotated tensors on %d modules, "
            "%d sign widths, %d listed tensors not in the file",
            self.prism.version,
            self.prism.block_size,
            len(self.prism.tensors),
            len(targets),
            len(self.prism.signs),
            len(self.prism.absent),
        )
        return len(targets)


# the tensors a target model hands to its draft model
_SHARED = ("token_embd.weight", "output.weight")


def _speculative_algorithm() -> Optional[str]:
    from sglang.srt.runtime_context import get_spec

    try:
        return get_spec().speculative_algorithm
    except ValueError:  # no server context (a tool, a test)
        return None


def refuse_shared_rotation(targets: Sequence[_Target], algorithm) -> None:
    """Refuse a rotated embedding table or output head under speculative decoding.

    The rotation is an attribute of the module that holds a table
    (``gguf_hadamard``). The draft workers take the target's embedding table and
    output head, most as bare tensors (``get_embed_and_head`` /
    ``set_embed_and_head``, ``set_embed``, ``share_target_embedding``, the heads
    of the draft workers), and a draft loaded from the same file has its own
    table replaced by the target's. Either way the draft would read rotated rows
    without the rotation. NGRAM has no draft model and STANDALONE drafts keep
    their own weights: both are served.
    """
    if algorithm is None:
        return
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    algo = (
        SpeculativeAlgorithm.from_string(algorithm)
        if isinstance(algorithm, str)
        else algorithm
    )
    if algo.is_none() or algo.is_ngram() or algo.is_standalone():
        return
    shared = sorted({n for t in targets for n in t.names if n in _SHARED})
    if shared:
        raise PrismHadamardError(
            f"prism.hadamard: {', '.join(shared)} is stored rotated, and speculative "
            f"decoding ({getattr(algo, 'name', algorithm)}) hands the target's "
            "embedding table and output head to the draft model without the "
            "rotation, which belongs to the target's module. Serve this file without "
            "a draft model, or with NGRAM or STANDALONE."
        )


def _input_gather(path: str, t: PrismTransform, transform) -> Optional[np.ndarray]:
    """For a rotated Gated-DeltaNet out_proj: the columns of the model's (HF-order)
    input in the order ik rotates them, None if that is the model's own order.

    ik rotates its own activation, whose value heads are in llama.cpp's order
    (the file's), after the grouped reshape if the file asks for it.
    """
    if ".linear_attn.out_proj" not in path:
        return None
    file_cols = np.asarray(transform.out_proj_input_columns(), dtype=np.int64)
    if file_cols.shape[0] != t.width:
        raise PrismHadamardError(
            f"prism.hadamard: {path} has {t.width} input columns, the value heads "
            f"{file_cols.shape[0]}"
        )
    idx = file_cols[grouped_order(t.width, t.perm)]
    if np.array_equal(idx, np.arange(t.width)):
        return None
    return idx


def attach_rotation(
    module, path: str, prism: PrismHadamard, t, transform, device
) -> None:
    import torch

    from sglang.srt.layers.quantization.gguf import (
        GGUFEmbeddingMethod,
        GGUFLinearMethod,
    )
    from sglang.srt.layers.quantization.gguf_hadamard import (
        HadamardRotation,
        prepare_block_hadamard,
        prepare_lookup,
    )

    method = getattr(module, "quant_method", None)
    if not isinstance(method, GGUFLinearMethod):
        raise PrismHadamardError(
            f"prism.hadamard: {path} is served by {type(method).__name__}, which "
            "cannot rotate its input"
        )
    block = prism.block_size
    device = torch.device(device)
    if isinstance(method, GGUFEmbeddingMethod):
        full = part = int(getattr(module, "embedding_dim", t.width))
        start = 0
    else:
        full = int(module.input_size)
        part = int(getattr(module, "input_size_per_partition", full))
        start = 0
        if part != full:
            from sglang.srt.distributed.utils import get_group_rank_size

            rank, _ = get_group_rank_size(module.tp_group)
            start = rank * part
    if full != t.width:
        raise PrismHadamardError(
            f"prism.hadamard: {path} takes {full} inputs, the rotation spans {t.width}"
        )
    gather = _input_gather(path, t, transform) if transform is not None else None
    if part != full:
        if gather is not None:
            raise PrismHadamardError(
                f"prism.hadamard: {path} rotates its input in another value-head "
                "order than the model's; with that input split over tensor-parallel "
                "ranks the gather would move values between ranks. Serve this file "
                "with --tp-size 1."
            )
        if start % block or part % block:
            raise PrismHadamardError(
                f"prism.hadamard: the tensor-parallel shard [{start}, {start + part}) "
                f"of {path} cuts a Hadamard block of {block}; use a tensor-parallel "
                "size that keeps whole blocks on each rank"
            )
    signs = prism.signs_for(t.width)
    sign_tensor = None
    if signs is not None:
        sign_tensor = torch.from_numpy(signs[start : start + part].copy()).to(device)
    module.gguf_hadamard = HadamardRotation(block, sign_tensor)
    if gather is not None:
        if getattr(module, "gguf_input_index", None) is not None:
            raise PrismHadamardError(
                f"prism.hadamard: {path} already has an input gather"
            )
        module.gguf_input_index = torch.from_numpy(gather).to(device)
    prepare_block_hadamard(block, device)
    if isinstance(method, GGUFEmbeddingMethod):
        prepare_lookup(module.qweight_type.weight_type, device)
