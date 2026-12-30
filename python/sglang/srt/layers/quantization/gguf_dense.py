# SPDX-License-Identifier: Apache-2.0
"""The unquantised matrices of a GGUF file, and the layers built dense for them.

A quantised GGUF file may keep some matrices in F32, F16 or BF16: llama.cpp's
quantiser leaves the small ``ssm_alpha`` / ``ssm_beta`` projections of a
Gated-DeltaNet layer in F32, for one. ``GGUFConfig`` gives every layer the
packed-row method, which has no parameter for such a matrix. The loader
therefore tells the config what the file stores before it builds the model:

* a layer whose matrices are all unquantised in the file is built dense, in the
  model's dtype, a merged layer (QKV, gate and up, ``in_proj_ba``, ...) included;
* a merged layer with one part unquantised and one packed is refused, with the
  tensors and their types;
* every other layer, and a layer the file does not name, keeps the packed method.
"""

from __future__ import annotations

from typing import Dict, Iterable, Iterator, List, NamedTuple, Optional, Set, Tuple

import torch

from sglang.srt.layers.quantization.utils import resolve_dynamic_fused_shards

DENSE_TYPES = frozenset({"F32", "F16", "BF16"})


class FileMatrix(NamedTuple):
    module: str  # in the checkpoint's names: "model.layers.0.mlp.up_proj"
    tensor: str  # in the file: "blk.0.ffn_up.weight"
    type: str  # as the file stores it: "Q4_K"
    dense: bool


def _key(module: str) -> str:
    # the text model of a multimodal one is a level deeper than in the file's map
    return ".".join(p for p in module.split(".") if p != "language_model")


class GGUFFileMatrices:
    """What a GGUF file stores for the layers of a model."""

    def __init__(
        self,
        tensor_infos: Iterable,
        gguf_to_hf_name_map: Dict[str, str],
        packed_modules_mapping: Optional[Dict[str, List[str]]] = None,
    ):
        from sglang.srt.model_loader.gguf_ik import REPACKS

        # merged layer -> its parts (resolve_dynamic_fused_shards reads it)
        self.packed_modules_mapping = packed_modules_mapping or {}
        # the matrices whose layer was built dense, by FileMatrix.module
        self.built_dense: Set[str] = set()
        self._matrices: Dict[str, FileMatrix] = {}
        table = None
        for tensor in tensor_infos:
            name = gguf_to_hf_name_map.get(tensor.name, "")
            if not name.endswith(".weight"):
                continue
            module = name.removesuffix(".weight")
            kind = tensor.tensor_type.name
            base = REPACKS[kind][0] if kind in REPACKS else kind  # BF16_R16
            matrix = FileMatrix(module, tensor.name, kind, base in DENSE_TYPES)
            self._matrices[_key(module)] = matrix
            if tensor.name == "token_embd.weight":
                table = matrix
        if table is not None:
            # no output head in the file: the embedding table is the head too
            self._matrices.setdefault("lm_head", table)

    def keep_packed(self, tensors: Iterable[str]) -> None:
        """Leave the F16 and BF16 matrices among ``tensors`` to the packed method,
        which holds them as they are (an F32 one has no packed parameter)."""
        names = set(tensors)
        self._matrices = {
            key: m
            for key, m in self._matrices.items()
            if m.tensor not in names or not m.dense or m.type == "F32"
        }

    def parts(self, prefix: str) -> List[FileMatrix]:
        """The matrices of the file that make up the layer ``prefix``."""
        path, dot, leaf = _key(prefix).rpartition(".")
        shards = resolve_dynamic_fused_shards(self, leaf) or []
        found = [self._matrices.get(path + dot + shard) for shard in shards]
        found = [m for m in found if m is not None]
        own = self._matrices.get(path + dot + leaf)
        return found or ([own] if own is not None else [])

    def build_dense(self, prefix: str) -> bool:
        """Whether the layer ``prefix`` is built dense; its matrices are then
        handed over as dense weights (``hand_over``)."""
        parts = self.parts(prefix)
        dense = [m for m in parts if m.dense]
        if not dense:
            return False
        if len(dense) != len(parts):
            stored = ", ".join(f"{m.tensor} ({m.type})" for m in parts)
            raise ValueError(
                f"GGUF: {prefix} is one merged layer, and the file stores its parts "
                f"as {stored}. A merged layer holds packed rows or unquantised "
                "weights, not both: quantise all of these tensors, or none."
            )
        self.built_dense.update(m.module for m in dense)
        return True

    def hand_over(
        self, weights: Iterable[Tuple[str, torch.Tensor]]
    ) -> Iterator[Tuple[str, torch.Tensor]]:
        """The file's weights, those of the dense layers named ``weight``.

        ``gguf_quant_weights_iterator`` yields an F16 or BF16 matrix as a
        ``qweight`` with its ``qweight_type`` (an F32 one is a ``weight``).
        """
        for name, tensor in weights:
            module, _, kind = name.rpartition(".")
            if module in self.built_dense:
                if kind == "qweight_type":
                    continue
                if kind == "qweight":
                    name = f"{module}.weight"
            yield name, tensor
