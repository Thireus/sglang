# SPDX-License-Identifier: Apache-2.0
"""The activation-side Hadamard rotation of GGUF files that store rotated weights.

Prism files (``prism.hadamard.*`` metadata, ik_llama.cpp's llm_load_hadamard)
store a weight ``W`` as ``W' = W D H``: ``D`` a diagonal of +1 / -1 signs, ``H``
the normalised Walsh-Hadamard matrix applied in blocks of ``block_size``
columns. The engine then multiplies ``W'`` with ``H D x`` instead of ``x``
(``rotate_input``). An embedding table is stored with its rows rotated the same
way, so a looked-up row ``e'`` is turned back with ``D H e'``
(``unrotate_rows``); a tied output head multiplies with the rotated rows and
rotates its input like any other rotated weight.

The transform is computed as ik_llama.cpp computes it on the CPU (fast_ht in
ggml/src/iqk/iqk_cpu_ops.cpp): fp32, butterflies ``(a + b, a - b)`` over the
bits of the index from the lowest to the highest, then one multiply by the
fp32 product of ``0.707106781f`` taken once a stage. The CUDA kernel of
``hadamard_transform`` runs its stages in the same order, so with that scale
it gives the same bits; the torch path below does the same in elementwise ops
for the block sizes the kernel does not take and for CPU tensors.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

_IK_SQRT1_2 = np.float32(0.707106781)
# block sizes the CUDA kernel serves (power of two, 2^3 .. 2^15)
KERNEL_MIN_BLOCK, KERNEL_MAX_BLOCK = 8, 1 << 15


def ik_hadamard_scale(n: int) -> float:
    """ik's normalisation: 0.707106781f multiplied into an fp32 product once a stage."""
    scale = np.float32(1.0)
    h = 1
    while h < n:
        scale = np.float32(scale * _IK_SQRT1_2)
        h <<= 1
    return float(scale)


def is_block_size(n: int) -> bool:
    return n > 1 and (n & (n - 1)) == 0


def block_hadamard_reference(x: np.ndarray, block_size: int) -> np.ndarray:
    """numpy fp32 port of ik's fast_ht over the last axis, block by block."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    shape = x.shape
    y = x.reshape(-1, block_size).copy()
    h = 1
    while h < block_size:
        v = y.reshape(y.shape[0], block_size // (2 * h), 2, h)
        a = v[:, :, 0, :].copy()
        b = v[:, :, 1, :].copy()
        v[:, :, 0, :] = a + b
        v[:, :, 1, :] = a - b
        h <<= 1
    y *= np.float32(ik_hadamard_scale(block_size))
    return y.reshape(shape)


def _block_hadamard_torch(x: torch.Tensor, block_size: int) -> torch.Tensor:
    y = x.reshape(-1, block_size)
    h = 1
    while h < block_size:
        v = y.view(y.shape[0], block_size // (2 * h), 2, h)
        a, b = v[:, :, 0, :], v[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).view(-1, block_size)
        h <<= 1
    return (y * ik_hadamard_scale(block_size)).view(x.shape)


def _uses_kernel(x: torch.Tensor, block_size: int) -> bool:
    return x.is_cuda and KERNEL_MIN_BLOCK <= block_size <= KERNEL_MAX_BLOCK


def block_hadamard(x: torch.Tensor, block_size: int) -> torch.Tensor:
    """The transform of every ``block_size`` consecutive values of the last axis of
    an fp32 tensor, as ik computes it; a new tensor."""
    if x.dtype != torch.float32:
        raise TypeError(f"block_hadamard takes fp32, got {x.dtype}")
    if x.shape[-1] % block_size:
        raise ValueError(
            f"last dim {x.shape[-1]} is not a multiple of the block {block_size}"
        )
    if x.numel() == 0:
        # an empty batch (chunked prefill hands the logits step none): no launch
        return torch.empty_like(x)
    if not _uses_kernel(x, block_size):
        return _block_hadamard_torch(x.contiguous(), block_size)
    from sglang.kernels.ops.quantization.hadamard import hadamard_transform

    rows = x.contiguous()
    if rows.data_ptr() % 16:
        # the kernel loads 16-byte vectors
        rows = rows.clone()
    out = hadamard_transform(rows.view(-1, block_size), ik_hadamard_scale(block_size))
    return out.view(x.shape)


def prepare_block_hadamard(block_size: int, device: torch.device) -> None:
    """Build the kernel of this block size before any forward or graph capture."""
    if device.type != "cuda" or not (
        KERNEL_MIN_BLOCK <= block_size <= KERNEL_MAX_BLOCK
    ):
        return
    from sglang.kernels.ops.quantization.hadamard import precompile_hadamard

    precompile_hadamard(torch.float32, block_size, 1, 8)


class HadamardRotation:
    """The rotation of one layer's input: signs (or none), then blocks of H.

    ``signs`` are this layer's part of the file's sign vector (a row-parallel
    layer gets the slice of its input shard), fp32 +1 / -1 on the layer's device.
    """

    def __init__(self, block_size: int, signs: Optional[torch.Tensor]):
        if not is_block_size(block_size):
            raise ValueError(f"Hadamard block size {block_size} is not a power of two")
        self.block_size = int(block_size)
        self.signs = signs

    def __repr__(self) -> str:
        width = None if self.signs is None else int(self.signs.shape[0])
        return f"HadamardRotation(block_size={self.block_size}, signs={width})"

    def _check_width(self, n: int) -> None:
        if self.signs is not None and n != self.signs.shape[0]:
            raise ValueError(
                f"input width {n} differs from the sign vector's {self.signs.shape[0]}"
            )

    def rotate_input(self, x: torch.Tensor) -> torch.Tensor:
        """H D x in fp32 (ik's forward: signs first), returned in x's dtype."""
        self._check_width(x.shape[-1])
        y = x.to(torch.float32)
        if self.signs is not None:
            y = y * self.signs
        return block_hadamard(y, self.block_size).to(x.dtype)

    def lookup(self, ids, qweight, qweight_type, hidden_size) -> torch.Tensor:
        """The table rows of ``ids`` in fp32 (the fork's dequantiser of the type)."""
        return lookup_rows_f32(ids, qweight, qweight_type, hidden_size)

    def unrotate_rows(self, rows: torch.Tensor) -> torch.Tensor:
        """D H e' in fp32 (ik's inverse: Hadamard first, then signs)."""
        self._check_width(rows.shape[-1])
        y = block_hadamard(rows.to(torch.float32), self.block_size)
        if self.signs is not None:
            y = y * self.signs
        return y


def lookup_rows_f32(ids, qweight, qweight_type, hidden_size) -> torch.Tensor:
    """Table rows in fp32, through the fork's own dequantiser of the type."""
    from sglang.srt.layers.quantization.gguf import apply_gguf_embedding

    rows = apply_gguf_embedding(
        ids, qweight, int(qweight_type), hidden_size, dtype=torch.float32
    )
    return rows.to(torch.float32)


def prepare_lookup(qweight_type: int, device: torch.device) -> None:
    """Build the fp32 dequantiser of a rotated table's type before any forward
    (the JIT kernels of the ik types; ggml's types have prebuilt ones)."""
    if device.type != "cuda":
        return
    from sglang.kernels.ops.quantization.gguf_dequantize import (
        GGUF_DEQUANTIZE_TYPES,
        gguf_dequantize_warmup,
    )

    if int(qweight_type) in GGUF_DEQUANTIZE_TYPES:
        gguf_dequantize_warmup(torch.float32, [int(qweight_type)])
