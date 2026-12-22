"""The single-route GGUF MoE vector kernel of the IQ1 types, several rows of an expert a warp.

``gguf_moe_vec_iq1`` gives ``gguf_moe_a8_vec``'s output for IQ1_S, IQ1_M and the
row-group types IQ1_S_R4 and IQ1_M_R4 (the rows the loader makes of them), bit for bit.
Those types are bound by their unpacking: the kernel reads the activations of a block
once for several rows and looks the codebook up in shared memory
(sgl_kernel/quantization/gguf/moe_vec_iq1.cuh). From two bits a weight up the vector
kernel runs at the memory's speed and has nothing to gain from it.

``gguf_moe_vec_project`` is the vector projection of an all-GGUF MoE layer: that kernel
for the types and expert shapes it serves, ``gguf_moe_a8_vec`` for every other.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.kernels.ops.moe.gguf_moe_vec import gguf_moe_a8_vec
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# ggml type ids: IQ1_S, IQ1_M, IQ1_S_R4, IQ1_M_R4
GGUF_MOE_VEC_IQ1_TYPES = (19, 29, 219, 229)
GGUF_MOE_VEC_IQ1_ROWS = (2, 4, 8)
# Rows of an expert a warp takes and warps a CTA, by the time of both projections at one
# and four tokens on 128 experts of 4096 x 1536 and 256 of 7168 x 2048 (RTX 5090): eight
# rows for three types, four for IQ1_M_R4.
_ROWS_BY_TYPE = {19: 8, 29: 8, 219: 8, 229: 4}
GGUF_MOE_VEC_IQ1_DEFAULT_WARPS = 8


@cache_once
def _load_gguf_moe_vec_iq1_module(
    dtype: torch.dtype, quant_type: int, rows: int
) -> Module:
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Unsupported GGUF input dtype: {dtype}")
    if quant_type not in GGUF_MOE_VEC_IQ1_TYPES:
        raise ValueError(f"not a type of the IQ1 vector kernel: {quant_type}")
    if rows not in GGUF_MOE_VEC_IQ1_ROWS:
        raise ValueError(f"{GGUF_MOE_VEC_IQ1_ROWS} rows a warp, got {rows}")
    args = make_cpp_args(dtype, quant_type, rows)
    return load_jit(
        "gguf_moe_vec_iq1",
        *args,
        cuda_files=["moe/gguf_moe_vec_iq1.cuh"],
        cuda_wrappers=[("project", f"gguf_moe_vec_iq1<{args}>")],
        # the single-route module's flags (gguf_moe_vec.py): the two must round alike
        extra_cuda_cflags=["--use_fast_math"] if current_arch().is_sm(9, 0) else [],
    )


def _jit_gguf_moe_vec_iq1_module(
    dtype: torch.dtype, quant_type: int, rows: int | None = None
) -> Module:
    if rows is None:
        rows = _ROWS_BY_TYPE.get(int(quant_type), 0)
    # one cached module whatever the spelling of the default
    return _load_gguf_moe_vec_iq1_module(dtype, int(quant_type), int(rows))


def gguf_moe_vec_iq1_takes(type: int) -> bool:
    """Whether the type's vector projections run on the IQ1 kernel: one of its types,
    SGLANG_GGUF_MOE_VEC_IQ1 on and SGLANG_GGUF_MOE_KERNEL not "legacy" (the earlier
    launches)."""
    return (
        int(type) in _ROWS_BY_TYPE
        and envs.SGLANG_GGUF_MOE_VEC_IQ1.get()
        and (envs.SGLANG_GGUF_MOE_KERNEL.get() or "").strip().lower() != "legacy"
    )


def gguf_moe_vec_iq1_serves(type: int, row: int) -> bool:
    """Whether the vector projection of experts of ``row`` rows takes the IQ1 kernel: a
    type it takes, in whole groups of rows."""
    return gguf_moe_vec_iq1_takes(type) and row % _ROWS_BY_TYPE[int(type)] == 0


@debug_kernel_api
def gguf_moe_vec_iq1(
    input: torch.Tensor,
    weight: torch.Tensor,
    topk_ids: torch.Tensor,
    top_k: int,
    type: int,
    row: int,
    tokens: int,
    *,
    rows: int | None = None,
    warps: int = GGUF_MOE_VEC_IQ1_DEFAULT_WARPS,
    ctas: int = 0,
    expert_range: Optional[Tuple[int, int]] = None,
    out: Optional[torch.Tensor] = None,
    quantized_input: Optional[torch.Tensor] = None,
    prequantized: bool = False,
) -> torch.Tensor:
    """``gguf_moe_a8_vec`` for the IQ1 types: the same arguments, the same bits.

    ``rows`` rows of an expert a warp (``row`` is a multiple of it; None: the type's) and
    ``warps`` warps a CTA; ``ctas`` bounds the grid, whose CTAs then walk several groups
    of rows (0: by the GPU, moe_vec_grid.cuh). The output depends on none of the three.
    """
    if not 1 <= warps <= 16:  # 32 warps of 8 rows need more registers than a CTA has
        raise ValueError(f"1..16 warps a CTA, got {warps}")
    if out is None:
        out = torch.zeros((tokens * top_k, row), dtype=input.dtype, device=input.device)
    padded = (input.shape[1] + 511) // 512 * 512
    if quantized_input is None:
        if prequantized:
            raise ValueError("prequantized needs the quantized_input it names")
        quantized_input = torch.empty(
            (tokens, padded // 32 * 9), dtype=torch.int32, device=input.device
        )
    lo, hi = (0, weight.shape[0]) if expert_range is None else expert_range
    _jit_gguf_moe_vec_iq1_module(input.dtype, type, rows).project(
        input,
        weight,
        topk_ids,
        out,
        quantized_input,
        top_k,
        row,
        tokens,
        int(bool(prequantized)),
        int(lo),
        int(hi),
        int(warps),
        int(ctas),
    )
    return out


def gguf_moe_vec_project(
    input: torch.Tensor,
    weight: torch.Tensor,
    topk_ids: torch.Tensor,
    top_k: int,
    type: int,
    row: int,
    tokens: int,
    **kwargs,
) -> torch.Tensor:
    """The vector projection of an all-GGUF MoE layer: ``gguf_moe_a8_vec``'s arguments
    and bits, on the IQ1 kernel where it serves the type and the experts' rows."""
    project = (
        gguf_moe_vec_iq1 if gguf_moe_vec_iq1_serves(type, row) else gguf_moe_a8_vec
    )
    return project(input, weight, topk_ids, top_k, type, row, tokens, **kwargs)
