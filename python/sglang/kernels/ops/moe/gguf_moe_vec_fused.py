"""GGUF MoE vector projections for several weight tensors in one launch.

A layer whose experts sit in several packed tensors, each of a ggml type of its own
(the cold groups of a hot/cold layer), makes one call per tensor on the one-tensor
ops (``gguf_moe_vec_multi``, ``gguf_moe_a8_vec`` with ``expert_range``): every call
launches the whole grid and skips the other tensors' routes. The ops here launch the
grid once: the tensors hold consecutive ranges of experts, the kernel finds the
tensor of a block of routes (or of a route) from its expert and runs the code of
that tensor's type. A route's row is bit for bit the one-tensor op's.

One module per list of types (one a tensor, in the tensors' order) and kernel:
``gguf_moe_vec_multi_fused`` (several routes of one expert per CTA, the grid of
``gguf_moe_vec_multi``) and ``gguf_moe_vec_fused`` (one route per CTA, the grid of
``gguf_moe_a8_vec``).

ik_llama.cpp's nibble trellis types IQ4_NT and IQ3_NT have kernels of their own here
(gguf_moe_vec_nt_fused.cuh): a list with one of them runs those, and so does a list of
one such tensor alone. They write the rows of ``gguf_moe_a8_vec`` and
``gguf_moe_vec_multi`` and ask for a row's exact columns ahead of the sum that needs
them, not behind its blocks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence, Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.jit.utils.common import is_sail_runtime
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.kernels.ops.moe.gguf_moe_vec import (
    GGUF_MOE_VEC_NT_TYPES,
    gguf_moe_vec_rows_per_block,
)
from sglang.kernels.ops.moe.gguf_moe_vec_multi import (
    GGUF_MOE_VEC_MULTI_DEFAULT_LANES,
    GGUF_MOE_VEC_MULTI_DEFAULT_ROUTES,
    GGUF_MOE_VEC_MULTI_DEFAULT_ROWS,
    GGUF_MOE_VEC_MULTI_ROUTES,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_IQ2_S = 22
# The types a fused launch serves: IQ2_S and ik_llama.cpp's IQ2_KT (153), IQ3_KS (156)
# and IQ1_KT (158). The kernels cover every type of the one-tensor kernels; a type
# joins this table once its rows in a fused launch have been compared bit for bit
# with the one-tensor ops' (test_dsv41_hotcold_cold_call_gpu.py).
GGUF_MOE_VEC_FUSED_TYPES = frozenset({_IQ2_S, 153, 156, 158})
# IQ4_NT and IQ3_NT, alone or beside the types above, compared the same way
# (test_gguf_nt_cold_kernels.py).
GGUF_MOE_VEC_FUSED_NT_TYPES = frozenset(GGUF_MOE_VEC_NT_TYPES)
GGUF_MOE_VEC_FUSED_MAX_TENSORS = 4
# Registers a thread of the multi-route kernel of a list with IQ4_NT or IQ3_NT, two
# tensors or more. An SM's scheduler holds 512 registers a lane and gets two warps of
# each CTA (32 x 8 threads): up to 80 registers three CTAs run on an SM, above that two.
# Without a limit ptxas takes 88 for IQ3_NT + IQ2_KT + IQ1_KT, and 69 to 104 for the
# other lists; none of them spills at 80. One tensor alone stays below by itself (69 and
# 72), and the one-route kernel (56) is slower at any limit.
GGUF_MOE_VEC_NT_MULTI_FUSED_REGISTERS = 80


def gguf_moe_vec_fused_serves(types: Sequence[int]) -> bool:
    """Whether one launch serves weight tensors of ``types`` (one type a tensor): two
    tensors or more, or one of a nibble trellis type."""
    least = 1 if set(types) & GGUF_MOE_VEC_FUSED_NT_TYPES else 2
    return (
        least <= len(types) <= GGUF_MOE_VEC_FUSED_MAX_TENSORS
        and set(types) <= GGUF_MOE_VEC_FUSED_TYPES | GGUF_MOE_VEC_FUSED_NT_TYPES
    )


@cache_once
def _load_gguf_moe_vec_fused_module(
    dtype: torch.dtype, types: Tuple[int, ...], routes: int, rows_per_block: int
) -> Module:
    # The flags of the one-tensor builds whose rows the module repeats: the
    # one-route kernel's and the multi-route template's take fast math on SM 9.0,
    # IQ2_S's multi-route kernel does not. A list that mixes IQ2_S with another
    # type takes the flag there, so IQ2_S's rows in it are not guaranteed to be
    # its own module's bits on SM 9.0 (see SGLANG_HOTCOLD_GROUP_FUSED).
    arch = current_arch()
    sm90 = arch.is_sm(9, 0)
    if set(types) & GGUF_MOE_VEC_FUSED_NT_TYPES:
        flags = ["--use_fast_math"] if sm90 else []
        nvcc = arch.cuda is not None and not is_sail_runtime()
        if routes and len(types) > 1 and nvcc:
            # nvcc's own option, not ptxas's: the front end works to the limit too,
            # and the lists that spill with the latter do not
            limit = GGUF_MOE_VEC_NT_MULTI_FUSED_REGISTERS
            flags.append(f"-maxrregcount={limit}")
        args = make_cpp_args(
            dtype, *([routes] if routes else []), rows_per_block, *types
        )
        entry = "GgufMoeVecNtMultiFused" if routes else "GgufMoeVecNtFused"
        return load_jit(
            "gguf_moe_vec_nt_multi_fused" if routes else "gguf_moe_vec_nt_fused",
            *args,
            cuda_files=["moe/gguf_moe_vec_nt_fused.cuh"],
            cuda_wrappers=[("project", f"{entry}<{args}>::run")],
            extra_cuda_cflags=flags,
        )
    if routes == 0:
        args = make_cpp_args(dtype, rows_per_block, *types)
        return load_jit(
            "gguf_moe_vec_fused",
            *args,
            cuda_files=["moe/gguf_moe_vec_fused.cuh"],
            cuda_wrappers=[("project", f"GgufMoeVecFused<{args}>::run")],
            extra_cuda_cflags=["--use_fast_math"] if sm90 else [],
        )
    args = make_cpp_args(dtype, routes, rows_per_block, *types)
    return load_jit(
        "gguf_moe_vec_multi_fused",
        *args,
        cuda_files=["moe/gguf_moe_vec_fused.cuh"],
        cuda_wrappers=[("project", f"GgufMoeVecMultiFused<{args}>::run")],
        extra_cuda_cflags=(
            ["--use_fast_math"] if sm90 and set(types) != {_IQ2_S} else []
        ),
    )


def _jit_gguf_moe_vec_fused_module(
    dtype: torch.dtype,
    types: Sequence[int],
    routes: int = 0,
    rows_per_block: Optional[int] = None,
) -> Module:
    """The module for weight tensors of ``types``, in the tensors' order.
    ``routes``: 2, 4 or 8 routes of one expert per CTA (the multi-route kernel, its
    default rows per CTA), or 0: one route per CTA (the one-route kernel, its
    SGLANG_GGUF_MOE_VEC_ROWS_PER_BLOCK)."""
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Unsupported GGUF input dtype: {dtype}")
    key = tuple(int(t) for t in types)
    if not gguf_moe_vec_fused_serves(key):
        raise ValueError(
            f"a fused GGUF vector launch takes 2 to {GGUF_MOE_VEC_FUSED_MAX_TENSORS} "
            f"weight tensors of the types {sorted(GGUF_MOE_VEC_FUSED_TYPES)} and "
            f"{sorted(GGUF_MOE_VEC_FUSED_NT_TYPES)}, or one of the latter; got {key}"
        )
    if routes not in (0,) + GGUF_MOE_VEC_MULTI_ROUTES:
        raise ValueError(f"Unsupported GGUF multi-route block size: {routes}")
    if rows_per_block is None:
        rows_per_block = (
            GGUF_MOE_VEC_MULTI_DEFAULT_ROWS if routes else gguf_moe_vec_rows_per_block()
        )
    if not 1 <= rows_per_block <= 32:
        raise ValueError(f"rows per CTA must be 1..32, got {rows_per_block}")
    return _load_gguf_moe_vec_fused_module(dtype, key, int(routes), int(rows_per_block))


@debug_kernel_api
def gguf_moe_vec_multi_fused(
    input: torch.Tensor,
    weights: Sequence[torch.Tensor],
    types: Sequence[int],
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    row: int,
    top_k: int,
    tokens: int,
    routes: int = GGUF_MOE_VEC_MULTI_DEFAULT_ROUTES,
    rows_per_block: int = GGUF_MOE_VEC_MULTI_DEFAULT_ROWS,
    lanes: int = GGUF_MOE_VEC_MULTI_DEFAULT_LANES,
    zero_init: bool = True,
    quantized_input: Optional[torch.Tensor] = None,
    *,
    first_expert: int = 0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``gguf_moe_vec_multi`` for several weight tensors in one launch.

    ``weights[g]`` uint8 [E_g, row, row_bytes of ``types[g]``]; the tensors hold
    consecutive ranges of the routing's experts: the first the experts
    ``first_expert`` to ``first_expert + E_0 - 1``, each next one the E_g that follow.
    The other arguments are ``gguf_moe_vec_multi``'s: the routing tensors of
    ``moe_align_block_size(ids, routes, E, pad_expert_ids=True)`` over all experts,
    ``quantized_input`` (the Q8_1 blocks of ``input`` when the caller has them),
    ``zero_init`` and ``out``. Returns [tokens * top_k, row]: the row of a route is
    the one ``gguf_moe_vec_multi`` writes for its tensor alone; the rows of the
    routes of an expert in no tensor are not written.
    """
    if len(types) != len(weights):
        raise ValueError(f"{len(weights)} weight tensors for {len(types)} types")
    if out is None:
        alloc = torch.zeros if zero_init else torch.empty
        out = alloc((tokens * top_k, row), dtype=input.dtype, device=input.device)
    padded = (input.shape[1] + 511) // 512 * 512
    prequantized = quantized_input is not None
    if not prequantized:
        quantized_input = torch.empty(
            (tokens, padded // 32 * 9), dtype=torch.int32, device=input.device
        )
    _jit_gguf_moe_vec_fused_module(input.dtype, types, routes, rows_per_block).project(
        input,
        *weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        out,
        quantized_input,
        top_k,
        row,
        tokens,
        int(lanes),
        int(prequantized),
        int(first_expert),
    )
    return out


@debug_kernel_api
def gguf_moe_vec_fused(
    input: torch.Tensor,
    weights: Sequence[torch.Tensor],
    types: Sequence[int],
    topk_ids: torch.Tensor,
    top_k: int,
    row: int,
    tokens: int,
    rows_per_block: Optional[int] = None,
    quantized_input: Optional[torch.Tensor] = None,
    *,
    first_expert: int = 0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``gguf_moe_a8_vec`` for several weight tensors in one launch.

    ``weights``, ``types`` and ``first_expert`` as ``gguf_moe_vec_multi_fused``;
    ``topk_ids`` contiguous int32 [tokens, top_k] (a negative route is written
    zero); ``quantized_input``: the Q8_1 rows of ``input`` when the caller has them
    (``gguf_moe_a8_vec_quantize``). Returns [tokens * top_k, row], every row written
    when the tensors hold every expert of the ids (``out``, when given, is not
    zero-filled: the row of a route of an expert in no tensor keeps its content).
    """
    if len(types) != len(weights):
        raise ValueError(f"{len(weights)} weight tensors for {len(types)} types")
    if out is None:
        out = torch.zeros((tokens * top_k, row), dtype=input.dtype, device=input.device)
    padded = (input.shape[1] + 511) // 512 * 512
    prequantized = quantized_input is not None
    if not prequantized:
        quantized_input = torch.empty(
            (tokens, padded // 32 * 9), dtype=torch.int32, device=input.device
        )
    _jit_gguf_moe_vec_fused_module(input.dtype, types, 0, rows_per_block).project(
        input,
        *weights,
        topk_ids,
        out,
        quantized_input,
        top_k,
        row,
        tokens,
        int(prequantized),
        int(first_expert),
    )
    return out
