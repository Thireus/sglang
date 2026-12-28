"""Staged GGUF MoE int8 tensor-core matmul (MMQ) for packed GGUF experts.

Same result as ``gguf_moe_mmq`` and ``gguf_moe_mmq_wide`` (the same tile values,
products and float expression per element; the output bits are equal). What
differs is the memory traffic. The wide-block kernel spends about three quarters
of its time waiting for the scattered global loads of its unpack (two CTAs of
48 KiB of shared memory per multiprocessor leave the first-level cache almost no
room). Here one CTA of 16 warps per multiprocessor copies the packed rows of a
tile into shared memory with asynchronous copies (cp.async) one tile ahead,
unpacks them there against a grid table held in shared memory (no global load in
the unpack), and keeps the activations of all the block's columns in shared
memory; a multiprocessor unpacks and multiplies one tile while the next one's
bytes are on their way from memory.
The routing comes from ``moe_align_block_size(ids, wide, E, pad_expert_ids=True)``.

IQ2_S runs the kernel written for it (its unpack reads the staged rows and the
grid table in shared memory). The other types of ``GGUF_MOE_MMQ_STAGED_TYPES`` (every
type of ``gguf_moe_mmq``) run one template: the packed rows staged the same way, then
the type's own tile loader of ``gguf_moe_mmq`` on the staged copy (its tables stay
where they are) and the type's product; ``generic=True`` runs IQ2_S on that template
too. A type whose packed rows are too long for two staged tiles in one CTA keeps one:
its next tile travels while the current one is multiplied instead of from its unpack
on (the kernel chooses at its build). The types whose product reads the sums of the
8-bit activations (Q4_1, Q5_1, Q4_K, Q5_K) quantise into the layout that carries
them, as in ``gguf_moe_mmq``; the compact input's quantisation has both forms.

``run`` (2 to 4, at 64 routes a block): the run form. ``moe_align_block_size`` gives an
expert its routes as consecutive blocks, and the kernel above takes each block in a CTA
of its own: a tile of the expert travels to shared memory and is unpacked once a block,
twice for 128 routes and three times for 129. With ``run`` a CTA takes up to that many
blocks of one expert: per 256 values the tile is staged and unpacked once and multiplied
with the activations of each block in turn, which reach the one y tile of shared memory
half by half while the other half is multiplied. Every type runs the template (IQ2_S
too); the shared memory is the one-block kernel's, so every type keeps its staging.

``gguf_moe_mmq_staged_fused`` is the same projection for a layer whose experts sit in
several packed tensors, each of a type of its own, in one launch instead of one per
tensor: a CTA finds the tensor of its block of routes from the block's expert and
runs that tensor's kernel (one module per list of types).

ik_llama.cpp's nibble trellis types IQ4_NT and IQ3_NT, whose packed rows are not a
header and whole blocks, have a kernel of their own (gguf_moe_mmq_nt_staged.cuh): it
serves one tensor of such a type and a list of tensors that has one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.kernels.ops.moe.gguf_moe_mmq import (
    GGUF_MOE_MMQ_CLASSIC_TYPES,
    GGUF_MOE_MMQ_NT_TYPES,
    GGUF_MOE_MMQ_TYPES,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

GGUF_MOE_MMQ_STAGED_BLOCKS = (32, 64)
GGUF_MOE_MMQ_STAGED_DEFAULT_BLOCK = 64
# type -> the routes of one expert per CTA its staged kernel is built for. Every type of
# gguf_moe_mmq fits the shared memory of one CTA at 32 and at 64 routes (the staged
# packed rows, the activations of the block and the unpacked tile), with two staged
# tiles or with one; the kernel asserts the total at its build. The rows of each type
# are compared bit for bit with the 16-route kernel's in test_gguf_moe_staged_types.py.
GGUF_MOE_MMQ_STAGED_TYPES = {
    quant_type: GGUF_MOE_MMQ_STAGED_BLOCKS
    for quant_type in (*GGUF_MOE_MMQ_TYPES, *GGUF_MOE_MMQ_CLASSIC_TYPES)
}
# IQ4_NT and IQ3_NT on the kernel of their own, at the same block sizes
# (test_gguf_nt_cold_kernels.py). A table of its own: the all-GGUF MoE layer picks its
# staged types from the one above.
GGUF_MOE_MMQ_STAGED_NT_TYPES = {
    quant_type: GGUF_MOE_MMQ_STAGED_BLOCKS
    for quant_type in sorted(GGUF_MOE_MMQ_NT_TYPES)
}


# The run form: the blocks of one expert a CTA takes at most, at this block size. Every
# type keeps the staging buffers of its one-block kernel up to 4 blocks (the kernel
# asserts it at its build). The rows of each type are compared bit for bit with the
# 16-route kernel's in test_gguf_moe_staged_run.py.
GGUF_MOE_MMQ_STAGED_RUNS = (2, 3, 4)
GGUF_MOE_MMQ_STAGED_RUN_BLOCK = 64


def gguf_moe_mmq_staged_blocks(quant_type: int) -> Tuple[int, ...]:
    """The block sizes the staged kernel is built for with this type; () for none."""
    return GGUF_MOE_MMQ_STAGED_TYPES.get(int(quant_type), ())


def gguf_moe_mmq_staged_runs(quant_type: int, wide: int) -> Tuple[int, ...]:
    """The run lengths the staged kernel is built for with this type at ``wide``
    routes a block; () for none."""
    if int(wide) != GGUF_MOE_MMQ_STAGED_RUN_BLOCK or int(
        wide
    ) not in gguf_moe_mmq_staged_blocks(quant_type):
        return ()
    return GGUF_MOE_MMQ_STAGED_RUNS


@cache_once
def _load_gguf_moe_mmq_staged_module(
    dtype: torch.dtype, quant_type: int, wide: int, template: bool
) -> Module:
    from sglang.kernels.ops.moe.gguf_value_cubic import gguf_mmq_sources

    args = make_cpp_args(dtype, quant_type, wide, template)
    return load_jit(
        "gguf_moe_mmq_staged",
        *args,
        cuda_files=gguf_mmq_sources(quant_type, "moe/gguf_moe_mmq_staged.cuh"),
        cuda_wrappers=[
            ("project", f"gguf_moe_mmq_staged<{args}>"),
            ("project_rows", f"gguf_moe_mmq_staged_rows<{args}>"),
            ("project_counted", f"gguf_moe_mmq_staged_counted<{args}>"),
        ],
    )


def _jit_gguf_moe_mmq_staged_module(
    dtype: torch.dtype, quant_type: int, wide: int, generic: bool = False
) -> Module:
    """The staged module of (dtype, type, block). ``generic``: IQ2_S on the template
    of the other types; the other types have the template only."""
    if int(quant_type) in GGUF_MOE_MMQ_STAGED_NT_TYPES:
        return _jit_gguf_moe_mmq_staged_fused_module(dtype, (quant_type,), wide)
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Unsupported GGUF input dtype: {dtype}")
    if quant_type not in GGUF_MOE_MMQ_STAGED_TYPES:
        raise ValueError(f"Unsupported GGUF staged MMQ quantization type: {quant_type}")
    if wide not in GGUF_MOE_MMQ_STAGED_TYPES[quant_type]:
        raise ValueError(
            f"Unsupported GGUF staged MMQ block size for type {quant_type}: {wide}"
        )
    # one cached module whatever the spelling of the defaults (the layer's build at
    # load and the op's call share it); only IQ2_S has a kernel of its own
    return _load_gguf_moe_mmq_staged_module(
        dtype, int(quant_type), int(wide), bool(generic) or int(quant_type) != 22
    )


@cache_once
def _load_gguf_moe_mmq_staged_run_module(
    dtype: torch.dtype, quant_type: int, wide: int, run: int
) -> Module:
    from sglang.kernels.ops.moe.gguf_value_cubic import gguf_mmq_sources

    args = make_cpp_args(dtype, quant_type, wide, run)
    return load_jit(
        "gguf_moe_mmq_staged_run",
        *args,
        cuda_files=gguf_mmq_sources(quant_type, "moe/gguf_moe_mmq_staged_run.cuh"),
        cuda_wrappers=[
            ("project", f"gguf_moe_mmq_staged_run<{args}>"),
            ("project_rows", f"gguf_moe_mmq_staged_run_rows<{args}>"),
            ("project_counted", f"gguf_moe_mmq_staged_run_counted<{args}>"),
        ],
    )


def _jit_gguf_moe_mmq_staged_run_module(
    dtype: torch.dtype, quant_type: int, wide: int, run: int
) -> Module:
    """The run-form module of (dtype, type, block, blocks of one expert a CTA)."""
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Unsupported GGUF input dtype: {dtype}")
    if run not in gguf_moe_mmq_staged_runs(quant_type, wide):
        raise ValueError(
            f"Unsupported GGUF staged MMQ run for type {quant_type} at {wide} routes "
            f"a block: {run}"
        )
    return _load_gguf_moe_mmq_staged_run_module(
        dtype, int(quant_type), int(wide), int(run)
    )


@debug_kernel_api
def gguf_moe_mmq_staged(
    input: torch.Tensor,
    weight: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    type: int,
    row: int,
    top_k: int,
    tokens: int,
    wide: int = GGUF_MOE_MMQ_STAGED_DEFAULT_BLOCK,
    zero_init: bool = True,
    sorted_rows: Optional[torch.Tensor] = None,
    out_rows: Optional[int] = None,
    row_count: Optional[torch.Tensor] = None,
    *,
    expert_range: Optional[Tuple[int, int]] = None,
    out: Optional[torch.Tensor] = None,
    generic: bool = False,
    run: int = 1,
) -> torch.Tensor:
    """Project aligned routes through packed GGUF experts; inactive routes stay zero.

    The arguments are those of ``gguf_moe_mmq_wide``: ``input`` [tokens, K] (gate/up)
    or [tokens * top_k, K] with top_k=1 (down), ``weight`` uint8 [E, row, row_bytes]
    (16-byte aligned, every expert a multiple of 16 bytes), the routing tensors of ``moe_align_block_size(ids, wide, E,
    pad_expert_ids=True)``. Negative ids, padding and blocks past
    ``num_tokens_post_padded`` are skipped on the device (CUDA-graph safe). Returns
    [tokens * top_k, row] in the input dtype; only the rows of the active routes are
    written (``zero_init=False`` leaves the others undefined).

    ``sorted_rows`` (int32, aligned with ``sorted_token_ids``) with ``out_rows``
    writes sorted column ``c`` to row ``sorted_rows[c]`` of an ``[out_rows, row]``
    output: a caller that keeps the rows of its active routes only.

    ``row_count`` (int32 [1] on the device; not with ``sorted_rows``): only the
    first ``row_count[0]`` rows of ``input`` hold activations, in a buffer of
    ``tokens`` rows. The activation quantisation covers those rows and reads the
    count on the device; no id may point past them.

    ``expert_range`` (lo, hi): ``weight`` holds the experts lo .. hi - 1 of the
    routing (one group of a layer whose experts come in several types), expert
    ``e`` at index ``e - lo``; the blocks of the other experts are skipped on the
    device. None is (0, weight.shape[0]). ``out``: the caller's output buffer (the
    one shared by a layer's groups); the rows of this call's routes are written
    into it and it is neither allocated nor filled here. ``generic``: IQ2_S on the
    template of the other types (the same bits; for tests and measurements).
    ``run`` above 1: the run form, a CTA taking up to ``run`` consecutive blocks of
    one expert and unpacking its weights once for all of them (the same bits; every
    type on the template).
    """
    if int(type) in GGUF_MOE_MMQ_STAGED_NT_TYPES:
        first, end = expert_range or (0, weight.shape[0])
        if int(end) - int(first) != weight.shape[0]:
            raise ValueError(
                f"the experts {expert_range} are not the weight's {weight.shape[0]}"
            )
        return gguf_moe_mmq_staged_fused(
            input,
            (weight,),
            (int(type),),
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            row,
            top_k,
            tokens,
            wide,
            zero_init,
            sorted_rows,
            out_rows,
            row_count,
            first_expert=int(first),
            out=out,
        )
    k = input.shape[1]
    alloc = torch.zeros if zero_init else torch.empty
    if int(run) > 1:
        module = _jit_gguf_moe_mmq_staged_run_module(
            input.dtype, int(type), int(wide), int(run)
        )
    else:
        module = _jit_gguf_moe_mmq_staged_module(
            input.dtype, int(type), int(wide), bool(generic)
        )
    lo, hi = (0, weight.shape[0]) if expert_range is None else expert_range
    lo, hi = int(lo), int(hi)
    if row_count is not None:
        if sorted_rows is not None:
            raise ValueError(
                "row_count is for a compact input: its sorted ids are the rows already"
            )
        output = (
            alloc((tokens * top_k, row), dtype=input.dtype, device=input.device)
            if out is None
            else out
        )
        quantized_input = torch.empty(
            (k // 128, tokens, 36), dtype=torch.int32, device=input.device
        )
        module.project_counted(
            input,
            weight,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            output,
            quantized_input,
            row_count,
            top_k,
            row,
            tokens,
            lo,
            hi,
        )
        return output
    if sorted_rows is None:
        output = (
            alloc((tokens * top_k, row), dtype=input.dtype, device=input.device)
            if out is None
            else out
        )
        quantized_input = torch.empty(
            (k // 128, tokens, 36), dtype=torch.int32, device=input.device
        )
        module.project(
            input,
            weight,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            output,
            quantized_input,
            top_k,
            row,
            tokens,
            lo,
            hi,
        )
        return output
    if out_rows is None:
        raise ValueError("sorted_rows needs out_rows")
    output = (
        alloc((int(out_rows), row), dtype=input.dtype, device=input.device)
        if out is None
        else out
    )
    quantized_input = torch.empty(
        (k // 128, tokens, 36), dtype=torch.int32, device=input.device
    )
    module.project_rows(
        input,
        weight,
        sorted_token_ids,
        sorted_rows,
        expert_ids,
        num_tokens_post_padded,
        output,
        quantized_input,
        top_k,
        row,
        tokens,
        lo,
        hi,
    )
    return output


# The types a fused launch serves: IQ2_S and ik_llama.cpp's IQ2_KT (153), IQ3_KS (156)
# and IQ1_KT (158), at the block sizes of GGUF_MOE_MMQ_STAGED_TYPES. A type joins once
# its rows in a fused launch have been compared bit for bit with the one-tensor
# launches' (test_dsv41_hotcold_cold_call_gpu.py).
GGUF_MOE_MMQ_STAGED_FUSED_TYPES = frozenset({22, 153, 156, 158})
GGUF_MOE_MMQ_STAGED_FUSED_MAX_TENSORS = 4


def gguf_moe_mmq_staged_fused_serves(types: Sequence[int], wide: int) -> bool:
    """Whether one staged launch serves weight tensors of ``types`` (one type a
    tensor) at ``wide`` routes of one expert per CTA: two tensors or more, or one of a
    nibble trellis type."""
    nt = set(types) & set(GGUF_MOE_MMQ_STAGED_NT_TYPES)
    return (
        (1 if nt else 2) <= len(types) <= GGUF_MOE_MMQ_STAGED_FUSED_MAX_TENSORS
        and set(types) - nt <= GGUF_MOE_MMQ_STAGED_FUSED_TYPES
        and all(wide in gguf_moe_mmq_staged_blocks(t) for t in set(types) - nt)
        and all(wide in GGUF_MOE_MMQ_STAGED_NT_TYPES[t] for t in nt)
    )


@cache_once
def _load_gguf_moe_mmq_staged_fused_module(
    dtype: torch.dtype, types: Tuple[int, ...], wide: int
) -> Module:
    args = make_cpp_args(dtype, wide, *types)
    nt = bool(set(types) & set(GGUF_MOE_MMQ_STAGED_NT_TYPES))
    cls = f"{'GgufMoeMmqNtStaged' if nt else 'GgufMoeMmqStagedFused'}<{args}>"
    name = "gguf_moe_mmq_nt_staged" if nt else "gguf_moe_mmq_staged_fused"
    return load_jit(
        name,
        *args,
        cuda_files=[f"moe/{name}.cuh"],
        cuda_wrappers=[
            ("project", f"{cls}::run"),
            ("project_rows", f"{cls}::run_rows"),
            ("project_counted", f"{cls}::run_counted"),
        ],
    )


def _jit_gguf_moe_mmq_staged_fused_module(
    dtype: torch.dtype, types: Sequence[int], wide: int
) -> Module:
    """The fused staged module for weight tensors of ``types``, in the tensors'
    order, at ``wide`` routes of one expert per CTA."""
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Unsupported GGUF input dtype: {dtype}")
    key = tuple(int(t) for t in types)
    if not gguf_moe_mmq_staged_fused_serves(key, int(wide)):
        raise ValueError(
            f"a fused GGUF staged MMQ launch takes 2 to "
            f"{GGUF_MOE_MMQ_STAGED_FUSED_MAX_TENSORS} weight tensors of the types "
            f"{sorted(GGUF_MOE_MMQ_STAGED_FUSED_TYPES)} and "
            f"{sorted(GGUF_MOE_MMQ_STAGED_NT_TYPES)}, or one of the latter, at a block "
            f"size each is built for; got {key} at {wide}"
        )
    return _load_gguf_moe_mmq_staged_fused_module(dtype, key, int(wide))


@debug_kernel_api
def gguf_moe_mmq_staged_fused(
    input: torch.Tensor,
    weights: Sequence[torch.Tensor],
    types: Sequence[int],
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    row: int,
    top_k: int,
    tokens: int,
    wide: int = GGUF_MOE_MMQ_STAGED_DEFAULT_BLOCK,
    zero_init: bool = True,
    sorted_rows: Optional[torch.Tensor] = None,
    out_rows: Optional[int] = None,
    row_count: Optional[torch.Tensor] = None,
    *,
    first_expert: int = 0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``gguf_moe_mmq_staged`` for several weight tensors in one launch.

    ``weights[g]`` uint8 [E_g, row, row_bytes of ``types[g]``] (each as
    ``gguf_moe_mmq_staged`` takes its weight); the tensors hold consecutive ranges of
    the routing's experts: the first the experts ``first_expert`` to
    ``first_expert + E_0 - 1``, each next one the E_g that follow. The other
    arguments are ``gguf_moe_mmq_staged``'s (the routing over all experts,
    ``sorted_rows`` with ``out_rows``, ``row_count``, ``zero_init``, ``out``). The
    activations are quantised once. The row of a route is the one
    ``gguf_moe_mmq_staged`` writes for its tensor alone; the rows of the routes of an
    expert in no tensor are not written.
    """
    if len(types) != len(weights):
        raise ValueError(f"{len(weights)} weight tensors for {len(types)} types")
    k = input.shape[1]
    module = _jit_gguf_moe_mmq_staged_fused_module(input.dtype, types, int(wide))
    if sorted_rows is not None:
        if row_count is not None:
            raise ValueError(
                "row_count is for a compact input: its sorted ids are the rows already"
            )
        if out_rows is None:
            raise ValueError("sorted_rows needs out_rows")
        shape = (int(out_rows), row)
    else:
        shape = (tokens * top_k, row)
    if out is None:
        alloc = torch.zeros if zero_init else torch.empty
        out = alloc(shape, dtype=input.dtype, device=input.device)
    quantized_input = torch.empty(
        (k // 128, tokens, 36), dtype=torch.int32, device=input.device
    )
    routing = (sorted_token_ids, expert_ids, num_tokens_post_padded)
    tail = (top_k, row, tokens, int(first_expert))
    if row_count is not None:
        module.project_counted(
            input, *weights, *routing, out, quantized_input, row_count, *tail
        )
    elif sorted_rows is not None:
        module.project_rows(
            input,
            *weights,
            sorted_token_ids,
            sorted_rows,
            expert_ids,
            num_tokens_post_padded,
            out,
            quantized_input,
            *tail,
        )
    else:
        module.project(input, *weights, *routing, out, quantized_input, *tail)
    return out
