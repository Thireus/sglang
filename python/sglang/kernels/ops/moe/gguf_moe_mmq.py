"""GGUF MoE int8 tensor-core matmul (MMQ) for IQ2_S, IQ2_K, IQ4_KS, IQ2_KS, IQ3_KS, IQ2_KL
and trellis (IQ1_KT, IQ2_KT, IQ3_KT) experts.

The device code is ported from ik_llama.cpp's MoE MMQ (``mmq_id``) path, see
``sgl_kernel/quantization/gguf_mma/mmq_id.cuh``. The op is a drop-in for the
``ggml_moe_a8`` call shape: it takes ``moe_align_block_size`` routing built with
``gguf_moe_mmq_block_size(type)`` and quantises the activations itself.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    load_jit,
    make_cpp_args,
    parallel_compile,
)
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.kernels.ops.moe.gguf_moe_vec import (
    GGUF_MOE_VEC_IK_TYPES,
    GGUF_MOE_VEC_NT_ALIGNMENT,
    GGUF_MOE_VEC_NT_TYPES,
    gguf_moe_vec_columns,
    gguf_moe_vec_nt_row_bytes,
)
from sglang.kernels.ops.moe.gguf_type_headers import gguf_kernel_sources
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# ggml type id -> row header bytes, block bytes per 256 values (ggml_row_size).
GGUF_MOE_MMQ_TYPES = {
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
    162: (0, 52),  # TQK6 (two blocks of 128 values)
    163: (0, 60),  # TQK7 (the same)
    164: (0, 68),  # TQ2_T (the same)
    165: (0, 84),  # TQP5 (the same)
    166: (0, 100),  # TQP6 (the same)
    167: (0, 116),  # TQP7 (the same)
    133: (0, 208),  # Q6_0 (eight blocks of 32 values)
    151: (8, 256),  # Q8_KV
    39: (0, 136),  # MXFP4 (eight blocks of 32 values)
    168: (4, 144),  # NVFP4_KS (four blocks of 64 values)
    219: (2, 48),  # IQ1_S_R4 (rows as the loader regroups them, eight blocks of 32)
    229: (2, 56),  # IQ1_M_R4 (the same)
    399: (0, 258),  # Q8_K_R8 (the same)
    397: (0, 260),  # Q8_K_R16 (a float scale and 256 unsigned codes)
    346: (4, 102),  # IQ3_KS_R16 (IQ3_KS's blocks behind a float row scale)
    134: (2, 52),  # IQ1_BN (four blocks of 64 values)
    42: (0, 72),  # Q2_0 (the same, a half scale each)
    142: (0, 68),  # PQ2_0 (two blocks of 128 values)
    135: (4, 64),  # IQ2_BN (the same)
}
# ggml's classic types on the same kernel (sgl_kernel/quantization/gguf_mma/mmq_classic.cuh):
# a table of their own, the one above is also the set of types a hot/cold cold tier takes.
GGUF_MOE_MMQ_CLASSIC_TYPES = {
    2: (0, 144),  # Q4_0 (eight blocks of 32 values)
    3: (0, 160),  # Q4_1 (the same)
    6: (0, 176),  # Q5_0 (the same)
    7: (0, 192),  # Q5_1 (the same)
    8: (0, 272),  # Q8_0 (the same)
    10: (0, 84),  # Q2_K
    11: (0, 110),  # Q3_K
    12: (0, 144),  # Q4_K
    13: (0, 176),  # Q5_K
    14: (0, 210),  # Q6_K
    16: (0, 66),  # IQ2_XXS
    17: (0, 74),  # IQ2_XS
    18: (0, 98),  # IQ3_XXS
    19: (0, 50),  # IQ1_S
    20: (0, 144),  # IQ4_NL (eight blocks of 32 values)
    21: (0, 110),  # IQ3_S
    23: (0, 136),  # IQ4_XS
    29: (0, 56),  # IQ1_M
}
# ik_llama.cpp's nibble trellis types on the same kernel and its dense form
# (sgl_kernel/quantization/gguf_mma/mmq_nt.cuh): their packed rows are not a header and
# whole blocks (gguf_moe_vec.py GGUF_MOE_VEC_NT_TYPES), so they have no row above.
GGUF_MOE_MMQ_NT_TYPES = frozenset(GGUF_MOE_VEC_NT_TYPES)
GGUF_MOE_MMQ_BLOCKS = (16, 32)
# BLOCK 16 beat 32 on SM120 at every measured shape (RTX 5090, 3 types x 2 projections x 7 loads).
GGUF_MOE_MMQ_DEFAULT_BLOCK = 16


def _mmq_row_layout(quant_type: int) -> tuple:
    """Row header bytes and block bytes per 256 values of a type the kernel serves
    (the nibble trellis types: the row's float and the codes of 256 values; the bytes
    of their rows are ``gguf_moe_mmq_row_bytes``)."""
    quant_type = int(quant_type)
    if quant_type in GGUF_MOE_MMQ_TYPES:
        return GGUF_MOE_MMQ_TYPES[quant_type]
    if quant_type in GGUF_MOE_MMQ_CLASSIC_TYPES:
        return GGUF_MOE_MMQ_CLASSIC_TYPES[quant_type]
    if quant_type in GGUF_MOE_MMQ_NT_TYPES:
        return (4, 2 * GGUF_MOE_VEC_NT_TYPES[quant_type])
    raise ValueError(f"Unsupported GGUF MMQ quantization type: {quant_type}")


def gguf_moe_mmq_row_bytes(quant_type: int, k: int) -> int:
    """Bytes of one packed row of ``k`` values, row header included."""
    meta, block = _mmq_row_layout(quant_type)
    if k % 256:
        raise ValueError(f"GGUF MMQ needs K % 256 == 0, got {k}")
    if int(quant_type) in GGUF_MOE_MMQ_NT_TYPES:
        return gguf_moe_vec_nt_row_bytes(quant_type, k)
    return meta + k // 256 * block


def _mmq_row_columns(quant_type: int, row_bytes: int) -> int:
    """The values of packed rows of ``row_bytes`` bytes when they are whole steps of
    256 values, else 0."""
    if int(quant_type) in GGUF_MOE_MMQ_NT_TYPES:
        return gguf_moe_vec_columns(row_bytes, quant_type)
    meta, block = _mmq_row_layout(quant_type)
    if row_bytes > meta and (row_bytes - meta) % block == 0:
        return (row_bytes - meta) // block * 256
    return 0


def gguf_moe_mmq_block_size(quant_type: int) -> int:
    """Rows per expert block for ``moe_align_block_size`` (the kernel's mmq_x)."""
    _mmq_row_layout(quant_type)
    return GGUF_MOE_MMQ_DEFAULT_BLOCK


@cache_once
def _jit_gguf_moe_mmq_module(dtype: torch.dtype, quant_type: int, block: int) -> Module:
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Unsupported GGUF input dtype: {dtype}")
    _mmq_row_layout(quant_type)
    if block not in GGUF_MOE_MMQ_BLOCKS:
        raise ValueError(f"Unsupported GGUF MMQ block size: {block}")
    args = make_cpp_args(dtype, quant_type, block)
    return load_jit(
        "gguf_moe_mmq",
        *args,
        cuda_files=gguf_kernel_sources("mmq", quant_type, "moe/gguf_moe_mmq.cuh"),
        cuda_wrappers=[("project", f"gguf_moe_mmq<{args}>")],
    )


@debug_kernel_api
def gguf_moe_mmq(
    input: torch.Tensor,
    weight: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    type: int,
    row: int,
    top_k: int,
    tokens: int,
    block: int = GGUF_MOE_MMQ_DEFAULT_BLOCK,
    *,
    expert_range: Optional[Tuple[int, int]] = None,
    out: Optional[torch.Tensor] = None,
    quantized_input: Optional[torch.Tensor] = None,
    prequantized: bool = False,
) -> torch.Tensor:
    """Project aligned routes through packed GGUF experts; inactive routes stay zero.

    ``input`` is [tokens, K] (gate/up) or [tokens * top_k, K] with top_k=1 (down).
    ``weight`` is uint8 [E, row, row_bytes]. The routing tensors come from
    ``moe_align_block_size(ids, block, E, pad_expert_ids=True)``; negative ids,
    padding and blocks past ``num_tokens_post_padded`` are skipped on the device,
    so the call is CUDA-graph safe. Returns [tokens * top_k, row] in input dtype.

    One cold group of a layer of several types: ``expert_range`` (lo, hi) says that
    ``weight`` holds the experts lo .. hi - 1 of ``expert_ids`` (None: 0 .. E - 1),
    the blocks of the other experts are skipped; ``out`` [tokens * top_k, row]
    takes the rows (not zero-filled: the caller owns the other rows);
    ``quantized_input`` int32 [K / 128, tokens, 36] is the scratch of the
    activations in the type's layout (``gguf_moe_mmq_layout``), and with
    ``prequantized`` it already holds them (an earlier call of the same layout on
    the same input): one launch. The kernel checks that layout against the type's
    own: a call of another layout is refused, not read.
    """
    k = input.shape[1]
    # the layout a caller's scratch is shared in (0: the op's own scratch)
    layout = 0
    if quantized_input is not None:
        layout = 2 if gguf_moe_mmq_layout(type) == "ds4" else 1
    if out is None:
        output = torch.zeros(
            (tokens * top_k, row), dtype=input.dtype, device=input.device
        )
    else:
        output = out
    if quantized_input is None:
        if prequantized:
            raise ValueError("prequantized needs the quantized_input it names")
        quantized_input = torch.empty(
            (k // 128, tokens, 36), dtype=torch.int32, device=input.device
        )
    lo, hi = (0, weight.shape[0]) if expert_range is None else expert_range
    _jit_gguf_moe_mmq_module(input.dtype, int(type), int(block)).project(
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
        int(bool(prequantized)),
        layout,
        int(lo),
        int(hi),
    )
    return output


# The types whose product reads the activations' block sums (mmq_classic.cuh, kActSums):
# their activations are quantised in a layout of their own (ds4), every other type's in d4.
# The kernel refuses a shared scratch whose layout this table gets wrong for its type.
_GGUF_MOE_MMQ_ACT_SUMS_TYPES = frozenset({3, 7, 12, 13})


def gguf_moe_mmq_layout(type: int) -> str:
    """The layout the kernel quantises its activations to for ``type`` ("d4" or
    "ds4"): calls of two types of one layout can share the quantised activations
    (``prequantized``)."""
    return "ds4" if int(type) in _GGUF_MOE_MMQ_ACT_SUMS_TYPES else "d4"


# The dense form of the kernel: one packed matrix, a batch of consecutive activation
# rows (sgl_kernel/quantization/gguf_mma/mmq_dense.cuh). It serves every type of
# GGUF_MOE_MMQ_TYPES through that type's tile loader and products, with the MoE
# kernel's bits for the matrix as the one expert of every row.
#
# Its builds: the activation rows of a tile (the kernel's mmq_x). A tile's 128 rows of
# weights are unpacked once whatever its fill and every column of it is multiplied,
# so a call takes the build that costs least for its shape.
GGUF_MMQ_DENSE_TILES = (16, 32, 64, 128)
# What a block of 256 values of a tile costs besides its columns, in columns:
# unpacking the weights (measured on IQ4_KS, RTX PRO 6000 Blackwell: 0.94 us and
# 0.024 us a column).
_DENSE_TILE_FIXED_COLUMNS = 38
# Stream-k against plain tiling, measured there: about 5 % more a block, and the
# partial tiles of the range borders (about 20 us at 128 rows a tile, in units of a
# column of a block).
_DENSE_STREAM_K_FACTOR = 1.05
_DENSE_STREAM_K_PARTS = 800
# The address a packed row must start on (MmqTraits kAlignment) where it is not the
# vector kernel's for the type; 4 for a type in neither table.
GGUF_MMQ_DENSE_ALIGNMENT: Dict[int, int] = {22: 2}
# the classic types whose blocks are read 2 bytes at a time (Q2_K ends with a half2
# read in one 4-byte load, as the (d, m) pairs of Q4_1, Q5_1, Q4_K and Q5_K)
GGUF_MMQ_DENSE_ALIGNMENT.update(
    {t: 2 for t in (2, 6, 8, 11, 14, 16, 17, 18, 19, 20, 21, 29)}
)


@cache_once
def _jit_gguf_mmq_dense_module(
    dtype: torch.dtype, quant_type: int, tile: int
) -> Module:
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Unsupported GGUF input dtype: {dtype}")
    _mmq_row_layout(quant_type)
    if tile not in GGUF_MMQ_DENSE_TILES:
        raise ValueError(f"Unsupported GGUF dense MMQ tile: {tile}")
    args = make_cpp_args(dtype, quant_type, tile)
    return load_jit(
        "gguf_mmq_dense",
        *args,
        cuda_files=gguf_kernel_sources("mmq", quant_type, "gemm/gguf_mmq_dense.cuh"),
        cuda_wrappers=[("run", f"gguf_mmq_dense<{args}>")],
    )


@cache_once
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def gguf_mmq_matmul_plan(
    tokens: int, rows: int, k: int, sm_count: int
) -> Tuple[int, int]:
    """(tile, ranges) of a dense call of ``tokens`` activation rows on a matrix of
    ``rows`` rows of ``k`` values, on a device of ``sm_count`` multiprocessors: the
    build (mmq_x) and how its tiles are spread, 0 ranges for plain tiling (a CTA a
    tile), else stream-k with that many equal ranges.

    Plain tiling is ceil(tokens / tile) * ceil(rows / 128) CTAs of equal work, one
    a multiprocessor at a time, so it lasts as many rounds as that count fills the
    device, each of a tile's time: the fixed part plus its columns, a block. It
    wastes the last round's idle multiprocessors, which is most of the device for a
    decode batch on a low matrix. Stream-k cuts the same blocks into one equal
    range a multiprocessor and pays for the tiles its borders cut. The cheaper of
    the two wins, plain tiling and then the larger build where they are equal.
    SGLANG_GGUF_DENSE_MMQ_STREAM_K=0 keeps plain tiling: its bits do not depend on
    the plan.
    """
    row_tiles = -(-rows // 128)
    blocks = max(1, k // 256)
    sm_count = max(1, sm_count)
    stream_k = envs.SGLANG_GGUF_DENSE_MMQ_STREAM_K.get()
    best, best_cost = (GGUF_MMQ_DENSE_TILES[0], 0), None
    for tile in GGUF_MMQ_DENSE_TILES:
        tiles = -(-tokens // tile) * row_tiles
        column = _DENSE_TILE_FIXED_COLUMNS + tile
        plans = [(-(-tiles // sm_count) * column * blocks, 0)]
        if stream_k:
            share = max(1.0, tiles * blocks / sm_count)
            parts = _DENSE_STREAM_K_PARTS * tile / 128
            plans.append((share * column * _DENSE_STREAM_K_FACTOR + parts, sm_count))
        for cost, ranges in plans:
            if (
                best_cost is None
                or cost < best_cost
                or (cost == best_cost and ranges == 0)
            ):
                best, best_cost = (tile, ranges), cost
    return best


def gguf_mmq_matmul_prepare(dtype: torch.dtype, type: int) -> None:
    """Build (or load from the JIT cache) every build of the dense kernel for
    ``type``, before any forward or graph capture."""
    parallel_compile(
        [
            (lambda t=tile: _jit_gguf_mmq_dense_module(dtype, int(type), t))
            for tile in GGUF_MMQ_DENSE_TILES
        ]
    )


def gguf_mmq_matmul_serves_weight(qweight: torch.Tensor, type: int) -> bool:
    """The part of ``gguf_mmq_matmul_serves`` a matrix decides alone: a type of the
    MMQ kernel, whole packed rows of blocks of 256 values, contiguous, on the address
    the type's rows need, and a size the kernel's int32 offsets and its grid
    hold."""
    served = (
        int(type) in GGUF_MOE_MMQ_TYPES
        or int(type) in GGUF_MOE_MMQ_CLASSIC_TYPES
        or int(type) in GGUF_MOE_MMQ_NT_TYPES
    )
    if not served or qweight.dim() != 2:
        return False
    if int(type) in GGUF_MOE_MMQ_NT_TYPES:
        alignment = GGUF_MOE_VEC_NT_ALIGNMENT
    else:
        alignment = GGUF_MMQ_DENSE_ALIGNMENT.get(
            int(type), GGUF_MOE_VEC_IK_TYPES.get(int(type), (0, 0, 4))[2]
        )
    rows, row_bytes = qweight.shape
    return (
        qweight.dtype == torch.uint8
        and qweight.is_cuda
        and qweight.is_contiguous()
        and _mmq_row_columns(type, row_bytes) > 0
        and row_bytes % alignment == 0
        and qweight.data_ptr() % alignment == 0
        and rows > 0
        and rows <= 65535 * 128
        and rows * row_bytes <= 2**31 - 1
    )


def gguf_mmq_matmul_serves(x: torch.Tensor, qweight: torch.Tensor, type: int) -> bool:
    """Whether ``gguf_mmq_matmul`` takes this call: a type of the MMQ kernel, a 2-D
    input in a dtype the kernel is built for, whole packed rows (row header + K / 256
    blocks), contiguous, on the address the type's rows need, a matrix the kernel's
    int32 offsets and its grid hold. Any number of rows of input: a batch larger
    than the kernel's offsets of a call hold runs in chunks. A caller takes another
    path when it does not."""
    if x.dim() != 2:
        return False
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    k = x.shape[1]
    return (
        gguf_mmq_matmul_serves_weight(qweight, type)
        and qweight.device == x.device
        and k > 0
        and k % 256 == 0
        and qweight.shape[1] == gguf_moe_mmq_row_bytes(type, k)
    )


@debug_kernel_api
def gguf_mmq_matmul(
    x: torch.Tensor,
    qweight: torch.Tensor,
    type: int,
    tile: int | None = None,
    ranges: int | None = None,
) -> torch.Tensor:
    """``x @ W.T`` for one packed matrix ``qweight`` uint8 [rows, row_bytes] of a
    type of the MMQ kernel, multiplied from the packed bytes on int8 tensor cores:
    the weights are unpacked once a tile of activation rows and never dequantised
    whole. [tokens, rows] in ``x``'s dtype; the activations are rounded to Q8_1 as
    in ``gguf_moe_mmq``, whose bits plain tiling gives for the matrix as the one
    expert of every row. ``tile`` names the build and ``ranges`` the spread (0:
    plain tiling, else stream-k with that many ranges); by default both come from
    ``gguf_mmq_matmul_plan``, and a named build alone is plain tiling. The caller
    checks ``gguf_mmq_matmul_serves`` first.

    The kernel indexes a call's output with int32 offsets: a batch of more than
    (2**31 - 1) // rows rows runs in chunks of that many, each a call of its own
    (planned for its rows) with the bits it gives alone, into the one output."""
    tokens, rows = x.shape[0], qweight.shape[0]
    if tokens == 0 or rows == 0:
        return x.new_empty((tokens, rows))
    if not x.is_contiguous():
        x = x.contiguous()
    # every element of the output is written
    output = torch.empty((tokens, rows), dtype=x.dtype, device=x.device)
    chunk = (2**31 - 1) // rows
    for start in range(0, tokens, chunk):
        part = x[start : start + chunk]
        build, spread = tile, ranges
        if build is None:
            index = x.device.index
            if index is None:
                index = torch.cuda.current_device()
            build, planned = gguf_mmq_matmul_plan(
                part.shape[0], rows, x.shape[1], _sm_count(index)
            )
            if spread is None:
                spread = planned
        elif spread is None:
            spread = 0
        quantized_input = torch.empty(
            (x.shape[1] // 128, part.shape[0], 36), dtype=torch.int32, device=x.device
        )
        # the partial sums of the tiles a stream-k range border cuts (a head and a
        # tail a range); plain tiling reads none
        parts = torch.empty(
            max(1, 2 * spread * build * 128), dtype=torch.float32, device=x.device
        )
        _jit_gguf_mmq_dense_module(x.dtype, int(type), int(build)).run(
            part,
            qweight,
            output[start : start + chunk],
            quantized_input,
            parts,
            int(spread),
        )
    return output
