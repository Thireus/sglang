"""GGUF vector expert projections with consumer-owned inactive routes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    load_jit,
    make_cpp_args,
    parallel_compile,
)
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.kernels.ops.moe.gguf_type_headers import gguf_kernel_sources
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from tvm_ffi.module import Module


# The ggml / gguf-py types of the kernel (whole blocks a row, no row header).
_GGML_VEC_TYPES = frozenset(
    {2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29}
)
# Its ik_llama.cpp types: ggml type id -> (row header bytes, block bytes per 256
# values, the address a row must start on). ggml_row_size = header + K / 256 * block.
GGUF_MOE_VEC_IK_TYPES: Dict[int, Tuple[int, int, int]] = {
    137: (0, 76, 4),  # IQ2_K
    138: (0, 110, 2),  # IQ3_K
    139: (0, 144, 4),  # IQ4_K
    140: (0, 176, 4),  # IQ5_K
    141: (0, 212, 4),  # IQ6_K
    144: (4, 136, 4),  # IQ4_KS
    145: (2, 70, 2),  # IQ2_KS
    146: (4, 128, 4),  # IQ4_KSS
    152: (4, 168, 4),  # IQ5_KS
    153: (4, 68, 4),  # IQ2_KT
    154: (4, 100, 4),  # IQ3_KT
    155: (4, 128, 4),  # IQ4_KT
    156: (2, 102, 2),  # IQ3_KS
    157: (2, 86, 2),  # IQ2_KL
    158: (4, 56, 4),  # IQ1_KT
    # the Gyro trellis types: two blocks of 128 values, a half scale at the start of each
    162: (0, 52, 4),  # TQK6
    163: (0, 60, 4),  # TQK7
    164: (0, 68, 4),  # TQ2_T
    165: (0, 84, 4),  # TQP5
    166: (0, 100, 4),  # TQP6
    167: (0, 116, 4),  # TQP7
    # the scalar types: eight 26-byte blocks of 32 values, and a row of int8 values
    # behind 8 bytes of header (the kernel wants a row on the header's size)
    133: (0, 208, 2),  # Q6_0
    151: (8, 256, 8),  # Q8_KV
    # the FP4 types: eight 17-byte blocks of 32 values, and four 36-byte blocks of 64
    # values behind a float
    39: (0, 136, 4),  # MXFP4
    168: (4, 144, 4),  # NVFP4_KS
    # the row-group formats, as the rows the loader regroups (gguf_ik/rowgroups.py):
    # a half scale a row, then eight 6-byte blocks of 32 values
    219: (2, 48, 2),  # IQ1_S_R4
    229: (2, 56, 2),  # IQ1_M_R4 (7-byte blocks)
    399: (0, 258, 2),  # Q8_K_R8 (no row header: a half scale and 256 int8 a block)
    # the 16-row types, regrouped at load too: Q8_K_R16 (a float scale and 256
    # unsigned codes a block), IQ3_KS_R16 (IQ3_KS's blocks behind a float; a row of an
    # odd number of blocks is no multiple of 4 bytes, its scale is read by halves)
    397: (0, 260, 4),  # Q8_K_R16
    346: (4, 102, 2),  # IQ3_KS_R16
    # the ternary types: four blocks of 64 values behind the row scale (a half, a float)
    134: (2, 52, 2),  # IQ1_BN
    # and those with a half scale in front of every block of 64 or 128 values
    42: (0, 72, 4),  # Q2_0
    142: (0, 68, 4),  # PQ2_0
    135: (4, 64, 4),  # IQ2_BN
}
# ik_llama.cpp's nibble trellis types of the kernel: ggml type id -> code bytes a block
# of 128 values. Their packed rows are not a header and whole blocks: a float, one scale
# byte a block, two bytes, the padding to 4 bytes, the codes, then the 16 bytes of the
# row's exact columns the loader appends (gguf_ik/nt.py). A row starts on 4 bytes.
GGUF_MOE_VEC_NT_TYPES: Dict[int, int] = {
    171: 64,  # IQ4_NT
    172: 48,  # IQ3_NT
}
GGUF_MOE_VEC_NT_ALIGNMENT = 4
# The kernel's grid holds tokens * top_k <= 65535 routes (gguf_moe_vec.cuh).
GGUF_MOE_VEC_MAX_ROUTES = 65535


def gguf_moe_vec_nt_row_bytes(type: int, k: int) -> int:
    """Bytes of a served row of ``k`` values of a nibble trellis type."""
    blocks = k // 128
    return (
        (4 + blocks + 2 + 3) // 4 * 4 + blocks * GGUF_MOE_VEC_NT_TYPES[int(type)] + 16
    )


def gguf_moe_vec_columns(row_bytes: int, type: int) -> int:
    """The values of packed rows of ``row_bytes`` bytes of an ik type when they are
    whole steps of 256 values, which is what the vector and MMQ kernels take; 0 when
    they are not."""
    code = GGUF_MOE_VEC_NT_TYPES.get(int(type))
    if code is not None:
        # the header is the blocks plus 6 to 9 bytes
        blocks = (row_bytes - 22) // (code + 1)
        k = blocks * 128
        whole = blocks > 0 and blocks % 2 == 0
        return k if whole and gguf_moe_vec_nt_row_bytes(type, k) == row_bytes else 0
    meta, block, _ = GGUF_MOE_VEC_IK_TYPES[int(type)]
    if row_bytes > meta and (row_bytes - meta) % block == 0:
        return (row_bytes - meta) // block * 256
    return 0


def gguf_moe_vec_whole_rows(row_bytes: int, type: int) -> bool:
    """Whether packed rows of ``row_bytes`` bytes of an ik type are a row header and
    whole steps of 256 values, which is what the vector and MMQ kernels take. Rows of
    256-value blocks always are; a row of a type with blocks of 32, 64 or 128 values is
    any multiple of that wide, and a layer of a width off 256 stays on
    dequantise-and-multiply."""
    return gguf_moe_vec_columns(row_bytes, type) > 0


def gguf_moe_vec_rows_per_block() -> int:
    """Rows (warps) per CTA of the vector kernel: SGLANG_GGUF_MOE_VEC_ROWS_PER_BLOCK, 1..32."""
    rows = envs.SGLANG_GGUF_MOE_VEC_ROWS_PER_BLOCK.get()
    if not 1 <= rows <= 32:
        raise ValueError(
            f"SGLANG_GGUF_MOE_VEC_ROWS_PER_BLOCK must be 1..32 (1024 threads a CTA), got {rows}"
        )
    return rows


@cache_once
def _jit_gguf_moe_vec_module(
    dtype: torch.dtype, quant_type: int, rows_per_block: int | None = None
) -> Module:
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Unsupported GGUF input dtype: {dtype}")
    if (
        quant_type not in _GGML_VEC_TYPES
        and quant_type not in GGUF_MOE_VEC_IK_TYPES
        and quant_type not in GGUF_MOE_VEC_NT_TYPES
    ):
        raise ValueError(f"Unsupported GGUF vector quantization type: {quant_type}")
    args = make_cpp_args(dtype, quant_type)
    # Match the AOT common_ops SM90 fast-math build; its other build is precise.
    sm90 = current_arch().is_sm(9, 0)
    flags = ["--use_fast_math"] if sm90 else []
    if rows_per_block is None:
        rows_per_block = gguf_moe_vec_rows_per_block()
    # The grid is (rows / rows_per_block, 1, routes) CTAs of rows_per_block warps: the
    # same dot product per row, fewer CTAs for the routes that only write zeros.
    flags.append(f"-DGGML_CUDA_MMV_Y={int(rows_per_block)}")
    return load_jit(
        "gguf_moe_vec",
        *args,
        cuda_files=gguf_kernel_sources("vec", quant_type, "moe/gguf_moe_vec.cuh"),
        cuda_wrappers=[
            ("project", f"gguf_moe_a8_vec<{args}>"),
            ("quantize", f"gguf_moe_a8_vec_quantize<{args}>"),
        ],
        extra_cuda_cflags=flags,
    )


@debug_kernel_api
def gguf_moe_a8_vec(
    input: torch.Tensor,
    weight: torch.Tensor,
    topk_ids: torch.Tensor,
    top_k: int,
    type: int,
    row: int,
    tokens: int,
    rows_per_block: int | None = None,
    *,
    expert_range: Optional[Tuple[int, int]] = None,
    out: Optional[torch.Tensor] = None,
    quantized_input: Optional[torch.Tensor] = None,
    prequantized: bool = False,
) -> torch.Tensor:
    """Project packed GGUF experts, writing zero for every negative route.

    Inputs and uint8 packed weights [E, row, row_bytes] are contiguous; row_bytes
    is ggml_row_size (IQ4_KS and trellis rows carry a 4-byte header, IQ2_KS, IQ3_KS
    and IQ2_KL rows a 2-byte one). IDs are contiguous int32
    local expert indices or negative sentinels; their total size is tokens * top_k.
    The down projection retains the original route shape with top_k=1.
    Quantization, vector reduction and output rounding match the AOT operation.
    ``rows_per_block`` picks the build (rows of N per CTA); None follows
    SGLANG_GGUF_MOE_VEC_ROWS_PER_BLOCK. The output does not depend on it.

    One cold group of a layer of several types: ``expert_range`` (lo, hi) says that
    ``weight`` holds the experts lo .. hi - 1 of the ids (None: 0 .. E - 1); a route
    of another expert >= 0 is not written, a negative one is written zero. ``out``
    [tokens * top_k, row]: the rows are written there (not zero-filled: the caller
    owns the other rows). ``quantized_input`` int32 [tokens, padded K / 32 * 9]: the
    scratch of the Q8_1 rows of ``input``; with ``prequantized`` it already holds
    them (``gguf_moe_a8_vec_quantize``) and the call makes one launch.
    """
    if out is not None:
        output = out
    elif expert_range is None:
        # Every route is written, an inactive one as zeros.
        output = torch.empty(
            (tokens * top_k, row), dtype=input.dtype, device=input.device
        )
    else:
        output = torch.zeros(
            (tokens * top_k, row), dtype=input.dtype, device=input.device
        )
    padded = (input.shape[1] + 511) // 512 * 512
    if quantized_input is None:
        if prequantized:
            raise ValueError("prequantized needs the quantized_input it names")
        quantized_input = torch.empty(
            (tokens, padded // 32 * 9), dtype=torch.int32, device=input.device
        )
    lo, hi = (0, weight.shape[0]) if expert_range is None else expert_range
    _jit_gguf_moe_vec_module(input.dtype, int(type), rows_per_block).project(
        input,
        weight,
        topk_ids,
        output,
        quantized_input,
        top_k,
        row,
        tokens,
        int(bool(prequantized)),
        int(lo),
        int(hi),
    )
    return output


def gguf_moe_a8_vec_quantize(
    input: torch.Tensor, type: int, rows_per_block: int | None = None
) -> torch.Tensor:
    """int32 [tokens, padded K / 32 * 9]: the Q8_1 rows of ``input`` that
    ``gguf_moe_a8_vec`` (and the multi-route vector kernel) read, in one launch, for
    several projections of the same input (``prequantized``). The rows do not depend
    on ``type``: it only names the build that holds the launch."""
    padded = (input.shape[1] + 511) // 512 * 512
    quantized = torch.empty(
        (input.shape[0], padded // 32 * 9), dtype=torch.int32, device=input.device
    )
    _jit_gguf_moe_vec_module(input.dtype, int(type), rows_per_block).quantize(
        input, quantized
    )
    return quantized


# int32 zeros [tokens, 1] a (device, tokens): the routes of a dense matrix, which
# is the one expert every row of the input goes to. Kept: a captured CUDA graph
# reads them at replay. Decode-size batches only (the callers' row limits).
_DENSE_ROUTES: Dict[Tuple[torch.device, int], torch.Tensor] = {}
_DENSE_ROUTES_MAX_TOKENS = 4096


def _dense_routes(device: torch.device, tokens: int) -> torch.Tensor:
    # Inside a graph capture a new tensor's zero fill is only recorded, not run:
    # such routes stay the graph's own and are not kept for eager calls.
    if tokens > _DENSE_ROUTES_MAX_TOKENS or (
        (device, tokens) not in _DENSE_ROUTES
        and torch.cuda.is_current_stream_capturing()
    ):
        return torch.zeros((tokens, 1), dtype=torch.int32, device=device)
    key = (device, tokens)
    ids = _DENSE_ROUTES.get(key)
    if ids is None:
        ids = _DENSE_ROUTES[key] = torch.zeros(
            (tokens, 1), dtype=torch.int32, device=device
        )
    return ids


def gguf_a8_vec_matmul_serves(
    x: torch.Tensor, qweight: torch.Tensor, type: int
) -> bool:
    """Whether ``gguf_a8_vec_matmul`` takes this call: an ik type of the vector
    kernel, a 2-D input in a dtype the kernel is built for, and packed rows that
    are whole (row header + blocks of 256), contiguous and start on the address
    the type's dot product needs. A caller falls back to dequantise-and-multiply
    when it does not."""
    if int(type) in GGUF_MOE_VEC_NT_TYPES:
        alignment = GGUF_MOE_VEC_NT_ALIGNMENT
    elif int(type) in GGUF_MOE_VEC_IK_TYPES:
        alignment = GGUF_MOE_VEC_IK_TYPES[int(type)][2]
    else:
        return False
    if x.dim() != 2 or qweight.dim() != 2:
        return False
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    row_bytes = qweight.shape[1]
    return (
        qweight.dtype == torch.uint8
        and x.is_cuda
        and qweight.device == x.device
        and qweight.is_contiguous()
        and x.shape[1] > 0
        and x.shape[1] == gguf_moe_vec_columns(row_bytes, type)
        and row_bytes % alignment == 0
        and qweight.data_ptr() % alignment == 0
    )


# Rows of input one pass over the weights of the dense kernel can take: the kernel
# is built once a count up to this many (gemm/gguf_vec_rows.cuh).
GGUF_VEC_ROWS_MAX = 16
# A matrix of up to this many weights leaves the device partly idle with one warp a
# weight row: it takes a thread a run of values at every batch size (measured on
# Qwen3.8-27B, RTX PRO 6000 Blackwell, 21 types: the 48- to 2048-row projections of
# 5120 columns gain 0.2 to 0.5 ms a decode step on every type).
_VEC_ROWS_SMALL_WEIGHTS = 1 << 24
# With one row of input a larger matrix gains from that shape when its packed rows
# are long. The ik types: from half a byte a value up (the 4-bit types and above
# gain 0.1 to 0.5 ms a step, the lighter ones lose up to 0.5; 16 types measured).
# ggml's own types: Q4_0 and IQ4_XS gain, Q4_K is even, Q6_K and IQ4_NL lose; the
# types not measured keep one warp.
_VEC_ROWS_ONE_ROW_GGML_TYPES = frozenset({2, 23})
# The 2-bit types (Q2_0, PQ2_0, IQ2_BN) from three rows of input on a matrix of up to
# 8192 rows: at eight weight rows a CTA it has fewer CTAs than the device holds. (warps a
# weight row, weight rows a CTA); RTX PRO 6000 Blackwell, 4 rows on 5120 x 17408: PQ2_0
# 26.9 against 31.0 us with one warp, IQ2_BN 29.3 against 35.8; on 2048 x 5120 Q2_0 6.8
# against 7.1 us with a thread a run of values.
_VEC_ROWS_FEW_ROWS_SHAPE = {42: (2, 4), 142: (2, 4), 135: (4, 2)}


def gguf_vec_rows_per_pass() -> int:
    """Rows of input a dense matrix's vector kernel takes in one pass over the packed
    weights: SGLANG_GGUF_VEC_ROWS_PER_PASS, 1..16; 0 runs the MoE vector kernel with
    every row its own route, one pass a row."""
    rows = envs.SGLANG_GGUF_VEC_ROWS_PER_PASS.get()
    if not 0 <= rows <= GGUF_VEC_ROWS_MAX:
        raise ValueError(
            f"SGLANG_GGUF_VEC_ROWS_PER_PASS must be 0..{GGUF_VEC_ROWS_MAX}, got {rows}"
        )
    return rows


def gguf_vec_rows_shape(
    tokens: int, rows: int, columns: int, row_bytes: int, type: int
) -> Tuple[int, int]:
    """(warps a weight row, weight rows a CTA) of a dense call of ``tokens`` rows of
    input on a matrix of ``rows`` x ``columns`` weights in packed rows of
    ``row_bytes`` bytes. SGLANG_GGUF_VEC_ROW_WARPS names the warps (1 = the MoE
    vector kernel's sums at every batch size); at 0, the default, a small matrix at
    every batch size, and one row of input on a matrix of long packed rows (an ik
    type of at least half a byte a value, Q4_0, IQ4_XS), take as many warps as give
    every thread one step (0: the launcher counts them, at most 8), one weight row a
    CTA; the 2-bit types a shape of their own on a matrix of few rows; every other call
    one warp a weight row, eight rows a CTA."""
    warps = envs.SGLANG_GGUF_VEC_ROW_WARPS.get()
    if not 0 <= warps <= 8:
        raise ValueError(f"SGLANG_GGUF_VEC_ROW_WARPS must be 0..8, got {warps}")
    if warps == 0:
        few_rows = _VEC_ROWS_FEW_ROWS_SHAPE.get(int(type))
        if few_rows is not None and tokens >= 3 and 1024 < rows <= 8192:
            return few_rows
        if rows * columns <= _VEC_ROWS_SMALL_WEIGHTS:
            return 0, 1
        if tokens == 1 and (
            2 * row_bytes >= columns
            if int(type) in GGUF_MOE_VEC_IK_TYPES or int(type) in GGUF_MOE_VEC_NT_TYPES
            else int(type) in _VEC_ROWS_ONE_ROW_GGML_TYPES
        ):
            return 0, 1
        return 1, 8
    return warps, 8 if warps == 1 else 1


@cache_once
def _jit_gguf_vec_rows_module(dtype: torch.dtype, quant_type: int) -> Module:
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"Unsupported GGUF input dtype: {dtype}")
    if (
        quant_type not in _GGML_VEC_TYPES
        and quant_type not in GGUF_MOE_VEC_IK_TYPES
        and quant_type not in GGUF_MOE_VEC_NT_TYPES
    ):
        raise ValueError(f"Unsupported GGUF vector quantization type: {quant_type}")
    args = make_cpp_args(dtype, quant_type)
    # the flags of the MoE vector kernel: with one warp a row the sums are the same
    flags = ["--use_fast_math"] if current_arch().is_sm(9, 0) else []
    flags.append(f"-DGGUF_VEC_ROWS_MAX={GGUF_VEC_ROWS_MAX}")
    return load_jit(
        "gguf_vec_rows",
        *args,
        cuda_files=gguf_kernel_sources(
            "vec_rows", quant_type, "gemm/gguf_vec_rows.cuh"
        ),
        cuda_wrappers=[("run", f"gguf_vec_rows<{args}>")],
        extra_cuda_cflags=flags,
    )


def gguf_vec_rows_prepare(dtype: torch.dtype, types) -> None:
    """Build (or load from the JIT cache) the dense vector kernel of ``types`` for
    ``dtype``, before any forward or graph capture: ``gguf_vec_rows_matmul`` then
    compiles nothing at a layer's first decode-size batch. Nothing with
    SGLANG_GGUF_VEC_ROWS_PER_PASS=0 (the MoE vector kernel takes those batches), nor
    for a dtype or a type the kernel is not built for."""
    if gguf_vec_rows_per_pass() == 0:
        return
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return
    served = (
        _GGML_VEC_TYPES
        | frozenset(GGUF_MOE_VEC_IK_TYPES)
        | frozenset(GGUF_MOE_VEC_NT_TYPES)
    )
    parallel_compile(
        [
            (lambda t=t: _jit_gguf_vec_rows_module(dtype, t))
            for t in sorted({int(t) for t in types} & served)
        ]
    )


@debug_kernel_api
def gguf_vec_rows_matmul(
    x: torch.Tensor,
    qweight: torch.Tensor,
    type: int,
    rows_per_pass: int | None = None,
    rows_per_block: int | None = None,
    warps_per_row: int | None = None,
) -> torch.Tensor:
    """``x @ W.T`` for one packed matrix ``qweight`` uint8 [rows, row_bytes] of a
    ggml or ik type of the vector kernels, with one pass over the packed weights
    for every ``rows_per_pass`` rows of ``x`` (None: SGLANG_GGUF_VEC_ROWS_PER_PASS,
    which must not be 0). [tokens, rows] in ``x``'s dtype; ``x`` and ``qweight``
    are contiguous. ``warps_per_row`` and ``rows_per_block`` name the launch shape
    (None: ``gguf_vec_rows_shape``). With one warp a weight row a row's result is
    the one ``gguf_moe_a8_vec`` writes for it, whatever the rows a pass and a CTA;
    more warps a row (0: as many as give every thread one step) add the same
    products in another order, in passes of at most 8 rows. A CTA holds at most 8
    warps."""
    tokens, rows = x.shape[0], qweight.shape[0]
    if rows_per_pass is None:
        rows_per_pass = gguf_vec_rows_per_pass()
    if warps_per_row is None:
        warps_per_row, shape_block = gguf_vec_rows_shape(
            tokens, rows, x.shape[1], qweight.shape[1], type
        )
    else:
        shape_block = 8 if warps_per_row == 1 else 1
    if rows_per_block is None:
        rows_per_block = shape_block
    output = torch.empty((tokens, rows), dtype=x.dtype, device=x.device)
    padded = (x.shape[1] + 511) // 512 * 512
    quantized_input = torch.empty(
        (tokens, padded // 32 * 9), dtype=torch.int32, device=x.device
    )
    _jit_gguf_vec_rows_module(x.dtype, int(type)).run(
        x,
        qweight,
        output,
        quantized_input,
        rows_per_pass,
        warps_per_row,
        rows_per_block,
    )
    return output


# ggml's own types of the vector kernels: id -> (values a block, bytes a block, the
# address a packed row starts on). A packed row is whole blocks, no header; a block
# with a half2 (d, m) pair is read 4 bytes at a time there, and so are the codes of
# IQ4_XS and IQ1_M (their dot products load them as 32-bit words), the others 2.
GGUF_VEC_GGML_TYPES: Dict[int, Tuple[int, int, int]] = {
    2: (32, 18, 2),  # Q4_0
    3: (32, 20, 4),  # Q4_1
    6: (32, 22, 2),  # Q5_0
    7: (32, 24, 4),  # Q5_1
    8: (32, 34, 2),  # Q8_0
    10: (256, 84, 4),  # Q2_K
    11: (256, 110, 2),  # Q3_K
    12: (256, 144, 4),  # Q4_K
    13: (256, 176, 4),  # Q5_K
    14: (256, 210, 2),  # Q6_K
    16: (256, 66, 2),  # IQ2_XXS
    17: (256, 74, 2),  # IQ2_XS
    18: (256, 98, 2),  # IQ3_XXS
    19: (256, 50, 2),  # IQ1_S
    20: (32, 18, 2),  # IQ4_NL
    21: (256, 110, 2),  # IQ3_S
    22: (256, 82, 2),  # IQ2_S
    23: (256, 136, 4),  # IQ4_XS
    29: (256, 56, 4),  # IQ1_M
}


def gguf_vec_rows_serves(x: torch.Tensor, qweight: torch.Tensor, type: int) -> bool:
    """Whether ``gguf_vec_rows_matmul`` takes this call of a ggml type: the kernel on
    (SGLANG_GGUF_VEC_ROWS_PER_PASS above 0), a 2-D contiguous input in a dtype the
    kernel is built for and contiguous packed rows of whole blocks on the address the
    type's blocks need. A caller keeps its other vector path when it does not. (The
    ik types ask ``gguf_a8_vec_matmul_serves``.)"""
    layout = GGUF_VEC_GGML_TYPES.get(int(type))
    if layout is None or x.dim() != 2 or qweight.dim() != 2:
        return False
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    values, block, alignment = layout
    row_bytes = qweight.shape[1]
    return (
        qweight.dtype == torch.uint8
        and x.is_cuda
        and qweight.device == x.device
        and x.is_contiguous()
        and qweight.is_contiguous()
        and qweight.shape[0] > 0
        and row_bytes % block == 0
        and x.shape[1] == row_bytes // block * values
        and row_bytes % alignment == 0
        and qweight.data_ptr() % alignment == 0
        and gguf_vec_rows_per_pass() > 0
    )


@debug_kernel_api
def gguf_a8_vec_matmul(
    x: torch.Tensor,
    qweight: torch.Tensor,
    type: int,
    rows_per_block: int | None = None,
) -> torch.Tensor:
    """``x @ W.T`` for one packed matrix ``qweight`` uint8 [rows, row_bytes] of an
    ik type, multiplied straight from the packed bytes: the dense vector kernel
    (``gguf_vec_rows_matmul``), or with SGLANG_GGUF_VEC_ROWS_PER_PASS=0 the MoE vector
    kernel with the matrix as the single expert of every input row. [tokens, rows] in
    ``x``'s dtype; the activations are rounded to Q8_1 as in ``gguf_moe_a8_vec``. The
    caller checks ``gguf_a8_vec_matmul_serves`` first."""
    tokens, rows = x.shape[0], qweight.shape[0]
    if tokens == 0 or rows == 0:
        return x.new_empty((tokens, rows))
    if not x.is_contiguous():
        x = x.contiguous()
    if gguf_vec_rows_per_pass() > 0:
        return gguf_vec_rows_matmul(x, qweight, type)
    module = _jit_gguf_moe_vec_module(x.dtype, int(type), rows_per_block)
    weight = qweight.unsqueeze(0)
    padded = (x.shape[1] + 511) // 512 * 512
    # every element is written: no route is negative
    output = torch.empty((tokens, rows), dtype=x.dtype, device=x.device)
    for start in range(0, tokens, GGUF_MOE_VEC_MAX_ROUTES):
        n = min(GGUF_MOE_VEC_MAX_ROUTES, tokens - start)
        whole = n == tokens
        quantized_input = torch.empty(
            (n, padded // 32 * 9), dtype=torch.int32, device=x.device
        )
        module.project(
            x if whole else x[start : start + n],
            weight,
            _dense_routes(x.device, n),
            output if whole else output[start : start + n],
            quantized_input,
            1,
            rows,
            n,
            0,
            0,
            1,
        )
    return output
