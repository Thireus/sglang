"""Dequantise packed ggml / ik_llama.cpp rows on the GPU, and multiply with the result.

For the quant types that have no matmul kernel of their own in SGLang, and for ggml's
classic types where a dense layer dequantises past its batched kernel's rows. The packed
rows stay resident; ``gguf_dequantize`` turns them into dense weights (fp32, fp16
or bf16) whose fp32 value is bit-identical to ik_llama.cpp's CPU dequantisation,
rounded once to a 16-bit dtype. ``gguf_dequantize_matmul`` is ``x @ W.T`` through
a scratch buffer that is reused by every call, so serving such a type costs the
packed bytes plus one bounded scratch buffer, not a dense copy of the model.

A row is ``row header + K / block * block bytes`` long (ggml_row_size). Three
types are stored by ik_llama.cpp as interleaved groups of 4 or 8 rows
(IQ1_S_R4, IQ1_M_R4, Q8_K_R8); the kernels read them regrouped into one row
after the other, which is what the GGUF loader hands over
(``sglang.srt.model_loader.gguf_ik.rowgroups``). The nibble trellis types
IQ4_NT and IQ3_NT keep the scale byte of every block in the row header, and the
loader appends their exact columns to each row (``gguf_ik.nt``): such a row is
``NT_ROW`` below.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Iterable, List, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    load_jit,
    make_cpp_args,
    parallel_compile,
)
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# ggml type id -> (name, values a block, bytes a block, row header bytes): the
# types jit/csrc/gemm/gguf_dequantize.cuh has a Format for.
GGUF_DEQUANTIZE_TYPES: Dict[int, Tuple[str, int, int, int]] = {
    42: ("Q2_0", 64, 18, 0),
    142: ("PQ2_0", 128, 34, 0),
    346: ("IQ3_KS_R16", 32, 13, 4),
    397: ("Q8_K_R16", 256, 260, 0),
    133: ("Q6_0", 32, 26, 0),
    134: ("IQ1_BN", 64, 13, 2),
    135: ("IQ2_BN", 64, 16, 4),
    137: ("IQ2_K", 256, 76, 0),
    138: ("IQ3_K", 256, 110, 0),
    139: ("IQ4_K", 256, 144, 0),
    140: ("IQ5_K", 256, 176, 0),
    141: ("IQ6_K", 256, 212, 0),
    144: ("IQ4_KS", 256, 136, 4),
    145: ("IQ2_KS", 256, 70, 2),
    146: ("IQ4_KSS", 256, 128, 4),
    151: ("Q8_KV", 32, 32, 8),
    152: ("IQ5_KS", 256, 168, 4),
    153: ("IQ2_KT", 256, 68, 4),
    154: ("IQ3_KT", 256, 100, 4),
    155: ("IQ4_KT", 256, 128, 4),
    156: ("IQ3_KS", 256, 102, 2),
    157: ("IQ2_KL", 256, 86, 2),
    162: ("TQK6", 128, 26, 0),
    163: ("TQK7", 128, 30, 0),
    164: ("TQ2_T", 128, 34, 0),
    165: ("TQP5", 128, 42, 0),
    166: ("TQP6", 128, 50, 0),
    167: ("TQP7", 128, 58, 0),
    158: ("IQ1_KT", 256, 56, 4),
    39: ("MXFP4", 32, 17, 0),
    168: ("NVFP4_KS", 64, 36, 4),
    169: ("F8_E4M3_KS", 1, 1, 16),
    170: ("F8_E4M3_B128", 128, 132, 0),
    171: ("IQ4_NT", 128, 65, 4),
    172: ("IQ3_NT", 128, 49, 4),
    219: ("IQ1_S_R4", 32, 6, 2),
    229: ("IQ1_M_R4", 32, 7, 2),
    399: ("Q8_K_R8", 256, 258, 0),
}

# ggml's classic types, which have matmul kernels of their own: a dense layer of one of them
# past its rows on the batched MMQ kernel dequantises its matrix into the shared scratch below
# (sglang.srt.layers.quantization.gguf). Their formats (dequant/classic.cuh) give the bits of
# the prebuilt dequantiser (sgl_kernel ggml_dequantize). Not in GGUF_DEQUANTIZE_TYPES: the
# loader's dequantise-only types.
GGUF_DEQUANTIZE_CLASSIC_TYPES: Dict[int, Tuple[str, int, int, int]] = {
    2: ("Q4_0", 32, 18, 0),
    3: ("Q4_1", 32, 20, 0),
    6: ("Q5_0", 32, 22, 0),
    7: ("Q5_1", 32, 24, 0),
    8: ("Q8_0", 32, 34, 0),
    10: ("Q2_K", 256, 84, 0),
    11: ("Q3_K", 256, 110, 0),
    12: ("Q4_K", 256, 144, 0),
    13: ("Q5_K", 256, 176, 0),
    14: ("Q6_K", 256, 210, 0),
    16: ("IQ2_XXS", 256, 66, 0),
    17: ("IQ2_XS", 256, 74, 0),
    18: ("IQ3_XXS", 256, 98, 0),
    19: ("IQ1_S", 256, 50, 0),
    20: ("IQ4_NL", 32, 18, 0),
    21: ("IQ3_S", 256, 110, 0),
    22: ("IQ2_S", 256, 82, 0),
    23: ("IQ4_XS", 256, 136, 0),
    29: ("IQ1_M", 256, 56, 0),
}

_DTYPES = (torch.float32, torch.float16, torch.bfloat16)

# The nibble trellis types (jit/include/.../dequant/nt.cuh): a row of K values is the
# float scale, K / 128 block scale bytes, two bytes and the padding to 4, the codes
# (code bytes a block below), then the 16 bytes of exact columns the loader appends.
NT_ROW: Dict[int, int] = {171: 64, 172: 48}
NT_EXACT_BYTES = 16
# IQ3_KS_R16 as the loader serves it (gguf_ik.rowgroups): a float row scale, then the
# blocks of 256 values of IQ3_KS (102 bytes), not the table's blocks of 32 (ik's type
# traits round its 204 bytes for 16 rows x 32 values up to 13 bytes a row).
R16_IQ3_KS = 346


def _iq3_ks_r16_columns(row_bytes: int) -> int:
    blocks, rest = divmod(row_bytes - 4, 102)
    if blocks <= 0 or rest:
        raise ValueError(
            f"IQ3_KS_R16: a row of {row_bytes} bytes is not a float row scale plus "
            f"whole blocks of 256 values in 102 bytes"
        )
    return blocks * 256


def gguf_dequantize_nt_row_bytes(quant_type: int, k: int) -> int:
    """Bytes of a served row of ``k`` values of IQ4_NT / IQ3_NT."""
    nb = k // 128
    return (4 + nb + 2 + 3) // 4 * 4 + nb * NT_ROW[int(quant_type)] + NT_EXACT_BYTES


def gguf_dequantize_columns(quant_type: int, row_bytes: int) -> int:
    """Values in a row of ``row_bytes`` packed bytes of ``quant_type``."""
    if int(quant_type) == R16_IQ3_KS:
        return _iq3_ks_r16_columns(row_bytes)
    fmt = GGUF_DEQUANTIZE_TYPES.get(
        int(quant_type)
    ) or GGUF_DEQUANTIZE_CLASSIC_TYPES.get(int(quant_type))
    if fmt is None:
        raise ValueError(f"No GPU dequantise kernel for ggml type id {int(quant_type)}")
    name, block, block_bytes, meta = fmt
    if int(quant_type) in NT_ROW:
        nb = max(1, (row_bytes - 6 - NT_EXACT_BYTES) // block_bytes)
        for b in range(max(1, nb - 2), nb + 3):
            if gguf_dequantize_nt_row_bytes(quant_type, b * block) == row_bytes:
                return b * block
        raise ValueError(
            f"{name}: a row of {row_bytes} bytes is not a row of {name} with its "
            f"{NT_EXACT_BYTES} bytes of exact columns"
        )
    blocks, rest = divmod(row_bytes - meta, block_bytes)
    if int(quant_type) == 169 and blocks % 8:
        # F8_E4M3_KS has no block: its kernel format decodes units of 8 values
        raise ValueError(f"{name}: a row of {blocks} values is not a multiple of 8")
    if blocks <= 0 or rest:
        raise ValueError(
            f"{name}: a row of {row_bytes} bytes is not a {meta}-byte row header "
            f"plus whole blocks of {block_bytes} bytes"
        )
    return blocks * block


@cache_once
def _jit_gguf_dequantize_module(dtype: torch.dtype, quant_type: int) -> Module:
    if dtype not in _DTYPES:
        raise ValueError(f"Unsupported GGUF dequantise output dtype: {dtype}")
    args = make_cpp_args(dtype, quant_type)
    if quant_type in GGUF_DEQUANTIZE_TYPES:
        name = "gguf_dequantize"
    elif quant_type in GGUF_DEQUANTIZE_CLASSIC_TYPES:
        name = "gguf_dequantize_classic"
    else:
        raise ValueError(f"No GPU dequantise kernel for ggml type id {quant_type}")
    return load_jit(
        name,
        *args,
        cuda_files=[f"gemm/{name}.cuh"],
        cuda_wrappers=[("run", f"{name}<{args}>")],
    )


def gguf_dequantize_warmup(dtype: torch.dtype, quant_types: Iterable[int]) -> None:
    """Build (or load from the JIT cache) the kernels of ``quant_types`` for ``dtype``.

    A model loader calls it once the types of a layer are known, so that no
    kernel is compiled inside the first forward or a CUDA graph capture.
    """
    types = sorted({int(t) for t in quant_types})
    parallel_compile(
        [(lambda t=t: _jit_gguf_dequantize_module(dtype, t)) for t in types]
    )


@debug_kernel_api
def gguf_dequantize(
    qweight: torch.Tensor,
    quant_type: int,
    dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Packed rows uint8 [rows, row_bytes] -> dense [rows, K] in ``dtype``.

    ``out`` (contiguous, [rows, K], ``dtype``) is written in full when given;
    otherwise a new tensor is returned.
    """
    quant_type = int(quant_type)
    k = gguf_dequantize_columns(quant_type, qweight.shape[-1])
    if qweight.dim() != 2 or qweight.dtype != torch.uint8:
        raise ValueError(
            f"GGUF dequantise expects uint8 [rows, row_bytes], got "
            f"{qweight.dtype} {tuple(qweight.shape)}"
        )
    if not qweight.is_contiguous():
        qweight = qweight.contiguous()
    if out is None:
        out = torch.empty((qweight.shape[0], k), dtype=dtype, device=qweight.device)
    elif out.dtype != dtype:
        raise ValueError(f"GGUF dequantise: out is {out.dtype}, asked for {dtype}")
    _jit_gguf_dequantize_module(dtype, quant_type).run(qweight, out)
    return out


# One scratch buffer a (device, dtype), shared by every dequantise-and-multiply
# call of the process. A buffer that is outgrown after a call has written into it
# is kept, never freed: a CUDA graph captured while it was current still writes
# into it at replay. One outgrown before any call (a loader sizing it layer by
# layer) is freed.
_SCRATCH: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}
_RETIRED: List[torch.Tensor] = []
_USED: set = set()


def gguf_dequantize_scratch_values(rows: int, columns: int, dtype: torch.dtype) -> int:
    """Values of scratch a [rows, columns] matrix needs: whole rows, at most
    SGLANG_GGUF_DEQUANT_SCRATCH_MB of them (one row at least)."""
    cap = max(1, envs.SGLANG_GGUF_DEQUANT_SCRATCH_MB.get()) << 20
    per_row = columns * dtype.itemsize
    return max(1, min(rows, cap // per_row)) * columns


def gguf_dequantize_reserve(
    device: torch.device, dtype: torch.dtype, rows: int, columns: int
) -> int:
    """Make the scratch buffer of (device, dtype) large enough for a
    [rows, columns] matrix and return its size in bytes.

    Loaders call it for every tensor they will serve this way, before the first
    forward, so that the buffer has its final size before any CUDA graph is
    captured.
    """
    device = torch.device(device)
    need = gguf_dequantize_scratch_values(rows, columns, dtype)
    key = (device, dtype)
    buf = _SCRATCH.get(key)
    if buf is None or buf.numel() < need:
        if buf is not None and key in _USED:
            _RETIRED.append(buf)
        _USED.discard(key)
        buf = torch.empty(need, dtype=dtype, device=device)
        _SCRATCH[key] = buf
    return buf.numel() * dtype.itemsize


def gguf_dequantize_scratch_holds(
    device: torch.device, dtype: torch.dtype, values: int
) -> bool:
    """Whether the scratch buffer of (device, dtype) already holds ``values`` values: a
    caller that must not allocate (a dense layer of a classic type, whose batched kernel
    takes any batch) dequantises into it only then."""
    buf = _SCRATCH.get((torch.device(device), dtype))
    return buf is not None and buf.numel() >= values


def gguf_dequantize_scratch_bytes() -> int:
    """Bytes the scratch buffers of this process hold (retired ones included)."""
    return sum(b.numel() * b.dtype.itemsize for b in list(_SCRATCH.values()) + _RETIRED)


def gguf_dequantize_matmul(
    x: torch.Tensor, qweight: torch.Tensor, quant_type: int
) -> torch.Tensor:
    """``x @ W.T`` for packed rows ``qweight`` [rows, row_bytes] of ``quant_type``.

    ``W`` is dequantised into the shared scratch buffer in ``x.dtype`` and
    multiplied dense. A matrix larger than the scratch cap is done in runs of
    rows, each multiplied before the next overwrites the buffer; the runs
    depend on the matrix and the cap only, never on what the buffer held
    before. Not reentrant: one forward thread a device, as the engine runs.
    """
    quant_type = int(quant_type)
    rows = qweight.shape[0]
    k = gguf_dequantize_columns(quant_type, qweight.shape[-1])
    dtype = x.dtype
    if rows == 0:
        return x.new_empty((*x.shape[:-1], 0))
    gguf_dequantize_reserve(qweight.device, dtype, rows, k)
    buf = _SCRATCH[(qweight.device, dtype)]
    _USED.add((qweight.device, dtype))
    step = gguf_dequantize_scratch_values(rows, k, dtype) // k
    if step >= rows:
        w = gguf_dequantize(
            qweight, quant_type, dtype, out=buf[: rows * k].view(rows, k)
        )
        return x @ w.T
    parts = []
    for r0 in range(0, rows, step):
        n = min(step, rows - r0)
        w = gguf_dequantize(
            qweight[r0 : r0 + n], quant_type, dtype, out=buf[: n * k].view(n, k)
        )
        parts.append(x @ w.T)
    return torch.cat(parts, dim=-1)
