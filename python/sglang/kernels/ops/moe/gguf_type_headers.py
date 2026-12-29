"""The CUDA sources of the GGUF kernels for types whose code sits in headers of its own.

Every GGUF kernel is one template over the types; what differs between types it reads
from three tables of the device code: ``MoeVecFormat`` (gguf/moe_vec_types.cuh: the
single-route and multi-route vector kernels), ``VecRowsFormat`` (gguf/vec_rows.cuh: the
dense vector kernel) and ``MmqTraits`` (gguf_mma/mmq_id.cuh and mmq_classic.cuh: every
int8 tensor-core kernel, dense and MoE). A type can also have its rows of the tables in
a header of its own, named after its family. That header is compiled behind the kernel's
source in the modules of the family's types only, so the modules of the other types, and
their cache keys, do not depend on it.
"""

from __future__ import annotations

from typing import Dict, List

from sglang.kernels.ops.moe.gguf_value_cubic import (
    GGUF_VALUE_CUBIC_TYPES,
    gguf_mmq_sources,
    gguf_vec_sources,
)

# ggml type id -> family: the rows of its types are in gguf/moe_vec_types_<family>.cuh,
# gguf/vec_rows_<family>.cuh and gguf_mma/mmq_<family>.cuh.
GGUF_TYPE_FAMILIES: Dict[int, str] = {
    # r16: the types ik_llama.cpp stores sixteen rows together
    346: "r16",  # IQ3_KS_R16
    397: "r16",  # Q8_K_R16
    # q2: the 2-bit and ternary types
    42: "q2",  # Q2_0
    142: "q2",  # PQ2_0
    # tq: the trellis types over a codebook of points
    162: "tq",  # TQK6
    163: "tq",  # TQK7
    164: "tq",  # TQ2_T
    165: "tq",  # TQP5
    166: "tq",  # TQP6
    167: "tq",  # TQP7
    # fp: the 4-bit and 8-bit float types
    39: "fp",  # MXFP4
    168: "fp",  # NVFP4_KS
}

# family -> the sources whose kernels it replaces by its own, behind the same host entry
# and with the same bits: the trellis types keep their codebook in shared memory.
_FAMILY_SOURCES: Dict[str, Dict[str, str]] = {
    "tq": {
        "moe/gguf_moe_vec_multi_gen.cuh": "moe/gguf_moe_vec_multi_tq.cuh",
        "moe/gguf_moe_mmq_staged.cuh": "moe/gguf_moe_mmq_staged_tq.cuh",
        "moe/gguf_moe_mmq_staged_run.cuh": "moe/gguf_moe_mmq_staged_run_tq.cuh",
        "gemm/gguf_mmq_dense.cuh": "gemm/gguf_mmq_dense_tq.cuh",
    },
}

_TABLE_HEADERS: Dict[str, str] = {
    "vec": "gguf/moe_vec_types_{}.cuh",
    "vec_rows": "gguf/vec_rows_{}.cuh",
    "mmq": "gguf_mma/mmq_{}.cuh",
}


# IQ3_KS_R16: a float row header in front of blocks of 2 mod 4 bytes, so a row starts on
# an even address only. The host entries of the vector kernels want rows on the bytes of
# the header; this type's modules take them on the address its dot product reads from.
GGUF_EVEN_ROW_TYPES = frozenset({346})
_EVEN_ROW_SOURCES: Dict[str, str] = {
    "moe/gguf_moe_vec.cuh": "moe/gguf_moe_vec_even.cuh",
    "moe/gguf_moe_vec_multi_gen.cuh": "moe/gguf_moe_vec_multi_gen_even.cuh",
    "gemm/gguf_vec_rows.cuh": "gemm/gguf_vec_rows_even.cuh",
}


def gguf_kernel_sources(table: str, quant_type: int, source: str) -> List[str]:
    """``cuda_files`` of a GGUF kernel module for one type: ``source``, then the header
    with the type's row of ``table`` ("vec", "vec_rows" or "mmq") when it has one of
    its own (paths relative to ``jit/csrc``, as ``load_jit`` takes them)."""
    if int(quant_type) in GGUF_VALUE_CUBIC_TYPES:
        # their dot product replaces the table's by its name: in front of the source
        value_sources = gguf_mmq_sources if table == "mmq" else gguf_vec_sources
        return value_sources(quant_type, source)
    header = _TABLE_HEADERS[table]
    family = GGUF_TYPE_FAMILIES.get(int(quant_type))
    source = _FAMILY_SOURCES.get(family, {}).get(source, source)
    if family is None:
        return [source]
    if int(quant_type) in GGUF_EVEN_ROW_TYPES:
        source = _EVEN_ROW_SOURCES.get(source, source)
    return [source, "../include/sgl_kernel/quantization/" + header.format(family)]
