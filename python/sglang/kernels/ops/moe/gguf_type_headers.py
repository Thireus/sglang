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

# ggml type id -> family: the rows of its types are in gguf/moe_vec_types_<family>.cuh,
# gguf/vec_rows_<family>.cuh and gguf_mma/mmq_<family>.cuh.
GGUF_TYPE_FAMILIES: Dict[int, str] = {
    # r16: the types ik_llama.cpp stores sixteen rows together
    # q2: the 2-bit and ternary types
    # tq: the trellis types over a codebook of points
    162: "tq",  # TQK6
    163: "tq",  # TQK7
    164: "tq",  # TQ2_T
    165: "tq",  # TQP5
    166: "tq",  # TQP6
    167: "tq",  # TQP7
    # fp: the 4-bit and 8-bit float types
}

# family -> the sources whose kernels it replaces by its own, behind the same host entry
# and with the same bits: the trellis types keep their codebook in shared memory.
_FAMILY_SOURCES: Dict[str, Dict[str, str]] = {
    "tq": {
        "moe/gguf_moe_vec_multi_gen.cuh": "moe/gguf_moe_vec_multi_tq.cuh",
        "moe/gguf_moe_mmq_staged.cuh": "moe/gguf_moe_mmq_staged_tq.cuh",
        "gemm/gguf_mmq_dense.cuh": "gemm/gguf_mmq_dense_tq.cuh",
    },
}

_TABLE_HEADERS: Dict[str, str] = {
    "vec": "gguf/moe_vec_types_{}.cuh",
    "vec_rows": "gguf/vec_rows_{}.cuh",
    "mmq": "gguf_mma/mmq_{}.cuh",
}


def gguf_kernel_sources(table: str, quant_type: int, source: str) -> List[str]:
    """``cuda_files`` of a GGUF kernel module for one type: ``source``, then the header
    with the type's row of ``table`` ("vec", "vec_rows" or "mmq") when it has one of
    its own (paths relative to ``jit/csrc``, as ``load_jit`` takes them)."""
    header = _TABLE_HEADERS[table]
    family = GGUF_TYPE_FAMILIES.get(int(quant_type))
    source = _FAMILY_SOURCES.get(family, {}).get(source, source)
    if family is None:
        return [source]
    return [source, "../include/sgl_kernel/quantization/" + header.format(family)]
