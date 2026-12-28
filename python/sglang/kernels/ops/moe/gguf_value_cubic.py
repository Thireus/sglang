"""The GGUF types whose kernels compute the int8 value of a code.

IQ5_K, IQ5_KS and IQ6_K have tables of 64 and 128 int8 values. The kernels ported
from ik_llama.cpp look a value up with a byte load from global memory; the headers
listed here compute the same values from the codes instead
(``sgl_kernel/quantization/gguf/iqk_value_cubic.cuh``), bit for bit.

The headers replace the unpack of these three types only, and only the modules built
for one of them list them as a source: the sources, and so the cached builds, of every
other type are what they were.
"""

from __future__ import annotations

from typing import List

from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH

GGUF_VALUE_CUBIC_TYPES = frozenset({140, 141, 152})  # IQ5_K, IQ6_K, IQ5_KS

_HEADERS = KERNEL_PATH / "include" / "sgl_kernel" / "quantization"
_MMQ_HEADER = _HEADERS / "gguf_mma" / "mmq_value_cubic.cuh"
_VEC_HEADER = _HEADERS / "gguf" / "moe_vec_value_cubic.cuh"


def gguf_mmq_sources(quant_type: int, source: str) -> List[str]:
    """``load_jit``'s ``cuda_files`` of an MMQ module of ``quant_type``: its host entry
    ``source``, behind the type's tile loader where that is not mmq_id.cuh's own."""
    if int(quant_type) in GGUF_VALUE_CUBIC_TYPES:
        return [str(_MMQ_HEADER), source]
    return [source]


def gguf_vec_sources(quant_type: int, source: str) -> List[str]:
    """The same for a module of the vector kernels: the type's dot product in front."""
    if int(quant_type) in GGUF_VALUE_CUBIC_TYPES:
        return [str(_VEC_HEADER), source]
    return [source]
