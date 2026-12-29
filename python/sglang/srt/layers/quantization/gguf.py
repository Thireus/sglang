# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from: https://github.com/vllm-project/vllm/blob/ab3e80042eac24dd362408e6d63ad98768046359/vllm/model_executor/layers/quantization/gguf.py
from __future__ import annotations

import functools
import logging
import math
import warnings
from functools import partial
from typing import TYPE_CHECKING, Any, List, Optional, Tuple

import gguf
import torch
from gguf import GGMLQuantizationType as WeightType
from torch.nn.parameter import Parameter, UninitializedParameter

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
    NPUUnquantMoEMethod,
)
from sglang.srt.hardware_backend.npu.utils import npu_format_cast
from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.moe.moe_runner import MoeRunner, MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)
from sglang.srt.layers.moe.utils import MoeRunnerBackend, get_moe_runner_backend
from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    LinearMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.unquant import (
    UnquantizedEmbeddingMethod,
    UnquantizedLinearMethod,
)
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.utils import get_device_capability, is_cuda, is_hip, is_musa, is_npu

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_musa = is_musa()
_is_npu = is_npu()
_musa_apply_gguf_moe_weights = None

if _is_cuda:
    from sgl_kernel import moe_sum
    from sgl_kernel.quantization import (
        ggml_dequantize,
        ggml_moe_a8,
        ggml_mul_mat_a8,
        ggml_mul_mat_vec_a8,
    )

    from sglang.kernels.ops.activation.activation import (
        activation_module,
        gelu_and_mul,
        silu_and_mul,
    )
    from sglang.kernels.ops.moe.gguf_moe_cold_sum import (
        _jit_gguf_moe_cold_sum_module,
        gguf_moe_cold_sum,
        gguf_moe_cold_sum_serves,
    )
    from sglang.kernels.ops.moe.gguf_moe_mmq import (
        GGUF_MOE_MMQ_CLASSIC_TYPES,
        GGUF_MOE_MMQ_NT_TYPES,
        GGUF_MOE_MMQ_TYPES,
        _jit_gguf_moe_mmq_module,
        gguf_mmq_matmul,
        gguf_mmq_matmul_prepare,
        gguf_mmq_matmul_serves,
        gguf_mmq_matmul_serves_weight,
        gguf_moe_mmq,
        gguf_moe_mmq_block_size,
    )
    from sglang.kernels.ops.moe.gguf_moe_mmq_staged import (
        GGUF_MOE_MMQ_STAGED_BLOCKS,
        GGUF_MOE_MMQ_STAGED_RUNS,
        _jit_gguf_moe_mmq_staged_module,
        _jit_gguf_moe_mmq_staged_run_module,
        gguf_moe_mmq_staged,
        gguf_moe_mmq_staged_blocks,
        gguf_moe_mmq_staged_runs,
    )
    from sglang.kernels.ops.moe.gguf_moe_mmq_wide import (
        GGUF_MOE_MMQ_WIDE_BLOCKS,
        GGUF_MOE_MMQ_WIDE_TYPES,
        _jit_gguf_moe_mmq_wide_module,
        gguf_moe_mmq_wide,
    )
    from sglang.kernels.ops.moe.gguf_moe_vec import (
        GGUF_MOE_VEC_IK_TYPES,
        GGUF_MOE_VEC_MAX_ROUTES,
        GGUF_MOE_VEC_NT_TYPES,
        _jit_gguf_moe_vec_module,
        gguf_a8_vec_matmul,
        gguf_a8_vec_matmul_serves,
    )
    from sglang.kernels.ops.moe.gguf_moe_vec import gguf_moe_a8_vec as ggml_moe_a8_vec
    from sglang.kernels.ops.moe.gguf_moe_vec import (
        gguf_moe_vec_whole_rows,
        gguf_vec_rows_matmul,
        gguf_vec_rows_per_pass,
        gguf_vec_rows_prepare,
        gguf_vec_rows_serves,
    )
    from sglang.kernels.ops.moe.gguf_moe_vec_multi import (
        GGUF_MOE_VEC_MULTI_DEFAULT_ROWS,
        GGUF_MOE_VEC_MULTI_ROUTES,
        GGUF_MOE_VEC_MULTI_TYPES,
        _jit_gguf_moe_vec_multi_module,
        gguf_moe_vec_multi,
    )
    from sglang.kernels.ops.moe.gguf_moe_weights import apply_gguf_moe_weights
    from sglang.kernels.ops.moe.moe_align import moe_align_prepare
    from sglang.kernels.ops.quantization.gguf_dequantize import (
        GGUF_DEQUANTIZE_CLASSIC_TYPES,
        GGUF_DEQUANTIZE_TYPES,
        gguf_dequantize,
        gguf_dequantize_columns,
        gguf_dequantize_matmul,
        gguf_dequantize_reserve,
        gguf_dequantize_scratch_holds,
        gguf_dequantize_scratch_values,
        gguf_dequantize_warmup,
    )
elif _is_musa:
    from sgl_kernel import gelu_and_mul, moe_sum, silu_and_mul
    from sgl_kernel.quantization import (
        ggml_dequantize,
        ggml_moe_a8,
        ggml_moe_a8_vec,
        ggml_mul_mat_a8,
        ggml_mul_mat_vec_a8,
    )

    from sglang.kernels.ops.moe.gguf_moe_weights_aot import resolve_gguf_moe_weights

    _musa_apply_gguf_moe_weights = resolve_gguf_moe_weights("musa")
    # the routes of one vector call are its z-grid there too
    GGUF_MOE_VEC_MAX_ROUTES = 65535
elif _is_npu:
    from gguf import dequantize as gguf_dequantize

logger = logging.getLogger(__name__)


def _ordered_gguf_shard_ids(shard_ids: list) -> list:
    """Return checkpoint shards in the fused layer's logical output order."""
    if len(shard_ids) == 3 and set(shard_ids) == {"q", "k", "v"}:
        return ["q", "k", "v"]
    if all(isinstance(shard_id, int) for shard_id in shard_ids) and set(
        shard_ids
    ) == set(range(len(shard_ids))):
        return sorted(shard_ids)
    return list(shard_ids)


class GGUFConfig(QuantizationConfig):
    """Config class for GGUF."""

    def __init__(self, modules_to_not_convert: list[str] | None = None) -> None:
        super().__init__()
        if _is_hip or not (_is_cuda or _is_musa or _is_npu):
            warnings.warn(
                f"Only CUDA, MUSA and NPU support GGUF quantization currently."
            )
        self.modules_to_not_convert = modules_to_not_convert or []
        # what the file stores (gguf_dense.GGUFFileMatrices), set by the loader
        # before it builds the model; None: every layer holds packed rows
        self.file_matrices = None

    def __repr__(self) -> str:
        return "GGUFConfig()"

    def get_scaled_act_names(self) -> List[str]:
        return []

    def get_name(self) -> str:
        return "gguf"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.half, torch.bfloat16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        return 60 if not _is_musa else 21

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []  # no extra configs.

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> GGUFConfig:
        modules_to_not_convert = cls.get_from_keys_or(
            config, ["modules_to_not_convert"], None
        )
        return cls(modules_to_not_convert)

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

        # the matrices of this layer are unquantised in the file
        dense = (
            self.file_matrices is not None
            and isinstance(layer, (LinearBase, VocabParallelEmbedding))
            and self.file_matrices.build_dense(prefix)
        )
        if isinstance(layer, LinearBase):
            if dense or is_layer_skipped_gguf(prefix, self.modules_to_not_convert):
                return UnquantizedLinearMethod()
            if _is_npu:
                return GGUFLinearAscendMethod(self)
            return GGUFLinearMethod(self)
        elif isinstance(layer, VocabParallelEmbedding):
            if dense:
                return UnquantizedEmbeddingMethod()
            if _is_npu:
                return GGUFEmbeddingAscendMethod(self)
            return GGUFEmbeddingMethod(self)
        elif isinstance(layer, FusedMoE):
            if _is_npu:
                return GGUFMoEAscendMethod(self)
            return GGUFMoEMethod(self)
        return None


def is_layer_skipped_gguf(prefix: str, modules_to_not_convert: list[str]):
    return any(module_name in prefix for module_name in modules_to_not_convert)


UNQUANTIZED_TYPES = {WeightType.F32, WeightType.F16, WeightType.BF16}
STANDARD_QUANT_TYPES = {
    WeightType.Q4_0,
    WeightType.Q4_1,
    WeightType.Q5_0,
    WeightType.Q5_1,
    WeightType.Q8_0,
    WeightType.Q8_1,
}
KQUANT_TYPES = {
    WeightType.Q2_K,
    WeightType.Q3_K,
    WeightType.Q4_K,
    WeightType.Q5_K,
    WeightType.Q6_K,
}
IMATRIX_QUANT_TYPES = {
    WeightType.IQ1_M,
    WeightType.IQ1_S,
    WeightType.IQ2_XXS,
    WeightType.IQ2_XS,
    WeightType.IQ2_S,
    WeightType.IQ3_XXS,
    WeightType.IQ3_S,
    WeightType.IQ4_XS,
    WeightType.IQ4_NL,
}
# TODO(Isotr0py): Currently, we don't have MMQ kernel for I-Matrix quantization.
# Consolidate DEQUANT_TYPES, MMVQ_QUANT_TYPES and MMQ_QUANT_TYPES after we add
# MMQ kernel for I-Matrix quantization.
DEQUANT_TYPES = STANDARD_QUANT_TYPES | KQUANT_TYPES | IMATRIX_QUANT_TYPES
MMVQ_QUANT_TYPES = STANDARD_QUANT_TYPES | KQUANT_TYPES | IMATRIX_QUANT_TYPES
MMQ_QUANT_TYPES = STANDARD_QUANT_TYPES | KQUANT_TYPES
# ik_llama.cpp types (ggml ids, gguf-py has no member for them) with no matmul
# kernel of their own: a JIT kernel dequantises the packed rows into a scratch
# buffer at every call and a dense matmul follows. The packed weights stay
# resident, because the dense form of a whole model (2 bytes a weight in bf16)
# does not fit beside them; an embedding lookup dequantises only the rows it
# reads. CUDA only. SGLANG_GGUF_DEQUANT_TYPES names which of them the loader
# lets through (sglang.srt.model_loader.gguf_ik).
JIT_DEQUANT_TYPES = frozenset(GGUF_DEQUANTIZE_TYPES) if _is_cuda else frozenset()
# Those of them that also multiply straight from the packed rows where a layer has
# the kernel: the GGUF MoE vector kernels (an all-GGUF MoE layer below the type's MMQ
# load, a dense layer up to SGLANG_GGUF_NATIVE_VEC_MAX_ROWS rows) and the GGUF MoE MMQ
# kernels (an all-GGUF MoE layer from that load on). Every other layer kind and shape
# takes the dequantise path. SGLANG_GGUF_NATIVE_TYPES names the ones in use
# (sglang.srt.model_loader.gguf_ik.types GGUF_NATIVE_IDS).
# The nibble trellis types IQ4_NT and IQ3_NT are among them, in tables of their own
# (their packed rows are not a header and whole blocks).
_VEC_IK_TYPES = (
    frozenset(GGUF_MOE_VEC_IK_TYPES) | frozenset(GGUF_MOE_VEC_NT_TYPES)
    if _is_cuda
    else frozenset()
)
_MMQ_IK_TYPES = (
    (frozenset(GGUF_MOE_MMQ_TYPES) | GGUF_MOE_MMQ_NT_TYPES) & _VEC_IK_TYPES
    if _is_cuda
    else frozenset()
)
# An all-GGUF MoE layer's earlier kernels ("legacy" of SGLANG_GGUF_MOE_KERNEL) take MMQ
# above this many tokens; the prebuilt dp4a kernels of the classic types keep it.
MOE_MMQ_MIN_TOKENS = 64


def native_vec_types() -> frozenset:
    """The ik types the vector kernel serves now (SGLANG_GGUF_NATIVE_TYPES)."""
    if not _VEC_IK_TYPES:
        return _VEC_IK_TYPES
    # imported here: the loader package imports this one
    from sglang.srt.model_loader.gguf_ik.types import native_served_ids

    return native_served_ids() & _VEC_IK_TYPES


def native_mmq_types() -> frozenset:
    """The ik types the MoE MMQ kernel serves now (SGLANG_GGUF_NATIVE_TYPES)."""
    return native_vec_types() & _MMQ_IK_TYPES


# A dense layer's row limit of the vector kernel while SGLANG_GGUF_NATIVE_VEC_MAX_ROWS
# is not set. The dense vector kernel takes the rows of a batch in one pass over the
# packed matrix and costs more with every row; the batched MMQ kernel unpacks the
# matrix once a tile of rows and costs about the same from 1 to 12 rows.
# Over the quantised matmuls of a Qwen3.8-27B decode step (merged layers, RTX 5090,
# 17 types) a type keeps the vector kernel up to the row count where the step is the
# shortest with every large matrix (gate and up, QKV, output, down, LM head) on one
# kernel: IQ4_KS, all on the vector kernel against the large ones batched, 5 rows
# 10.7 against 11.0 ms a step, 6 rows 12.5 against 11.1 ms.
# A type not measured takes the common value.
_NATIVE_VEC_BEFORE_MMQ_MAX_ROWS = 2
_NATIVE_VEC_DEFAULT_MAX_ROWS = {
    42: 4,
    142: 4,
    135: 3,
    133: 6,
    39: 4,  # MXFP4 and NVFP4_KS: RTX PRO 6000, 17408 x 5120 and 5120 x 17408
    168: 5,
    137: 3,
    138: 3,
    139: 5,
    140: 3,
    141: 3,
    144: 5,
    145: 2,
    146: 4,
    151: 6,
    152: 4,
    153: 4,
    154: 4,
    # the Gyro trellis types, on the gate / up and down matrices of the same model (RTX PRO
    # 6000 Blackwell): 3 rows 0.07 to 0.08 ms on either kernel, 4 rows 0.09 against 0.08
    162: 3,
    163: 3,
    164: 3,
    165: 3,
    166: 3,
    167: 3,
    155: 4,
    156: 3,
    157: 3,
    158: 4,
    171: 4,
    172: 4,
    397: 3,  # Q8_K_R16, on an RTX PRO 6000 Blackwell (IQ3_KS_R16 stops at the common 2)
}
# A small matrix keeps the vector kernel further on every type, up to the rows of the
# first size here that holds it: the batched kernel's call costs 7 to 9 us on a 96 x
# 5120 matrix and 8 to 11 us on a 1024 x 5120 one. One matrix at a time (17 types, RTX
# 5090), the calls of all types take the least time with the vector kernel up to 12
# rows on 96 x 5120 (the batched kernel is the faster from 9 or 10 rows only on IQ2_K,
# IQ3_K, IQ2_KS and IQ3_KS) and up to 8 on 1024 x 5120 (from 7 or 8 on the same four;
# the vector kernel's ninth row starts a second pass). From 2048 x 5120 on the batched
# kernel passes it near the type's own limit (from 3 rows on IQ2_KS).
_NATIVE_VEC_SMALL_MAX_ROWS = ((96 * 5120, 12), (1024 * 5120, 8))
# The 2-bit types (Q2_0, PQ2_0, IQ2_BN), measured on 188 multiprocessors (RTX PRO 6000
# Blackwell): they keep it to 6 rows on 2048 x 5120 too (Q2_0 8.4 against 9.2 us), and Q2_0
# hands a matrix wider than high over from 4 rows on (5120 x 17408: 29.2 against 27.9 us,
# where 17408 x 5120 takes 25.7 against 28.2).
_NATIVE_VEC_2BIT_SMALL_MAX_ROWS = (*_NATIVE_VEC_SMALL_MAX_ROWS, (2048 * 6144, 6))
_NATIVE_VEC_2BIT_TYPES = frozenset({42, 135, 142})
_NATIVE_VEC_WIDE_MAX_ROWS = {42: 3}
# The same limit where dequantise-and-multiply follows the vector kernel (a type off
# the batched kernel): the types whose packed rows are long enough that one
# dequantise and a dense matmul win before the common limit, IQ5_K and IQ6_K (176 and
# 212 bytes a 256 values, near 10 rows of input on a 5120 x 5120 matrix, RTX 5090)
# and IQ5_KS (168 bytes, near 12).
_NATIVE_VEC_BEFORE_DEQUANT_MAX_ROWS = {140: 8, 141: 8, 152: 8}


def native_vec_max_rows(
    qweight_type: int, rows: Optional[int] = None, columns: Optional[int] = None
) -> int:
    """Rows of input up to which a dense layer of this ik type runs the vector
    kernel: SGLANG_GGUF_NATIVE_VEC_MAX_ROWS when it is set (one limit for every
    type), else the type's own default, which depends on what takes the rows above:
    the batched MMQ kernel or dequantise-and-multiply. ``rows`` and ``columns`` are
    the matrix's, when the caller has it: before the batched kernel a small matrix
    keeps the vector kernel further."""
    limit = envs.SGLANG_GGUF_NATIVE_VEC_MAX_ROWS
    if limit.is_set():
        return limit.get()
    if (
        qweight_type in native_dense_mmq_types()
        and native_dense_mmq_max_rows(qweight_type) > 0
    ):
        before_mmq = _NATIVE_VEC_DEFAULT_MAX_ROWS.get(
            int(qweight_type), _NATIVE_VEC_BEFORE_MMQ_MAX_ROWS
        )
        if rows is not None and columns is not None:
            small_limits = _NATIVE_VEC_SMALL_MAX_ROWS
            if int(qweight_type) in _NATIVE_VEC_2BIT_TYPES:
                small_limits = _NATIVE_VEC_2BIT_SMALL_MAX_ROWS
            for weights, small in small_limits:
                if rows * columns <= weights:
                    return max(before_mmq, small)
            if columns > rows:
                return _NATIVE_VEC_WIDE_MAX_ROWS.get(int(qweight_type), before_mmq)
        return before_mmq
    return _NATIVE_VEC_BEFORE_DEQUANT_MAX_ROWS.get(int(qweight_type), limit.get())


@functools.lru_cache(maxsize=None)
def _mma_capable() -> bool:
    """Whether the GPU runs the int8 tensor-core kernels (mma.sync, cp.async):
    compute capability 8.0 or newer. Below it their device code traps or does not
    build, and a type keeps the kernels it had. Asked at the first call, not at
    import: a host without a GPU imports this module too."""
    if not _is_cuda:
        return False
    major, minor = get_device_capability()
    return major is not None and (major, minor) >= (8, 0)


# The types a dense layer may run on the batched MMQ kernel: the kernel's own table
# says which (a type gains the route with its entry there), the switch which are in use.
_MMQ_DENSE_TYPES = (
    frozenset(GGUF_MOE_MMQ_TYPES) | GGUF_MOE_MMQ_NT_TYPES if _is_cuda else frozenset()
)
# The first row count of that route for a type with no vector kernel of the kind
# above (such a type keeps its other paths below it), and the last one per type
# where it is not SGLANG_GGUF_NATIVE_DENSE_MMQ_MAX_ROWS. A type with a vector kernel
# takes MMQ from the row after the vector kernel's limit.
_NATIVE_DENSE_MMQ_MIN_ROWS: dict = {}
# The K family multiplies blocks of 16 values with a scale of their own: two
# m16n8k16 products a 32 values where the other types do one m16n8k32 (ik_llama.cpp
# re-rounds these weights into the block-32 tile instead; this kernel keeps them
# exact). Dequantise and a bf16 matmul pass it at these row counts over the four
# dense matrices of a Qwen3.8-27B layer (RTX PRO 6000 Blackwell; IQ4_K: 768 rows
# 2.30 against 2.39 ms, 1024 rows 3.06 against 2.89 ms).
_NATIVE_DENSE_MMQ_DEFAULT_MAX_ROWS: dict = {
    137: 1024,
    138: 768,
    139: 768,
    140: 512,
    141: 512,
    168: 1024,  # NVFP4_KS, the same tile: 1024 rows 0.71 against 0.83 ms, 2048 1.43 against 1.22
}


def native_dense_mmq_types() -> frozenset:
    """The types the batched MMQ kernel serves in a dense layer now
    (SGLANG_GGUF_NATIVE_TYPES), none on a GPU older than sm_80."""
    if not _MMQ_DENSE_TYPES or not _mma_capable():
        return frozenset()
    # imported here: the loader package imports this one
    from sglang.srt.model_loader.gguf_ik.types import native_served_ids

    return native_served_ids() & _MMQ_DENSE_TYPES


def native_dense_mmq_max_rows(qweight_type: int) -> int:
    """Rows of input up to which a dense layer of this type runs the batched MMQ
    kernel: SGLANG_GGUF_NATIVE_DENSE_MMQ_MAX_ROWS when it is set (one limit for every
    type, 0 keeps every type off it), else the type's own default."""
    limit = envs.SGLANG_GGUF_NATIVE_DENSE_MMQ_MAX_ROWS
    if limit.is_set():
        return limit.get()
    return _NATIVE_DENSE_MMQ_DEFAULT_MAX_ROWS.get(int(qweight_type), limit.get())


def native_dense_route(
    x: torch.Tensor, qweight: torch.Tensor, qweight_type: int
) -> Optional[str]:
    """The kernel a dense layer multiplies this call with straight from the packed
    rows: "vec" (the vector kernel, up to the type's row limit), "mmq" (the batched
    MMQ kernel, from there to its own limit), or None: the type's other paths. A
    type is on a route when the route's kernel has it in its table, the switch
    keeps it and the kernel takes the shapes. A classic type past its limit on the
    batched kernel is "dequant": the matrix dequantised into the shared scratch and
    multiplied in the activations' dtype, when the scratch (reserved at load) holds
    the whole matrix, else it stays "mmq"; with a limit below its first row (0: the
    batched kernel off) it keeps the earlier kernels."""
    rows = x.shape[0]
    if qweight_type in native_vec_types():
        limit = native_vec_max_rows(qweight_type, qweight.shape[0], x.shape[1])
        if (
            rows > native_vec_max_rows(qweight_type)
            and not envs.SGLANG_GGUF_NATIVE_VEC_MAX_ROWS.is_set()
            and not gguf_mmq_matmul_serves(x, qweight, qweight_type)
        ):
            # a matrix the batched kernel refuses: dequantise-and-multiply follows
            # the vector kernel, which keeps its limit before that path (a small
            # matrix too: its larger limit holds only before the batched kernel)
            limit = _NATIVE_VEC_BEFORE_DEQUANT_MAX_ROWS.get(
                int(qweight_type), envs.SGLANG_GGUF_NATIVE_VEC_MAX_ROWS.get()
            )
        if rows <= limit and gguf_a8_vec_matmul_serves(x, qweight, qweight_type):
            return "vec"
    if (
        qweight_type in native_dense_mmq_types()
        and _NATIVE_DENSE_MMQ_MIN_ROWS.get(int(qweight_type), 1) <= rows
        and rows <= native_dense_mmq_max_rows(qweight_type)
        and gguf_mmq_matmul_serves(x, qweight, qweight_type)
    ):
        return "mmq"
    first = _CLASSIC_DENSE_MMQ_MIN_ROWS.get(int(qweight_type), 2)
    if (
        rows >= first
        and qweight_type in classic_mmq_types()
        and gguf_mmq_matmul_serves(x, qweight, qweight_type)
    ):
        # a classic type: the batched kernel reads the packed matrix once where the
        # vector kernel, which keeps one row of input, reads it once a row; past the
        # type's limit a dequantise and a matmul in the activations' dtype are faster
        limit = classic_dense_mmq_max_rows(qweight_type)
        if limit < first:
            # the batched kernel off for the type: the earlier kernels, not a
            # dequantise of the whole matrix at every batch
            return None
        if rows <= limit or not _classic_scratch_holds(x, qweight, qweight_type):
            # a matrix the shared scratch does not hold whole stays on the batched
            # kernel, which takes any batch: this route never allocates
            return "mmq"
        return "dequant"
    return None


def native_kernels_cover(qweight: torch.Tensor, qweight_type: int) -> bool:
    """Whether every batch of a dense layer of this packed matrix runs a matmul
    kernel of its own: the batched MMQ kernel takes the matrix and has no row limit,
    and the vector kernel takes the rows below its first. Such a matrix is never
    dequantised whole, so it needs no scratch."""
    if qweight_type not in native_dense_mmq_types():
        return False
    if (
        native_dense_mmq_max_rows(qweight_type)
        < envs.SGLANG_GGUF_NATIVE_DENSE_MMQ_MAX_ROWS.default
    ):
        return False
    first = _NATIVE_DENSE_MMQ_MIN_ROWS.get(int(qweight_type), 1)
    if first > 1 and not (
        qweight_type in native_vec_types()
        and native_vec_max_rows(qweight_type) >= first - 1
    ):
        return False
    return gguf_mmq_matmul_serves_weight(qweight, qweight_type)


# ggml's classic types on the int8 tensor-core MoE kernel: an all-GGUF MoE layer above
# 64 tokens runs the GGUF MoE MMQ kernel where the earlier build ran the dp4a kernel
# (tiles of 4 tokens) for the standard and K types and the vector kernel for the
# i-quants. Experts of whole 256-value steps only. IQ2_S, whose tiles that kernel had
# already, is one of them.
_CLASSIC_MMQ_TYPES = (
    (frozenset(GGUF_MOE_MMQ_CLASSIC_TYPES) | {int(WeightType.IQ2_S)}) & MMVQ_QUANT_TYPES
    if _is_cuda
    else frozenset()
)
_CLASSIC_MMQ_MODES = ("mma", "legacy")


def classic_mmq_types() -> frozenset:
    """The classic types the int8 tensor-core kernels serve now: every one of them,
    or none with SGLANG_GGUF_CLASSIC_MMQ=legacy or SGLANG_GGUF_NATIVE_TYPES=none, and
    none on a GPU older than sm_80."""
    if not _CLASSIC_MMQ_TYPES or not _mma_capable():
        return frozenset()
    mode = (envs.SGLANG_GGUF_CLASSIC_MMQ.get() or "mma").strip().lower()
    if mode not in _CLASSIC_MMQ_MODES:
        raise ValueError(
            f"SGLANG_GGUF_CLASSIC_MMQ={mode!r}: one of {', '.join(_CLASSIC_MMQ_MODES)}"
        )
    native = (envs.SGLANG_GGUF_NATIVE_TYPES.get() or "").strip().lower()
    if mode == "legacy" or native == "none":
        return frozenset()
    return _CLASSIC_MMQ_TYPES


# Rows of input up to which a dense layer of a classic type runs the batched MMQ
# kernel. Above, the matrix is dequantised once and multiplied in the activations'
# dtype: the int8 products cost the same a row at every batch size, the dequantise
# is paid once a call.
# Measured with the matrix shapes of a 27B dense model, both routes replayed in
# alternation, a layer's time: on an RTX 5090 the batched kernel is the faster one
# up to 8192 rows for every type but Q2_K (at 8192 rows the dequantise route takes
# 1.01 (IQ2_XS, IQ1_M) to 1.54 (IQ4_XS) of its time), and Q2_K crosses at about 700
# rows; on an RTX PRO 6000 Blackwell the two routes cross at 400 rows (Q2_K) to 3200
# (IQ1_S), at about 4096 for Q4_0 and IQ4_NL, and not within 4096 rows for IQ4_XS.
# A type has a limit only where the dequantise route is the faster one on both, at
# the larger of the two crossovers. A type that is not named has no limit of its
# own: it dequantises only under SGLANG_GGUF_NATIVE_DENSE_MMQ_MAX_ROWS, and at the
# default its layers reserve no scratch.
_CLASSIC_DENSE_MMQ_DEFAULT_MAX_ROWS: dict = {
    int(WeightType.Q2_K): 640,
}


def classic_dense_mmq_max_rows(qweight_type: int) -> int:
    """Rows of input up to which a dense layer of a classic type runs the batched MMQ
    kernel: SGLANG_GGUF_NATIVE_DENSE_MMQ_MAX_ROWS when it is set (one limit for every
    type), else the type's own default."""
    limit = envs.SGLANG_GGUF_NATIVE_DENSE_MMQ_MAX_ROWS
    if limit.is_set():
        return limit.get()
    return _CLASSIC_DENSE_MMQ_DEFAULT_MAX_ROWS.get(int(qweight_type), limit.get())


def _classic_dequant_limit(qweight_type: int) -> bool:
    """Whether a dense layer of this classic type dequantises past its rows on the
    batched kernel: the tensor-core kernels serve it and its limit there is a row
    count from its first row on (not 0, not unset)."""
    if qweight_type not in classic_mmq_types():
        return False
    limit = classic_dense_mmq_max_rows(qweight_type)
    return (
        _CLASSIC_DENSE_MMQ_MIN_ROWS.get(int(qweight_type), 2)
        <= limit
        < envs.SGLANG_GGUF_NATIVE_DENSE_MMQ_MAX_ROWS.default
    )


def _classic_dequant_fits(
    qweight_type: int, rows: int, row_bytes: int, dtype: torch.dtype
) -> bool:
    """Whether the shared scratch can hold a classic matrix of ``rows`` packed rows of
    ``row_bytes`` whole (SGLANG_GGUF_DEQUANT_SCRATCH_MB) and its rows are whole steps
    of 256 values (the batched kernel's)."""
    block_size, type_size = gguf.GGML_QUANT_SIZES[qweight_type]
    if rows <= 0 or row_bytes % type_size:
        return False
    columns = row_bytes // type_size * block_size
    return (
        columns % 256 == 0
        and gguf_dequantize_scratch_values(rows, columns, dtype) == rows * columns
    )


def _classic_scratch_holds(
    x: torch.Tensor, qweight: torch.Tensor, qweight_type: int
) -> bool:
    """Whether the shared scratch of the call's device and dtype holds the whole
    dense matrix of this classic type."""
    block_size, type_size = gguf.GGML_QUANT_SIZES[qweight_type]
    columns = qweight.shape[1] // type_size * block_size
    return gguf_dequantize_scratch_holds(
        qweight.device, x.dtype, qweight.shape[0] * columns
    )


def _classic_whole_steps(qweight: torch.Tensor, qweight_type: int) -> bool:
    """Whether packed rows of a classic type are whole steps of 256 values."""
    block_size, type_size = gguf.GGML_QUANT_SIZES[qweight_type]
    return (qweight.shape[-1] // type_size * block_size) % 256 == 0


# The largest index the MoE MMQ launcher of the classic types holds.
_CLASSIC_MMQ_MAX_INDEX = 2**31 - 1


def _classic_mmq_serves(qweight: torch.Tensor, qweight_type: int, routes: int) -> bool:
    """Whether the MoE MMQ kernel takes experts [E, rows, row_bytes] of a classic type
    for ``routes`` (tokens x top_k) routes: rows of whole 256-value steps, and the
    sizes its launcher's int32 offsets hold (gguf_moe_mmq.cuh: an expert's rows x row
    bytes, routes x rows)."""
    rows, row_bytes = qweight.shape[-2], qweight.shape[-1]
    return (
        _classic_whole_steps(qweight, qweight_type)
        and rows * row_bytes <= _CLASSIC_MMQ_MAX_INDEX
        and routes <= _CLASSIC_MMQ_MAX_INDEX // rows
    )


# A dense layer of a classic type takes the batched MMQ kernel from this many rows of
# input (2 where a type is not named), the dense vector kernel below. The vector
# kernel's time grows with the rows, the batched kernel's stays flat up to 16 rows: over
# the matrices of a 27B dense layer (ffn up, ffn down and attention gate weighted 2, 1
# and 1.3; RTX 5090, CUDA graph replays) the vector kernel is not slower up to 1 row for
# IQ2_XXS, IQ2_XS, IQ4_NL and IQ4_XS, 2 for Q3_K to Q6_K and IQ3_XXS, 3 for Q4_0, Q8_0,
# Q2_K, IQ1_S, IQ3_S, IQ2_S and IQ1_M, and 4 for Q4_1, Q5_0 and Q5_1. A standard or K
# type stops at 3 all the same: the vector branch takes at most 2 rows of a matrix of
# more than 5120 rows (mmvq_safe in fused_mul_mat_gguf).
_CLASSIC_DENSE_MMQ_MIN_ROWS = {
    int(WeightType.Q4_0): 3,
    int(WeightType.Q4_1): 3,
    int(WeightType.Q5_0): 3,
    int(WeightType.Q5_1): 3,
    int(WeightType.Q8_0): 3,
    int(WeightType.Q2_K): 3,
    int(WeightType.Q3_K): 3,
    int(WeightType.Q4_K): 3,
    int(WeightType.Q5_K): 3,
    int(WeightType.Q6_K): 3,
    int(WeightType.IQ3_XXS): 3,
    int(WeightType.IQ1_S): 4,
    int(WeightType.IQ3_S): 4,
    int(WeightType.IQ2_S): 4,
    int(WeightType.IQ1_M): 4,
}


def ggml_moe_get_block_size(qweight_type: int) -> int:
    # MOE_X in the CUDA/MUSA GGUF MMQ kernels is 4. The released wheel's
    # Tensor-free metadata operator has no catch-all dispatch registration.
    return (
        (8 if _is_hip else 4)
        if qweight_type in MMQ_QUANT_TYPES and qweight_type != WeightType.Q8_1
        else 0
    )


def dequantize_gguf_weight(
    qweight: torch.Tensor, qweight_type: int, dtype: torch.dtype
) -> torch.Tensor:
    """Dequantize a packed GGUF matrix using its inferred logical shape."""
    if qweight_type in JIT_DEQUANT_TYPES:
        return gguf_dequantize(qweight, qweight_type, dtype)
    block_size, type_size = gguf.GGML_QUANT_SIZES[qweight_type]
    shape = (qweight.shape[0], qweight.shape[1] // type_size * block_size)
    return ggml_dequantize(qweight, qweight_type, *shape, dtype)


def fused_mul_mat_gguf(
    x: torch.Tensor, qweight: torch.Tensor, qweight_type: int
) -> torch.Tensor:
    if qweight_type in IMATRIX_QUANT_TYPES:
        mmvq_safe = 8 if qweight.shape[0] > 5120 else 16
    else:
        mmvq_safe = 2 if qweight.shape[0] > 5120 else 6
    # HACK: when doing chunked prefill we don't generate output tokens
    # so input to logits generator is empty which causes invalid parameter
    if x.shape[0] == 0:
        return torch.empty(x.shape[0], qweight.shape[0], dtype=x.dtype, device=x.device)
    # there is no need to call any kernel for fp16/bf16; the file's dtype may not be
    # the model's (an F16 matrix in a BF16 model)
    if qweight_type in UNQUANTIZED_TYPES:
        return x @ qweight.T.to(x.dtype)
    if x.dim() != 2:
        # the kernels take a batch of rows: a 3-D input is multiplied as its rows
        y = fused_mul_mat_gguf(x.reshape(-1, x.shape[-1]), qweight, qweight_type)
        return y.view(*x.shape[:-1], y.shape[-1])
    route = native_dense_route(x, qweight, qweight_type) if _is_cuda else None
    if route == "vec":
        # a type with a vector kernel, at a decode-size batch: multiplied straight
        # from the packed rows
        y = gguf_a8_vec_matmul(x, qweight, qweight_type)
    elif route == "mmq":
        # past the vector kernel's rows: the batched MMQ kernel, the weights
        # unpacked once a tile of input rows and never dequantised whole
        y = gguf_mmq_matmul(x, qweight, qweight_type)
    elif route == "dequant":
        # a classic type past its rows on the batched kernel: dequantised into the
        # shared scratch, which holds the whole matrix (native_dense_route)
        y = gguf_dequantize_matmul(x, qweight, qweight_type)
    # enable MMVQ in contiguous batching with batch_size=1
    elif x.shape[0] <= mmvq_safe and qweight_type in MMVQ_QUANT_TYPES:
        if _is_cuda and gguf_vec_rows_serves(x, qweight, qweight_type):
            # the dense vector kernel: one pass over the packed weights for the rows
            y = gguf_vec_rows_matmul(x, qweight, qweight_type)
        else:
            y = ggml_mul_mat_vec_a8(qweight, x, qweight_type, qweight.shape[0])
    # Use MMQ Kernel if it's available (standard + k-quants)
    elif qweight_type in MMQ_QUANT_TYPES:
        y = ggml_mul_mat_a8(qweight, x, qweight_type, qweight.shape[0])
    # If there is no available MMQ kernel, fallback to dequantize
    elif qweight_type in DEQUANT_TYPES:
        weight = dequantize_gguf_weight(qweight, qweight_type, x.dtype)
        y = x @ weight.T
    elif qweight_type in JIT_DEQUANT_TYPES:
        # ik types without a matmul kernel, and the batches and shapes theirs
        # does not take: dequantize into the shared scratch
        y = gguf_dequantize_matmul(x, qweight, qweight_type)
    else:
        # Raise an error if the quantization type is not supported.
        # Might be useful if llama.cpp adds a new quantization type.
        # Wrap to GGMLQuantizationType IntEnum to make sure it's a valid type.
        qweight_type = WeightType(qweight_type)
        raise NotImplementedError(f"Unsupported GGUF quantization type: {qweight_type}")
    return y


# ---------------------------------------------------------------------------------------
# The kernels of an all-GGUF MoE layer by batch (SGLANG_GGUF_MOE_KERNEL).
#
# A vector kernel reads an expert's packed rows once a route (the multi-route one once a
# block of routes of one expert), so its time grows with the routes of the batch. A
# batched (MMQ) kernel unpacks an expert's rows once for all of its routes of a block, so
# its time grows with the experts that have a route. The two cross at a load, the routes
# per expert of the batch (tokens x top-k / experts), not at a token count: with top-8
# of 128 experts and top-8 of 256 the same type crosses at the same load, at half and at
# twice the token count.
_MOE_KERNEL_MODES = ("auto", "legacy", "vec", "vecm", "mmq", "wide", "staged", "run")
# A type's batched kernel (staged, wide or 16-route MMQ) serves a batch from this many
# routes per expert; a layer of two types takes the larger value. Measured on an RTX
# 5090, one all-GGUF MoE layer (gate/up, SiLU, down, sum) of every type on random valid
# rows, the fastest batched kernel against the fastest vector kernel at 1 to 2048 tokens:
# the smallest load from which a batched kernel is faster at every larger batch, on 128
# experts of 4096 x 1536 for all 41 types and on 256 experts of 7168 x 2048 for
# 16 of them (top-8; the larger of the two). The loads measured double from 1/16 to
# 8 routes per expert, so a value is the first doubling at which the batched kernel is
# ahead. IQ2_S, 128 experts: 1 route per expert 0.44 ms (multi-route) against 0.45 ms
# (staged), 2 routes 0.76 against 0.62; IQ4_KS 2 routes 0.76 against 0.78, 4 routes 1.18
# against 0.88; IQ2_XS half a route 0.40 (vector) against 0.33. The four trellis types were
# measured again on their own multi-route kernel (moe_vec_multi_kt.cuh), at steps of a
# quarter route: IQ1_KT, IQ2_KT and IQ3_KT cross at 1.8 to 2.15 routes per expert and keep
# 2, IQ4_KT crosses at 2.4 on both shapes (at 2 routes the staged kernel takes 1.06 to
# 1.08 of the multi-route kernel's time).
_MOE_MMQ_MIN_LOAD = {
    int(WeightType.IQ2_XXS): 0.5,
    int(WeightType.IQ2_XS): 0.5,
    int(WeightType.Q3_K): 1.0,
    int(WeightType.IQ4_NL): 1.0,
    int(WeightType.IQ4_XS): 1.0,
    134: 1.0,  # IQ1_BN
    155: 2.4,  # IQ4_KT
    int(WeightType.Q4_0): 4.0,
    int(WeightType.Q4_1): 4.0,
    int(WeightType.Q5_0): 4.0,
    int(WeightType.Q8_0): 4.0,
    133: 4.0,  # Q6_0
    # the Gyro trellis types (RTX PRO 6000 Blackwell, 128 and 256 experts): the
    # multi-route kernel is 1 to 8 % faster at 2 routes per expert, the staged one 1.4
    # to 1.5 times as fast at 4
    162: 4.0,  # TQK6
    163: 4.0,  # TQK7
    164: 4.0,  # TQ2_T
    165: 4.0,  # TQP5
    166: 4.0,  # TQP6
    167: 4.0,  # TQP7
    135: 4.0,  # IQ2_BN
    # Q2_0 and PQ2_0, at steps of half a route on both shapes (RTX PRO 6000 Blackwell):
    # 2.5 routes 0.53 (multi-route) against 0.58 ms (staged), 3 routes 0.62 against 0.59
    42: 3.0,
    142: 3.0,
    144: 4.0,  # IQ4_KS
    399: 4.0,  # Q8_K_R8
    346: 1.25,  # IQ3_KS_R16 (an RTX PRO 6000 Blackwell, the same two shapes)
}
_MOE_MMQ_DEFAULT_MIN_LOAD = 2.0
# The multi-route vector kernel serves a batch from this many routes per expert up to the
# types' MMQ load: at half a route per expert it is more than 1 % faster than the vector
# kernel for 38 of the 41 types on 128 experts and for every type measured on 256.
_MOE_VECM_MIN_LOAD = 0.5
# The staged kernel's run form (a CTA takes up to MMQ_STAGED_RUN blocks of 64 routes of
# one expert and unpacks its weights once for all of them) serves a batch from this many
# routes per expert, the load at which an average expert fills one block: below it
# hardly an expert has a second block and the two kernels do the same work. IQ2_S has a
# staged kernel of its own, which the run form (the template of the other types) only
# passes when an expert has two blocks.
_MOE_RUN_MIN_LOAD = {int(WeightType.IQ2_S): 128.0}
_MOE_RUN_DEFAULT_MIN_LOAD = 64.0
_MOE_VECM_TYPES = frozenset(GGUF_MOE_VEC_MULTI_TYPES) if _is_cuda else frozenset()
_MOE_WIDE_TYPES = frozenset(GGUF_MOE_MMQ_WIDE_TYPES) if _is_cuda else frozenset()


def moe_kernel_mode() -> str:
    """SGLANG_GGUF_MOE_KERNEL, checked; "legacy" off CUDA (the earlier kernels)."""
    if not _is_cuda:
        return "legacy"
    mode = (envs.SGLANG_GGUF_MOE_KERNEL.get() or "auto").strip().lower()
    if mode not in _MOE_KERNEL_MODES:
        raise ValueError(
            f"SGLANG_GGUF_MOE_KERNEL={mode!r}: one of {', '.join(_MOE_KERNEL_MODES)}"
        )
    return mode


def moe_mmq_min_load(w13_type: int, w2_type: int) -> float:
    """Routes per expert from which the batched kernel serves a layer of these types."""
    return max(
        _MOE_MMQ_MIN_LOAD.get(int(t), _MOE_MMQ_DEFAULT_MIN_LOAD)
        for t in (w13_type, w2_type)
    )


def moe_run_min_load(w13_type: int, w2_type: int) -> float:
    """Routes per expert from which the staged kernel's run form serves a layer of
    these types."""
    return max(
        _MOE_RUN_MIN_LOAD.get(int(t), _MOE_RUN_DEFAULT_MIN_LOAD)
        for t in (w13_type, w2_type)
    )


def moe_native_kernels(
    w1: torch.Tensor, w2: torch.Tensor, w13_type: int, w2_type: int, routes: int
) -> Tuple[bool, bool]:
    """(vec, mmq): whether the vector kernels and the 16-route MoE MMQ kernel serve both
    projections of an all-GGUF MoE layer for a batch of ``routes`` routes."""
    # the ik types on their own MoE kernels (none off CUDA or with the switch at none)
    native_vec = native_mmq = frozenset()
    pairs = ((w13_type, w1), (w2_type, w2))
    if w13_type in JIT_DEQUANT_TYPES or w2_type in JIT_DEQUANT_TYPES:
        native_vec, native_mmq = native_vec_types(), native_mmq_types()
        # a row of a type with blocks of 32 or 64 values is any multiple of that wide,
        # the kernels take whole steps of 256: experts of another width stay on
        # dequantise-and-multiply
        part = {
            t
            for t, w in pairs
            if t in native_vec and not gguf_moe_vec_whole_rows(w.shape[-1], t)
        }
        if part:
            native_vec, native_mmq = native_vec - part, native_mmq - part
    moe_vec = MMVQ_QUANT_TYPES | native_vec if native_vec else MMVQ_QUANT_TYPES
    # the classic types on the same MoE MMQ kernel (experts of whole 256-value steps
    # within the launcher's int32 bounds); both projections run on one kernel, so a
    # type serves only when every projection of that type does: an expert width of
    # 1408 keeps the earlier kernels
    classic_mmq = classic_mmq_types()
    if classic_mmq:
        part = {
            t
            for t, w in pairs
            if t in classic_mmq and not _classic_mmq_serves(w, t, routes)
        }
        classic_mmq = frozenset(t for t, _ in pairs if t in classic_mmq) - part
        native_mmq = native_mmq | classic_mmq
    return (
        w13_type in moe_vec and w2_type in moe_vec,
        w13_type in native_mmq and w2_type in native_mmq,
    )


def _moe_block(env, blocks: tuple, name: str) -> int:
    """A block-size switch: 0 (off) or one of ``blocks``."""
    block = env.get()
    if block <= 0:
        return 0
    if block not in blocks:
        raise ValueError(f"{name} must be 0 or one of {blocks}, got {block}")
    return block


def _moe_staged_holds(qweight: torch.Tensor) -> bool:
    """Whether the staged MMQ kernel takes packed experts [E, rows, row_bytes]: it copies
    whole 16-byte vectors, so the tensor starts on a 16-byte boundary and an expert is a
    multiple of 16 bytes."""
    return (
        qweight.shape[1] * qweight.shape[2] % 16 == 0 and qweight.data_ptr() % 16 == 0
    )


def moe_fast_kernels(
    w1: torch.Tensor,
    w2: torch.Tensor,
    w13_type: int,
    w2_type: int,
    vec: bool,
    mmq: bool,
) -> Tuple[int, int, int, int]:
    """(vecm, wide, staged, run): the routes of one expert per block of the multi-route
    vector kernel, per CTA of the wide-block and per block of the staged MMQ kernel, and
    the blocks of one expert a CTA of the staged kernel's run form takes, for a layer's
    two projections; 0 where a kernel does not serve the layer. ``vec`` and ``mmq``:
    moe_native_kernels' answer (a kernel serves what the kernel whose bits it gives
    serves)."""
    types = (int(w13_type), int(w2_type))
    vecm = wide = staged = run = 0
    if vec and all(t in _MOE_VECM_TYPES for t in types):
        vecm = envs.SGLANG_GGUF_MOE_VECM_ROUTES.get()
        if vecm not in GGUF_MOE_VEC_MULTI_ROUTES:
            raise ValueError(
                f"SGLANG_GGUF_MOE_VECM_ROUTES must be one of {GGUF_MOE_VEC_MULTI_ROUTES}, got {vecm}"
            )
    if mmq:
        if all(t in _MOE_WIDE_TYPES for t in types):
            wide = _moe_block(
                envs.SGLANG_GGUF_MOE_MMQ_WIDE,
                GGUF_MOE_MMQ_WIDE_BLOCKS,
                "SGLANG_GGUF_MOE_MMQ_WIDE",
            )
        block = _moe_block(
            envs.SGLANG_GGUF_MOE_MMQ_STAGED,
            GGUF_MOE_MMQ_STAGED_BLOCKS,
            "SGLANG_GGUF_MOE_MMQ_STAGED",
        )
        if (
            block
            and all(block in gguf_moe_mmq_staged_blocks(t) for t in types)
            and _moe_staged_holds(w1)
            and _moe_staged_holds(w2)
        ):
            staged = block
            length = envs.SGLANG_GGUF_MOE_MMQ_STAGED_RUN.get()
            runs = set(gguf_moe_mmq_staged_runs(types[0], block)) & set(
                gguf_moe_mmq_staged_runs(types[1], block)
            )
            if length > 1:
                if length not in GGUF_MOE_MMQ_STAGED_RUNS:
                    raise ValueError(
                        f"SGLANG_GGUF_MOE_MMQ_STAGED_RUN must be 0, 1 or one of "
                        f"{GGUF_MOE_MMQ_STAGED_RUNS}, got {length}"
                    )
                if length in runs:
                    run = length
    return vecm, wide, staged, run


def select_moe_kernel(
    mode: str,
    tokens: int,
    top_k: int,
    experts: int,
    w13_type: int,
    w2_type: int,
    vec: bool,
    mmq: bool,
    vecm: int = 0,
    wide: int = 0,
    staged: int = 0,
    run: int = 0,
) -> Tuple[str, int]:
    """(kernel, block) of an all-GGUF MoE layer for a batch of ``tokens``: "vec",
    "vecm", "mmq", "wide", "staged" or "run" (the staged kernel's run form) with its
    block of routes (0 for "vec"), or ("", 0) where no kernel of these serves the
    layer's types. The same answer for a given (mode, tokens, shapes, types): it never
    looks at the routes, so a captured graph and its replay agree.

    ``vec``, ``mmq``: moe_native_kernels; ``vecm``, ``wide``, ``staged``, ``run``:
    moe_fast_kernels. auto: by the batch's load (see _MOE_MMQ_MIN_LOAD and
    _MOE_RUN_MIN_LOAD); a batch of one token stays on the vector kernel (its routes go
    to different experts: no block has two)."""
    if mode == "legacy":
        if mmq and tokens > MOE_MMQ_MIN_TOKENS:
            return "mmq", gguf_moe_mmq_block_size(w13_type)
        return ("vec", 0) if vec else ("", 0)
    if mode != "auto":
        block = {
            "vec": 1 if vec else 0,
            "vecm": vecm,
            "mmq": gguf_moe_mmq_block_size(w13_type) if mmq else 0,
            "wide": wide,
            "staged": staged,
            "run": staged if run else 0,
        }[mode]
        if not block:
            raise RuntimeError(
                f"SGLANG_GGUF_MOE_KERNEL={mode} does not serve a layer of types "
                f"{int(w13_type)}/{int(w2_type)}"
            )
        return mode, 0 if mode == "vec" else block
    load = tokens * top_k / experts
    if mmq and tokens > 1 and load >= moe_mmq_min_load(w13_type, w2_type):
        if staged:
            if run and load >= moe_run_min_load(w13_type, w2_type):
                return "run", staged
            return "staged", staged
        if wide:
            return "wide", wide
        return "mmq", gguf_moe_mmq_block_size(w13_type)
    if vecm and tokens > 1 and load >= _MOE_VECM_MIN_LOAD:
        return "vecm", vecm
    return ("vec", 0) if vec else ("", 0)


def moe_kernels_in_use(
    mode: str,
    top_k: int,
    experts: int,
    w13_type: int,
    w2_type: int,
    vec: bool,
    mmq: bool,
    vecm: int = 0,
    wide: int = 0,
    staged: int = 0,
    run: int = 0,
) -> frozenset:
    """Every (kernel, block) select_moe_kernel answers for a layer over all batch sizes
    (what the layer builds at load): its answers at one and two tokens and around the
    first batch of each load and token threshold."""
    probes = {1, 2, MOE_MMQ_MIN_TOKENS + 1}
    for load in (
        _MOE_VECM_MIN_LOAD,
        moe_mmq_min_load(w13_type, w2_type),
        moe_run_min_load(w13_type, w2_type),
    ):
        first = math.ceil(load * experts / top_k)
        probes.update(max(1, first + step) for step in (-1, 0, 1))
    return frozenset(
        select_moe_kernel(
            mode,
            tokens,
            top_k,
            experts,
            w13_type,
            w2_type,
            vec,
            mmq,
            vecm,
            wide,
            staged,
            run,
        )
        for tokens in probes
    )


def _padded_ggml_moe_a8(inputs, weight, *args, extra_columns, extra_bytes, mmq=None):
    # MMQ reads a full K tile, including packed scales. Pad each weight row
    # and its corresponding activation columns only for the affected projection.
    return (mmq or ggml_moe_a8)(
        torch.nn.functional.pad(inputs, (0, extra_columns)),
        torch.nn.functional.pad(weight, (0, extra_bytes)),
        *args,
    )


_GGUF_MMQ_INT32_MAX = 2**31 - 1


def _legacy_chunked_ggml_moe_a8(
    inputs,
    weight,
    sorted_ids,
    expert_ids,
    num_padded,
    quant_type,
    row,
    top_k,
    tokens,
    *,
    rows_per_call,
    extra_columns,
    extra_bytes,
):
    # Older wheels address experts with a signed 32-bit byte offset. Repack
    # slices of the output rows so each launch can reach every expert.
    if not rows_per_call:
        raise ValueError(
            "GGUF MMQ needs a kernel with 64-bit expert offsets for this row width"
        )
    if extra_columns:
        inputs = torch.nn.functional.pad(inputs, (0, extra_columns))

    def project(rows):
        packed = (
            torch.nn.functional.pad(rows, (0, extra_bytes))
            if extra_bytes
            else rows.clone(memory_format=torch.contiguous_format)
        )
        return ggml_moe_a8(
            inputs,
            packed,
            sorted_ids,
            expert_ids,
            num_padded,
            quant_type,
            rows.size(1),
            top_k,
            tokens,
        )

    if row <= rows_per_call:
        return project(weight)
    return torch.cat(
        [project(rows) for rows in weight.split(rows_per_call, dim=1)], dim=1
    )


def _select_gguf_mmq(weight: torch.Tensor, quant_type: int):
    # The MMQ loader reads WARP_SIZE_GGUF / QI weight blocks per K tile.
    if quant_type in (WeightType.Q2_K, WeightType.Q3_K):
        tile_width = 512
    elif quant_type in (WeightType.Q8_0, WeightType.Q8_1):
        tile_width = 128
    else:
        tile_width = 256
    block_width, block_bytes = gguf.GGML_QUANT_SIZES[quant_type]
    blocks, remainder = divmod(weight.size(-1), block_bytes)
    if remainder:
        raise ValueError(
            f"Packed weight rows must contain whole {WeightType(quant_type).name} blocks"
        )
    blocks_per_tile = tile_width // block_width
    pad_blocks = -blocks % blocks_per_tile
    extra_columns = pad_blocks * block_width
    extra_bytes = pad_blocks * block_bytes
    row_bytes = weight.size(-1) + extra_bytes
    # Padding compacts the uint8 weights; otherwise MMQ sees the original byte stride.
    expert_stride = weight.size(1) * row_bytes if pad_blocks else weight.stride(0)
    max_stride = _GGUF_MMQ_INT32_MAX // max(1, weight.size(0) - 1)
    mmq = None
    if expert_stride > max_stride:
        # Probe the loaded binary: an older wheel can have the same package version.
        try:
            mmq = torch.ops.sgl_kernel.ggml_moe_a8.wide_expert_offsets
        except AttributeError:
            return partial(
                _legacy_chunked_ggml_moe_a8,
                rows_per_call=max_stride // row_bytes,
                extra_columns=extra_columns,
                extra_bytes=extra_bytes,
            )
    if pad_blocks:
        return partial(
            _padded_ggml_moe_a8,
            extra_columns=extra_columns,
            extra_bytes=extra_bytes,
            mmq=mmq,
        )
    return mmq


def _empty_gguf_moe(x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    return torch.zeros_like(x)


def select_gguf_moe(
    w1: torch.Tensor, w2: torch.Tensor, qweight_type: int, qweight_type2: int
):
    """Choose the local expert implementation once the packed widths are known."""
    if w2.size(-1) == 0:
        return _empty_gguf_moe
    if qweight_type in MMQ_QUANT_TYPES and qweight_type2 in MMQ_QUANT_TYPES:
        mmq_up = _select_gguf_mmq(w1, qweight_type)
        mmq_down = _select_gguf_mmq(w2, qweight_type2)
        if mmq_up or mmq_down:
            return partial(_fused_moe_gguf, mmq_up=mmq_up, mmq_down=mmq_down)
    return _fused_moe_gguf


def fused_moe_gguf(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    qweight_type: int,
    qweight_type2: int,
    activation: str,
    is_gated: bool = True,
) -> torch.Tensor:
    """Apply to arbitrary packed weights. Loaded layers cache this selection."""
    return select_gguf_moe(w1, w2, qweight_type, qweight_type2)(
        x,
        w1,
        w2,
        topk_weights,
        topk_ids,
        qweight_type,
        qweight_type2,
        activation,
        is_gated,
    )


def _fused_moe_gguf(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    qweight_type: int,
    qweight_type2: int,
    activation: str,
    is_gated: bool = True,
    *,
    mmq_up=None,
    mmq_down=None,
) -> torch.Tensor:
    def relu2(x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x).square()

    def act(x: torch.Tensor, *, routed: bool = False):
        if not is_gated:
            if activation != "relu2":
                raise ValueError(f"Unsupported ungated activation: {activation}")
            activation_fn = relu2
        elif activation == "silu":
            activation_fn = silu_and_mul
        elif activation == "gelu":
            activation_fn = gelu_and_mul
        else:
            raise ValueError(f"Unsupported activation: {activation}")
        if routed and _is_musa and not native_musa:
            x.masked_fill_(inactive.reshape(-1, 1), 0.0)
        return activation_fn(x)

    def sum_expert_outputs(out: torch.Tensor, ids: Optional[torch.Tensor] = None):
        """The route weights and the sum over top-k. ``ids`` (int32, contiguous): the
        one-launch form where it serves the dtype and the top-k (the two launches'
        bits; it reads the rows of the active routes only)."""
        if (
            ids is not None
            and gguf_moe_cold_sum_serves(out.dtype, ids.shape[1])
            and out.shape[1] % 8 == 0
        ):
            return gguf_moe_cold_sum(out, ids, topk_weights, dense=True)
        out_hidden_states = torch.empty_like(x)
        if _is_cuda:
            apply_gguf_moe_weights(out, topk_weights, topk_ids)
        elif native_musa:
            _musa_apply_gguf_moe_weights(out, topk_weights, topk_ids)
        else:
            out.masked_fill_(inactive.reshape(-1, 1), 0.0)
            valid_weights = topk_weights.masked_fill(inactive, 0.0)
            out.view(*topk_ids.shape, -1).mul_(valid_weights.unsqueeze(-1))
        moe_sum(out.view(*topk_ids.shape, -1), out_hidden_states)
        return out_hidden_states

    native_musa = _is_musa and _musa_apply_gguf_moe_weights is not None
    if _is_musa and not native_musa:
        inactive = topk_ids < 0
    # the kernels that serve both projections, and the one this batch takes
    mode = moe_kernel_mode()
    vec, mmq = moe_native_kernels(
        w1, w2, qweight_type, qweight_type2, x.shape[0] * topk_ids.shape[1]
    )
    fast = (
        moe_fast_kernels(w1, w2, qweight_type, qweight_type2, vec, mmq)
        if mode != "legacy"
        else (0, 0, 0, 0)
    )
    kernel, block = select_moe_kernel(
        mode,
        x.shape[0],
        topk_ids.shape[1],
        w1.shape[0],
        qweight_type,
        qweight_type2,
        vec,
        mmq,
        *fast,
    )
    # unless we decent expert reuse we are better off running moe_vec kernel
    if (
        qweight_type2 in MMQ_QUANT_TYPES
        and qweight_type in MMQ_QUANT_TYPES
        and x.shape[0] > 64
        and not mmq
    ):
        num_tokens, _ = x.shape
        E, N, _ = w1.shape
        top_k = topk_ids.shape[1]
        BLOCK_SIZE = ggml_moe_get_block_size(qweight_type)

        # Alignment reads flat IDs. Preserve logical order for strided route tensors.
        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids.contiguous(), BLOCK_SIZE, E, pad_expert_ids=_is_cuda
        )
        if _is_musa and not native_musa:
            # Released MMQ kernels inspect a slack block before their bound check.
            block_starts = (
                torch.arange(expert_ids.numel(), device=expert_ids.device) * BLOCK_SIZE
            )
            expert_ids.masked_fill_(block_starts >= num_tokens_post_padded, -1)
        out = (mmq_up or ggml_moe_a8)(
            x,
            w1,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            qweight_type,
            N,
            top_k,
            num_tokens,
        )
        out = act(out, routed=True)
        out = (mmq_down or ggml_moe_a8)(
            out,
            w2,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            qweight_type2,
            w2.shape[1],
            1,
            num_tokens * top_k,
        )
        # TODO(FlamingoPg): maybe we can use moe_sum_reduce here?
        out_hidden_states = sum_expert_outputs(out)
    elif kernel in ("mmq", "wide", "staged", "run", "vecm"):
        # the routes grouped per expert in blocks: the batched MoE MMQ kernels
        # (kernels/ops/moe/gguf_moe_mmq.py; the wide-block kernel, the staged kernel
        # and its run form give the 16-route kernel's bits) and the multi-route vector
        # kernel (the vector kernel's bits per route)
        num_tokens, _ = x.shape
        E, N, _ = w1.shape
        top_k = topk_ids.shape[1]
        ids = (
            topk_ids.contiguous()
            if topk_ids.dtype == torch.int32
            else topk_ids.clamp_min(-1).to(torch.int32).contiguous()
        )
        aligned = moe_align_block_size(ids, block, E, pad_expert_ids=True)
        if kernel == "mmq":
            project = gguf_moe_mmq
            extra = {}
        else:
            # These write the rows of the active routes only and their outputs are not
            # zero-filled: the row of a route with a negative id is undefined after
            # each projection. Nothing reads it: a projection gathers the rows of its
            # routes, and the sum takes or writes zero for such a route without reading.
            extra = {"zero_init": False}
            if kernel == "vecm":
                project = gguf_moe_vec_multi
                extra["lanes"] = envs.SGLANG_GGUF_MOE_VECM_LANES.get()
            elif kernel == "wide":
                project = gguf_moe_mmq_wide
            else:
                project = gguf_moe_mmq_staged
                if kernel == "run":
                    extra["run"] = fast[3]
        out = project(
            x, w1, *aligned, qweight_type, N, top_k, num_tokens, block, **extra
        )
        out = act(out, routed=True)
        out = project(
            out,
            w2,
            *aligned,
            qweight_type2,
            w2.shape[1],
            1,
            num_tokens * top_k,
            block,
            **extra,
        )
        out_hidden_states = sum_expert_outputs(out, None if mode == "legacy" else ids)
    elif vec:
        num_tokens, _ = x.shape
        E, N, _ = w1.shape
        top_k = topk_ids.shape[1]

        if _is_cuda or native_musa:
            # The vector ABI reads compact int32 IDs. Normal routes keep their
            # storage; exceptional int64 routes canonicalize negative IDs.
            safe_ids = (
                topk_ids.contiguous()
                if topk_ids.dtype == torch.int32
                else topk_ids.clamp_min(-1).to(torch.int32).contiguous()
            )
        else:
            # Older vector kernels form weight addresses before checking -1.
            safe_ids = topk_ids.clamp_min(0)
        if num_tokens * top_k > GGUF_MOE_VEC_MAX_ROUTES:
            # past the kernel's grid (a prefill that no MMQ kernel serves: an ik
            # type next to a type without MMQ, ggml's i-quants alone): runs of tokens
            step = GGUF_MOE_VEC_MAX_ROUTES // top_k
            parts = []
            for start in range(0, num_tokens, step):
                end = min(num_tokens, start + step)
                part_ids = safe_ids[start:end].contiguous()
                part = ggml_moe_a8_vec(
                    x[start:end], w1, part_ids, top_k, qweight_type, N, end - start
                )
                part = act(part, routed=True)
                parts.append(
                    ggml_moe_a8_vec(
                        part,
                        w2,
                        part_ids,
                        1,
                        qweight_type2,
                        w2.shape[1],
                        (end - start) * top_k,
                    )
                )
            out = torch.cat(parts)
        else:
            out = ggml_moe_a8_vec(x, w1, safe_ids, top_k, qweight_type, N, num_tokens)
            out = act(out, routed=True)

            out = ggml_moe_a8_vec(
                out, w2, safe_ids, 1, qweight_type2, w2.shape[1], num_tokens * top_k
            )
        out_hidden_states = sum_expert_outputs(
            out, None if mode == "legacy" else safe_ids
        )
    else:
        logger.warning_once(
            "There is no support for fast MoE kernel "
            "for current quantization method. "
            "Falling back to slow implementation. "
        )
        out_hidden_states = torch.empty_like(x)
        for tok, (w, idx) in enumerate(zip(topk_weights, topk_ids)):
            inp = x[tok].reshape((1,) + x.shape[1:])
            current_hidden_state = None
            for ww, ii in zip(w, idx):
                if ii < 0:
                    continue
                expert_up = w1[ii]

                out = fused_mul_mat_gguf(inp, expert_up, qweight_type)
                out = act(out)

                expert_down = w2[ii]
                current_state = fused_mul_mat_gguf(
                    out, expert_down, qweight_type2
                ).mul_(ww)
                if current_hidden_state is None:
                    current_hidden_state = current_state
                else:
                    current_hidden_state.add_(current_state)
            if current_hidden_state is None:
                out_hidden_states[tok].zero_()
            else:
                out_hidden_states[tok] = current_hidden_state
    return out_hidden_states


def apply_gguf_embedding(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qweight_type: int,
    hidden_size: int,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if qweight_type in UNQUANTIZED_TYPES:
        return torch.embedding(qweight, x)
    elif qweight_type in DEQUANT_TYPES:
        block_size, type_size = gguf.GGML_QUANT_SIZES[qweight_type]
        x_flat = x.flatten()
        assert hidden_size == qweight.shape[1] // type_size * block_size
        quant = torch.index_select(qweight, dim=0, index=x_flat)
        dequant = ggml_dequantize(
            quant, qweight_type, hidden_size, x_flat.shape[0], dtype
        )
        return dequant.view(*x.shape, hidden_size)
    elif qweight_type in JIT_DEQUANT_TYPES:
        # only the looked-up rows are dequantized, into a tensor of their own
        x_flat = x.flatten()
        assert hidden_size == gguf_dequantize_columns(qweight_type, qweight.shape[1])
        quant = torch.index_select(qweight, dim=0, index=x_flat)
        dequant = gguf_dequantize(quant, qweight_type, dtype or torch.float16)
        return dequant.view(*x.shape, hidden_size)
    else:
        qweight_type = WeightType(qweight_type)
        raise NotImplementedError(f"Unsupported GGUF quantization type: {qweight_type}")


def _type_name(qweight_type: int) -> str:
    # imported here: the loader package imports this one
    from sglang.srt.model_loader.gguf_ik import resolve_type

    return resolve_type(int(qweight_type)).name


def _part_types(layer: torch.nn.Module) -> list:
    """The types of the parts of a merged layer (none for another layer)."""
    types = getattr(layer.qweight_type, "shard_weight_type", None) or {}
    return [types[idx] for idx in _ordered_gguf_shard_ids(list(types))]


def _stored_parts(layer: torch.nn.Module) -> str:
    types = ", ".join(_type_name(t) for t in _part_types(layer))
    return f"the parts of {getattr(layer, 'prefix', None) or layer} are {types}"


def _merged_ik_type(layer: torch.nn.Module) -> Optional[int]:
    """The ik type of a merged layer (QKV, gate and up, ...) whose shards can be
    multiplied as one matrix, else None.

    That holds when every shard has the same ik type and its packed rows fill the
    padded width (no padding bytes), and the shards lie in their output order
    without a gap: the padded matrix is then a valid packed matrix of that type,
    and each of its output rows is the same dot product as in the shard's own
    call. Mixed types keep one call a shard, and so does a classic type while the
    tensor-core kernels do not serve it (SGLANG_GGUF_CLASSIC_MMQ=legacy, a GPU
    older than sm_80).
    """
    qweight = layer.qweight
    offsets = getattr(qweight, "shard_offset_map", None)
    shard_types = getattr(layer.qweight_type, "shard_weight_type", {})
    shard_id = getattr(qweight, "shard_id", None)
    if not offsets or not shard_id or isinstance(qweight, UninitializedParameter):
        return None
    types = {shard_types.get(idx) for idx in shard_id}
    if len(types) != 1:
        return None
    qweight_type = next(iter(types))
    if (
        qweight_type not in JIT_DEQUANT_TYPES
        and qweight_type not in classic_mmq_types()
    ):
        return None
    cursor = 0
    for idx in _ordered_gguf_shard_ids(shard_id):
        start, end, size = offsets[idx]
        if start != cursor or size != qweight.shape[1]:
            return None
        cursor = end
    if cursor != qweight.shape[0]:
        return None
    return int(qweight_type)


def _register_gguf_linear_weights(
    layer: torch.nn.Module,
    input_size_per_partition: int,
    output_partition_sizes: list[int],
    extra_weight_attrs: dict[str, Any],
) -> None:
    output_size_per_partition = sum(output_partition_sizes)

    tensor_shape = (output_size_per_partition, input_size_per_partition)
    qweight = GGUFUninitializedParameter(requires_grad=False)
    set_weight_attrs(
        qweight,
        {
            "input_dim": 1,
            "output_dim": 0,
            "tensor_shape": tensor_shape,
            "is_gguf_weight": True,
            "data_container": [],
            "shard_id": [],
            "shard_id_map": {},
        },
    )
    set_weight_attrs(qweight, extra_weight_attrs)
    layer.register_parameter("qweight", qweight)

    qweight_type = Parameter(
        torch.empty(len(output_partition_sizes), dtype=torch.uint8),
        requires_grad=False,
    )
    set_weight_attrs(
        qweight_type,
        {
            "is_gguf_weight_type": True,
            "weight_type": 0,
            "shard_weight_type": {},
            "ignore_warning": True,
        },
    )
    set_weight_attrs(qweight_type, extra_weight_attrs)
    layer.register_parameter("qweight_type", qweight_type)


class GGUFLinearMethod(LinearMethodBase):
    """Linear method for GGUF.

    Args:
        quant_config: The GGUF quantization config.
    """

    def __init__(self, quant_config: GGUFConfig):
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        self.params_dtype = params_dtype
        _register_gguf_linear_weights(
            layer, input_size_per_partition, output_partition_sizes, extra_weight_attrs
        )

    def process_weights_after_loading(self, layer: torch.nn.Module):
        qweight_type = layer.qweight_type.weight_type
        if not (
            qweight_type in UNQUANTIZED_TYPES
            or qweight_type in DEQUANT_TYPES
            or qweight_type in JIT_DEQUANT_TYPES
        ):
            qweight_type = WeightType(qweight_type)
            raise ValueError(
                f"Unsupported GGUF quantization type {qweight_type} in layer {layer}."
            )
        for part_type in _part_types(layer):
            if not (
                part_type in UNQUANTIZED_TYPES
                or part_type in DEQUANT_TYPES
                or part_type in JIT_DEQUANT_TYPES
            ):
                raise ValueError(
                    f"GGUF: {_stored_parts(layer)}, and there is no kernel for "
                    f"{_type_name(part_type)}."
                )
        # For MergedColumnParallelLinear and QKVParallelLinear, we need to
        # materialize the padded weight parameter for CUDA Graph compatibility.
        self._create_padded_weight_param(layer)
        layer.gguf_merged_type = _merged_ik_type(layer)
        # FP4 / FP8 layers on the native Marlin kernels (gguf_native_bridge)
        from sglang.srt.layers.quantization.gguf_native_bridge import attach_dense

        dtype = getattr(self, "params_dtype", None) or torch.get_default_dtype()
        if not isinstance(self, GGUFEmbeddingMethod) and attach_dense(layer, dtype):
            return
        self._prepare_jit_dequant(layer)

    def _prepare_jit_dequant(self, layer: torch.nn.Module):
        """Build the dequantize kernels of this layer's ik types and size the
        scratch buffer for its weights, before any forward or graph capture."""
        qweight = layer.qweight
        if isinstance(qweight, UninitializedParameter):
            return
        shard_types = getattr(layer.qweight_type, "shard_weight_type", {})
        offsets = getattr(qweight, "shard_offset_map", None)
        if shard_types and offsets:
            tensors = [
                (shard_types[idx], end - start, size)
                for idx, (start, end, size) in offsets.items()
            ]
        else:
            tensors = [
                (layer.qweight_type.weight_type, qweight.shape[0], qweight.shape[-1])
            ]
        merged = getattr(layer, "gguf_merged_type", None)
        if merged is not None:
            # multiplied in one call (apply): the scratch holds the whole matrix
            tensors.append((merged, qweight.shape[0], qweight.shape[-1]))
        dtype = getattr(self, "params_dtype", None) or torch.get_default_dtype()
        if _is_cuda:
            # the dense vector kernel a decode-size batch runs on, of the ik types on
            # their kernels and of ggml's own types: the first forward compiles nothing
            types = {int(t[0]) for t in tensors}
            gguf_vec_rows_prepare(
                dtype, types & (native_vec_types() | MMVQ_QUANT_TYPES)
            )
        # the batched MMQ kernel of the classic types a larger batch runs on
        for qweight_type in sorted({int(t[0]) for t in tensors} & classic_mmq_types()):
            gguf_mmq_matmul_prepare(dtype, qweight_type)
        # Past its limit there a classic type dequantises into the shared scratch: a
        # linear layer's matrix that the scratch can hold whole sizes it now, before
        # any graph capture, so that the call allocates nothing. An embedding table
        # reserves nothing (an output head past its limit keeps the batched kernel
        # unless the scratch already holds it), nor does a matrix larger than
        # SGLANG_GGUF_DEQUANT_SCRATCH_MB.
        # (a merged layer multiplies its whole matrix in one call: that one only)
        classic = [
            t
            for t in (tensors[-1:] if merged is not None else tensors)
            if t[0] not in JIT_DEQUANT_TYPES and _classic_dequant_limit(t[0])
        ]
        if classic:
            gguf_dequantize_warmup(
                dtype,
                {t[0] for t in classic} & set(GGUF_DEQUANTIZE_CLASSIC_TYPES),
            )
        if not isinstance(self, GGUFEmbeddingMethod):
            for qweight_type, rows, row_bytes in classic:
                if _classic_dequant_fits(qweight_type, rows, row_bytes, dtype):
                    gguf_dequantize_reserve(
                        qweight.device,
                        dtype,
                        rows,
                        gguf_dequantize_columns(qweight_type, row_bytes),
                    )
        tensors = [t for t in tensors if t[0] in JIT_DEQUANT_TYPES]
        if not tensors:
            return
        gguf_dequantize_warmup(dtype, [t[0] for t in tensors])
        # the MoE vector kernel of the types that have one, which a dense layer runs
        # only with SGLANG_GGUF_VEC_ROWS_PER_PASS=0 (else the dense vector kernel built
        # above): a decode batch compiles nothing
        if _is_cuda and gguf_vec_rows_per_pass() == 0:
            for qweight_type in sorted({t[0] for t in tensors} & native_vec_types()):
                _jit_gguf_moe_vec_module(dtype, int(qweight_type))
        # and the batched MMQ kernel of the types a larger batch runs on
        for qweight_type in sorted({t[0] for t in tensors} & native_dense_mmq_types()):
            if native_dense_mmq_max_rows(qweight_type) > 0:
                gguf_mmq_matmul_prepare(dtype, int(qweight_type))
        # An embedding table is sized too: a tied output head multiplies with it. A
        # matrix whose every batch runs a kernel of its own is never dequantised
        # whole: it reserves nothing (a call the kernels refuse sizes the scratch
        # then).
        for qweight_type, rows, row_bytes in tensors:
            if row_bytes == qweight.shape[-1] and native_kernels_cover(
                qweight, qweight_type
            ):
                continue
            gguf_dequantize_reserve(
                qweight.device,
                dtype,
                rows,
                gguf_dequantize_columns(qweight_type, row_bytes),
            )

    def _create_padded_weight_param(self, layer: torch.nn.Module):
        """Create padded weight parameter for GGUF MergedLinear layer."""
        qweight = layer.qweight
        shard_id_map = qweight.shard_id_map
        shard_id = qweight.shard_id
        if len(data_container := qweight.data_container) > 1:
            dtype = {data.dtype for data in data_container}
            if len(dtype) != 1:
                raise ValueError(
                    f"GGUF: {_stored_parts(layer)}: a merged layer holds packed "
                    "rows or one unquantised type, not a mix."
                )
            dtype = next(iter(dtype))
            # concat dim0 and pad dim1
            padded_side = max(x.size(1) for x in data_container)
            concat_side = sum(x.size(0) for x in data_container)
            # Pad the quantized weights to dense tensor, and create a map
            # with the location of each shard in the padded tensor.
            padded_data = torch.zeros(
                (concat_side, padded_side), dtype=dtype, device=qweight.device
            )
            # (dim0_start, dim0_end, dim1_size)
            shard_offset_map = dict[str, tuple[int, int, int]]()
            ordered_shard_ids = _ordered_gguf_shard_ids(shard_id)
            cursor = 0
            for idx in ordered_shard_ids:
                id_in_container = shard_id_map[idx]
                start = cursor
                end = start + data_container[id_in_container].size(0)
                size = data_container[id_in_container].size(1)
                padded_data[start:end, :size] = data_container[id_in_container]
                shard_offset_map[idx] = (start, end, size)
                cursor = end
            qweight.data_container.clear()
            padded_param = Parameter(padded_data, requires_grad=False)
            set_weight_attrs(padded_param, vars(qweight))
            padded_param.shard_id = ordered_shard_ids
            set_weight_attrs(padded_param, {"shard_offset_map": shard_offset_map})
            layer.register_parameter("qweight", padded_param)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        input_index = getattr(layer, "gguf_input_index", None)
        if input_index is not None:
            # The packed columns kept the file's order (a quant block spans
            # several groups the model reorders, see gguf_name_maps.py), so
            # the input is gathered into that order instead.
            x = x.index_select(-1, input_index)
        shard_id = layer.qweight.shard_id
        rotation = getattr(layer, "gguf_hadamard", None)
        if rotation is not None:
            # weights stored Hadamard-rotated (prism.hadamard): rotate the input
            x = rotation.rotate_input(x)

        merged_type = getattr(layer, "gguf_merged_type", None)
        native = getattr(layer, "gguf_native", None)
        if native is not None:  # an FP4 / FP8 layer on Marlin (gguf_native_bridge)
            return native.apply(x, bias)
        if merged_type is not None:
            # shards of one ik type, each the padded width: the packed matrix is
            # one matrix of that type, and one call gives the concatenated output
            out = fused_mul_mat_gguf(x, layer.qweight, merged_type)
        elif shard_id:
            # dequantize shard weights respectively
            shard_id = _ordered_gguf_shard_ids(shard_id)
            qweight = layer.qweight
            result = []
            for idx in shard_id:
                start, end, offset = layer.qweight.shard_offset_map[idx]
                qweight_type = layer.qweight_type.shard_weight_type[idx]
                result.append(
                    fused_mul_mat_gguf(
                        x, qweight[start:end, :offset].contiguous(), qweight_type
                    )
                )
            out = torch.cat(result, axis=1)
        else:
            qweight = layer.qweight
            qweight_type = layer.qweight_type.weight_type
            out = fused_mul_mat_gguf(x, qweight, qweight_type)
        if bias is not None:
            out.add_(bias)
        return out


class GGUFMoEMethod(FusedMoEMethodBase):
    """MoE method for GGUF.

    Args:
        quant_config: The GGUF quantization config.
    """

    # GGUF applies the routing weights during the final expert reduction.
    fuse_routed_scaling_factor_in_topk = True

    def __init__(self, quant_config: GGUFConfig):
        self.quant_config = quant_config
        self._run_experts = fused_moe_gguf

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        tensor_shape = (num_experts, 2 * intermediate_size_per_partition, hidden_size)
        # gate up proj
        w13_qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            w13_qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
            },
        )
        set_weight_attrs(w13_qweight, extra_weight_attrs)
        layer.register_parameter("w13_qweight", w13_qweight)

        w13_qweight_type = Parameter(
            torch.empty(1, dtype=torch.uint8), requires_grad=False
        )
        set_weight_attrs(
            w13_qweight_type,
            {"is_gguf_weight_type": True, "weight_type": 0, "ignore_warning": True},
        )
        set_weight_attrs(w13_qweight_type, extra_weight_attrs)
        layer.register_parameter("w13_qweight_type", w13_qweight_type)

        tensor_shape = (num_experts, intermediate_size_per_partition, hidden_size)
        # gate down proj
        w2_qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            w2_qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
            },
        )
        set_weight_attrs(w2_qweight, extra_weight_attrs)
        layer.register_parameter("w2_qweight", w2_qweight)

        w2_qweight_type = Parameter(
            torch.empty(1, dtype=torch.uint8), requires_grad=False
        )
        set_weight_attrs(
            w2_qweight_type,
            {"is_gguf_weight_type": True, "weight_type": 0, "ignore_warning": True},
        )

        set_weight_attrs(w2_qweight_type, extra_weight_attrs)
        layer.register_parameter("w2_qweight_type", w2_qweight_type)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Build the MoE kernels of the layer's types that have them, before any
        forward or graph capture: the ik types' vector and MMQ kernels, the MMQ
        kernel of the classic types the tensor-core kernels serve when every
        projection of the layer runs on it, and every kernel fused_moe_gguf can take
        for the layer at some batch size (moe_kernels_in_use: the vector kernels of
        both types, the multi-route vector kernel, the staged or the wide-block MMQ
        kernel, the staged kernel's run form, the one-launch sum), with the alignment
        that groups the routes per expert in front of every kernel but the vector
        kernel, and the activation. The packed widths are known here, so the padding
        an sgl_kernel MMQ projection needs is chosen once too (select_gguf_moe)."""
        layer.materialize_gguf_weights()
        if isinstance(layer.w13_qweight, UninitializedParameter) or isinstance(
            layer.w2_qweight, UninitializedParameter
        ):
            return
        self._run_experts = select_gguf_moe(
            layer.w13_qweight,
            layer.w2_qweight,
            layer.w13_qweight_type.weight_type,
            layer.w2_qweight_type.weight_type,
        )
        types = set()
        weights = []
        for name in ("w13", "w2"):
            param = getattr(layer, f"{name}_qweight_type", None)
            if param is not None:
                qweight_type = int(getattr(param, "weight_type", 0))
                types.add(qweight_type)
                weights.append((qweight_type, getattr(layer, f"{name}_qweight", None)))
        qweight = getattr(layer, "w13_qweight", None)
        if qweight is None or isinstance(qweight, UninitializedParameter):
            return
        if not qweight.is_cuda:
            return
        dtype = torch.bfloat16
        # experts all MXFP4 or FP8: the Marlin MoE kernel (gguf_native_bridge)
        from sglang.srt.layers.quantization.gguf_native_bridge import attach_moe

        if attach_moe(layer, dtype):
            return
        for qweight_type in sorted(types & native_vec_types()):
            # the op's own spelling of the call (rows per CTA by the switch): one
            # cached module for the build here and the first forward
            _jit_gguf_moe_vec_module(dtype, qweight_type, None)
        # the 16-route MoE MMQ kernel, which the earlier launches run above 64 tokens,
        # when every projection's type has one there: an ik type, or a classic type
        # with experts of whole 256-value steps
        classic = classic_mmq_types()
        if classic and types & classic:
            classic = frozenset(
                t
                for t in types & classic
                if all(
                    w is not None
                    and not isinstance(w, UninitializedParameter)
                    and _classic_whole_steps(w, t)
                    for u, w in weights
                    if u == t
                )
            )

        def prepare_alignment() -> None:
            # moe_align_block_size as fused_moe_gguf calls it, for any number of routes
            moe_align_prepare(
                torch.int32,
                qweight.shape[0] + 1,
                device_index=qweight.get_device(),
                pad_expert_ids=True,
            )

        activation_module(dtype, fast_math=True)  # the SiLU between the projections
        if types and types <= native_mmq_types() | classic:
            for qweight_type in sorted(types):
                _jit_gguf_moe_mmq_module(
                    dtype, qweight_type, gguf_moe_mmq_block_size(qweight_type)
                )
            prepare_alignment()
        elif types and types <= MMQ_QUANT_TYPES:
            prepare_alignment()  # the wheel's MMQ kernel, above 64 tokens
        mode = moe_kernel_mode()
        w2 = getattr(layer, "w2_qweight", None)
        if (
            mode == "legacy"
            or len(weights) != 2
            or w2 is None
            or isinstance(w2, UninitializedParameter)
        ):
            return
        (w13_type, _), (w2_type, _) = weights
        # a batch's load, and with it its kernel, follows from the routes of a token
        top_k = getattr(layer, "top_k", None)
        if not top_k:
            if any(moe_native_kernels(qweight, w2, w13_type, w2_type, 1)):
                logger.warning_once(
                    f"{type(layer).__name__} has GGUF experts and no top_k: the "
                    "kernels its batches take are not built at load, the first batch "
                    "that takes one compiles it."
                )
            return
        experts = qweight.shape[0]
        served = {moe_native_kernels(qweight, w2, w13_type, w2_type, top_k)}
        if mode == "auto":
            # A batch of more routes than the int32 offsets of a classic type's MMQ
            # launcher hold leaves the MMQ kernels (_classic_mmq_serves): what it takes
            # then is built too. For IQ2_XXS and IQ2_XS, on MMQ from the load the
            # multi-route kernel starts at, no smaller batch takes that kernel. (A
            # kernel named by the switch has no other to fall back to.)
            served.add(
                moe_native_kernels(
                    qweight, w2, w13_type, w2_type, _CLASSIC_MMQ_MAX_INDEX + 1
                )
            )
        fast = {
            native: moe_fast_kernels(qweight, w2, w13_type, w2_type, *native)
            for native in served
        }
        run = max(numbers[3] for numbers in fast.values())
        in_use = frozenset().union(
            *(
                moe_kernels_in_use(
                    mode, top_k, experts, w13_type, w2_type, *native, *numbers
                )
                for native, numbers in fast.items()
            )
        )
        for kernel, block in sorted(in_use):
            for qweight_type in sorted(types):
                if kernel == "vec":
                    _jit_gguf_moe_vec_module(dtype, qweight_type, None)
                elif kernel == "vecm":
                    _jit_gguf_moe_vec_multi_module(
                        dtype,
                        qweight_type,
                        block,
                        GGUF_MOE_VEC_MULTI_DEFAULT_ROWS,
                        True,
                    )
                elif kernel == "staged":
                    _jit_gguf_moe_mmq_staged_module(dtype, qweight_type, block)
                elif kernel == "run":
                    _jit_gguf_moe_mmq_staged_run_module(dtype, qweight_type, block, run)
                elif kernel == "wide":
                    _jit_gguf_moe_mmq_wide_module(dtype, qweight_type, block, True)
                elif kernel == "mmq":
                    _jit_gguf_moe_mmq_module(dtype, qweight_type, block)
        if any(block for _, block in in_use):
            prepare_alignment()
        if gguf_moe_cold_sum_serves(dtype, top_k):
            _jit_gguf_moe_cold_sum_module(dtype, top_k, True, False)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        assert self.moe_runner_config.activation == "silu", (
            "Only SiLU activation is supported."
        )

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output

        moe_runner_config = self.moe_runner_config

        topk_weights, topk_ids, _ = topk_output
        native = getattr(layer, "gguf_native_moe", None)
        if native is not None:  # FP4 / FP8 experts on Marlin (gguf_native_bridge)
            out = native.apply(x, topk_weights, topk_ids)
            return StandardCombineInput(hidden_states=out)
        output = self._run_experts(
            x=x,
            w1=layer.w13_qweight,
            w2=layer.w2_qweight,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            qweight_type=layer.w13_qweight_type.weight_type,
            qweight_type2=layer.w2_qweight_type.weight_type,
            activation=moe_runner_config.activation,
        )
        return StandardCombineInput(hidden_states=output)


class GGUFEmbeddingMethod(GGUFLinearMethod):
    """Embedding method for GGUF.

    Args:
        quant_config: The GGUF quantization config.
    """

    def embedding(self, layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        qweight = layer.qweight
        qweight_type = layer.qweight_type.weight_type
        hidden_size = qweight.tensor_shape[1]
        rotation = getattr(layer, "gguf_hadamard", None)
        if rotation is not None:
            # rows stored Hadamard-rotated (prism.hadamard): looked up in fp32
            # and turned back
            rows = rotation.lookup(x, qweight, qweight_type, hidden_size)
            return rotation.unrotate_rows(rows).to(self.params_dtype)

        return apply_gguf_embedding(
            x, qweight, qweight_type, hidden_size, dtype=self.params_dtype
        )


class GGUFUninitializedParameter(UninitializedParameter):
    cls_to_become = Parameter
    data_container: list[torch.Tensor]


# =============================================================================
# NPU-specific implementations for Ascend hardware
# =============================================================================
def ggml_dequantize_ascend(
    qweight: torch.Tensor,
    qweight_type: int,
    rows: int,
    cols: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize GGML quantized weights for NPU.

    Uses gguf library's reference implementation which supports all GGML formats
    and is guaranteed to be correct. The dequantization runs on CPU during model
    loading, then the dequantized weights are transferred to NPU for inference.
    """

    # Move to CPU for dequantization using gguf library
    qweight_cpu = qweight.cpu().numpy()

    # Use gguf library's dequantize (supports all GGML formats)
    dequant_np = gguf_dequantize(qweight_cpu, qweight_type)

    # Convert to torch and move to target device
    result = torch.from_numpy(dequant_np).to(dtype=dtype, device=qweight.device)
    result = result.reshape(rows, cols)

    return result


class GGUFLinearAscendMethod(LinearMethodBase):
    """Linear method for GGUF on Ascend NPU."""

    def __init__(self, quant_config: GGUFConfig):
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        self.params_dtype = params_dtype
        _register_gguf_linear_weights(
            layer, input_size_per_partition, output_partition_sizes, extra_weight_attrs
        )

    def process_weights_after_loading(self, layer: torch.nn.Module):
        qweight_type = layer.qweight_type.weight_type
        if not (qweight_type in UNQUANTIZED_TYPES or qweight_type in DEQUANT_TYPES):
            raise ValueError(
                f"Unsupported GGUF quantization type {WeightType(qweight_type)} in layer."
            )
        self._create_padded_weight_param(layer)
        # Pre-dequantize weights for faster inference
        self._pre_dequantize_weights(layer)

    def _create_padded_weight_param(self, layer: torch.nn.Module):
        """Create padded weight parameter for GGUF MergedLinear layer."""
        qweight = layer.qweight
        shard_id_map = qweight.shard_id_map
        shard_id = qweight.shard_id
        if len(data_container := qweight.data_container) > 1:
            dtype = {data.dtype for data in data_container}
            assert len(dtype) == 1
            dtype = next(iter(dtype))
            padded_side = max(x.size(1) for x in data_container)
            concat_side = sum(x.size(0) for x in data_container)
            padded_data = torch.zeros(
                (concat_side, padded_side), dtype=dtype, device=qweight.device
            )
            shard_offset_map = dict[str, tuple[int, int, int]]()
            for idx in shard_id:
                id_in_container = shard_id_map[idx]
                start = sum(x.size(0) for x in data_container[:id_in_container])
                end = start + data_container[id_in_container].size(0)
                size = data_container[id_in_container].size(1)
                padded_data[start:end, :size] = data_container[id_in_container]
                shard_offset_map[idx] = (start, end, size)
            qweight.data_container.clear()
            padded_param = Parameter(padded_data, requires_grad=False)
            set_weight_attrs(padded_param, vars(qweight))
            set_weight_attrs(padded_param, {"shard_offset_map": shard_offset_map})
            layer.register_parameter("qweight", padded_param)

    def _pre_dequantize_weights(self, layer: torch.nn.Module):
        """Pre-dequantize GGML weights to FP16 for faster inference.

        This eliminates runtime dequantization overhead at the cost of more memory.
        """
        qweight = layer.qweight
        qweight_type = layer.qweight_type.weight_type

        if qweight_type in UNQUANTIZED_TYPES and qweight.dtype in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            layer.dequantized_weight = qweight
            return

        shard_id = getattr(qweight, "shard_id", None)
        has_shard_offset = hasattr(qweight, "shard_offset_map")

        if shard_id and has_shard_offset:
            # Handle sharded weights (QKV merged)
            shard_id = ["q", "k", "v"] if "q" in shard_id else shard_id
            dequant_shards = []
            for idx in shard_id:
                start, end, offset = qweight.shard_offset_map[idx]
                shard_qtype = layer.qweight_type.shard_weight_type[idx]
                shard_data = qweight[start:end, :offset].contiguous()

                block_size, type_size = gguf.GGML_QUANT_SIZES[shard_qtype]
                shape = (
                    shard_data.shape[0],
                    shard_data.shape[1] // type_size * block_size,
                )
                dequant = ggml_dequantize_ascend(
                    shard_data, shard_qtype, *shape, self.params_dtype
                )
                dequant_shards.append(dequant)

            dequant_weight = torch.cat(dequant_shards, dim=0)
        else:
            # Handle single weight
            block_size, type_size = gguf.GGML_QUANT_SIZES[qweight_type]
            shape = (qweight.shape[0], qweight.shape[1] // type_size * block_size)
            dequant_weight = ggml_dequantize_ascend(
                qweight, qweight_type, *shape, self.params_dtype
            )

        layer.dequantized_weight = dequant_weight

        if hasattr(layer, "qweight"):
            del layer.qweight
        if hasattr(layer, "qweight_type"):
            del layer.qweight_type

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Use pre-dequantized weight (always available after process_weights_after_loading)
        weight = layer.dequantized_weight
        out = x @ weight.T
        if bias is not None:
            out.add_(bias)
        return out


class GGUFMoEAscendMethod(FusedMoEMethodBase):
    """MoE method for GGUF on Ascend NPU."""

    def __init__(self, quant_config: GGUFConfig):
        self.quant_config = quant_config
        self.w13_kernel = NPUUnquantMoEMethod()
        self.w2_kernel = NPUUnquantMoEMethod()

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        tensor_shape = (num_experts, 2 * intermediate_size_per_partition, hidden_size)
        w13_qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            w13_qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
            },
        )
        set_weight_attrs(w13_qweight, extra_weight_attrs)
        layer.register_parameter("w13_qweight", w13_qweight)

        w13_qweight_type = Parameter(
            torch.empty(1, dtype=torch.uint8), requires_grad=False
        )
        set_weight_attrs(
            w13_qweight_type,
            {"is_gguf_weight_type": True, "weight_type": 0, "ignore_warning": True},
        )
        set_weight_attrs(w13_qweight_type, extra_weight_attrs)
        layer.register_parameter("w13_qweight_type", w13_qweight_type)

        tensor_shape = (num_experts, intermediate_size_per_partition, hidden_size)
        w2_qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            w2_qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
            },
        )
        set_weight_attrs(w2_qweight, extra_weight_attrs)
        layer.register_parameter("w2_qweight", w2_qweight)

        w2_qweight_type = Parameter(
            torch.empty(1, dtype=torch.uint8), requires_grad=False
        )
        set_weight_attrs(
            w2_qweight_type,
            {"is_gguf_weight_type": True, "weight_type": 0, "ignore_warning": True},
        )
        set_weight_attrs(w2_qweight_type, extra_weight_attrs)
        layer.register_parameter("w2_qweight_type", w2_qweight_type)

        # Store params_dtype for pre-dequantization
        self.params_dtype = params_dtype

    def process_weights_after_loading(self, layer: torch.nn.Module):
        """Pre-dequantize MoE weights to FP16 for faster inference."""

        if hasattr(layer, "materialize_gguf_weights"):
            layer.materialize_gguf_weights()

        # Check if weights are actually loaded (not still UninitializedParameter/empty)
        w13_qweight = layer.w13_qweight
        w13_qtype = layer.w13_qweight_type.weight_type

        # Pre-dequantize w13 weights (gate+up projections)
        if w13_qtype not in UNQUANTIZED_TYPES:
            num_experts = w13_qweight.shape[0]
            w13_dequant_list = []

            block_size, type_size = gguf.GGML_QUANT_SIZES[w13_qtype]

            for e in range(num_experts):
                qweight_cpu = w13_qweight[e].cpu().numpy()
                rows = w13_qweight[e].shape[0]
                cols = w13_qweight[e].shape[1] // type_size * block_size

                dequant_np = gguf_dequantize(qweight_cpu.flatten(), w13_qtype)
                dequant = (
                    torch.from_numpy(dequant_np)
                    .to(dtype=self.params_dtype, device=w13_qweight.device)
                    .reshape(rows, cols)
                    .contiguous()
                )
                w13_dequant_list.append(dequant)

            w13_full = torch.stack(w13_dequant_list, dim=0)
            layer.register_buffer(
                "w13_dequant", npu_format_cast(w13_full), persistent=False
            )
        else:
            layer.register_buffer(
                "w13_dequant", npu_format_cast(w13_qweight.data), persistent=False
            )

        # Pre-dequantize w2 weights (down projection)
        w2_qweight = layer.w2_qweight
        w2_qtype = layer.w2_qweight_type.weight_type

        if w2_qtype not in UNQUANTIZED_TYPES:
            num_experts = w2_qweight.shape[0]
            w2_dequant_list = []

            block_size, type_size = gguf.GGML_QUANT_SIZES[w2_qtype]

            for e in range(num_experts):
                qweight_cpu = w2_qweight[e].cpu().numpy()
                rows = w2_qweight[e].shape[0]
                cols = w2_qweight[e].shape[1] // type_size * block_size

                dequant_np = gguf_dequantize(qweight_cpu.flatten(), w2_qtype)
                dequant = (
                    torch.from_numpy(dequant_np)
                    .to(dtype=self.params_dtype, device=w2_qweight.device)
                    .reshape(rows, cols)
                    .contiguous()
                )
                w2_dequant_list.append(dequant)

            w2_full = torch.stack(w2_dequant_list, dim=0)

            layer.register_buffer(
                "w2_dequant", npu_format_cast(w2_full), persistent=False
            )
        else:
            layer.register_buffer(
                "w2_dequant", npu_format_cast(w2_qweight.data), persistent=False
            )

        if hasattr(layer, "w2_qweight"):
            del layer.w2_qweight
        if hasattr(layer, "w13_qweight"):
            del layer.w13_qweight

        # GGUF keeps full (non-intermediate-sharded) expert weights, so the
        # Ascend finalize has to all-gather the hidden dim on its own.
        from sglang.srt.hardware_backend.npu.moe import (
            standard_dispatch as ascend_dispatch,
        )

        ascend_dispatch.set_finalize_all_gather(layer)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        layer.w13_kernel = self.w13_kernel
        layer.w2_kernel = self.w2_kernel
        moe_runner_config.layer = layer
        moe_runner_config.use_tp_all_gather_activation = True
        self.moe_runner_config = moe_runner_config
        backend = get_moe_runner_backend()
        if backend.is_auto():
            backend = MoeRunnerBackend.ASCEND
        self.runner = MoeRunner(backend, moe_runner_config)

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.moe_runner.ascend import AscendQuantInfo

        quant_info = AscendQuantInfo(
            w13_weight=layer.w13_dequant,
            w2_weight=layer.w2_dequant,
            w13_weight_bias=getattr(layer, "w13_weight_bias", None),
            w2_weight_bias=getattr(layer, "w2_weight_bias", None),
            w13_scale_bias=getattr(layer, "w13_scale_bias", None),
            w2_scale_bias=getattr(layer, "w2_scale_bias", None),
        )
        return self.runner.run(dispatch_output, quant_info)


class GGUFEmbeddingAscendMethod(GGUFLinearAscendMethod):
    """Embedding method for GGUF on Ascend NPU."""

    def embedding(self, layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        return torch.embedding(layer.dequantized_weight, x)
