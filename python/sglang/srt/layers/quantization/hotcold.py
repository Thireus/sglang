# SPDX-License-Identifier: Apache-2.0
"""The cold tier of a DeepSeek-V4 hot/cold MoE layer: ggml-quantised experts.

``ColdGGUFExperts`` holds the layer's cold experts as packed ggml rows,
preallocated from the manifest (no lazy GGUF parameter, nothing to materialise):
``w13_qweight`` uint8 [C, 2·I, row_bytes(hidden)], gate rows then up rows, and
``w2_qweight`` uint8 [C, hidden, row_bytes(I)].

``cold_moe`` runs the routes whose cold id is >= 0 (every other route, the
padded ones included, gives exactly 0): gate/up projection, the clamped SwiGLU
(``swiglu_limit``, the same clamp the hot tier applies inside FlashInfer), down
projection, route weights, sum over top-k. On CUDA the projections are the
GGUF vector kernel or, above ``SGLANG_HOTCOLD_MMQ_MIN_TOKENS`` tokens, the MoE
MMQ kernel when it is built for the cold types (``SGLANG_HOTCOLD_COLD_KERNEL``
switches). A cold type that ``SGLANG_GGUF_NATIVE_TYPES`` takes off its kernels
is dequantised and multiplied expert by expert instead (eager only: a way to
compare the two paths, not to serve). An MMQ call on the staged kernel (a prefill) keeps the rows of the
cold routes only (``SGLANG_HOTCOLD_PREFILL_COMPACT``): same bits, a fraction of
the memory traffic, and no host read (the number of cold routes stays on the
device). Off CUDA the projections are a float reference that dequantises the
rows (IQ2_S through gguf-py); it is what the CPU tests run and it does not
reproduce the kernels' q8_1 activation rounding.
"""

from __future__ import annotations

import atexit
import functools
import logging
import os
import signal
import threading
from typing import Dict, Optional

import torch
from torch import nn
from torch.nn.parameter import Parameter

from sglang.srt.environ import envs
from sglang.srt.model_loader import fitq_matrix
from sglang.srt.model_loader.fitq_matrix import FITQ_COLD_TYPES
from sglang.srt.model_loader.gguf_ik.types import GGUF_NATIVE_IDS, native_served_ids
from sglang.srt.model_loader.hotcold_manifest import (
    COLD_NT_TYPES,
    check_cold_fitq,
    check_cold_nt_rows,
    cold_row_bytes,
)

logger = logging.getLogger(__name__)

# The vector kernel's grid limit: tokens * top_k <= 65535 (gguf_moe_vec.cuh).
VEC_MAX_ROWS = 65535

# check_kernels logs the cold tier's kernels once a process (a cold group's: once a
# process a type pair).
_KERNELS_LOGGED = False
_GROUP_KERNELS_LOGGED: set = set()
# check_kernels logs the groups' one call once a process a list of type pairs.
_GROUP_CALLS_LOGGED: set = set()


def _first_kernels_log(group: Optional[str], w13_type: int, w2_type: int) -> bool:
    """Whether check_kernels logs its line now (and records that it did)."""
    global _KERNELS_LOGGED
    if group is None:
        if _KERNELS_LOGGED:
            return False
        _KERNELS_LOGGED = True
        return True
    key = (int(w13_type), int(w2_type))
    if key in _GROUP_KERNELS_LOGGED:
        return False
    _GROUP_KERNELS_LOGGED.add(key)
    return True


def _kernels_log_label(group: Optional[str], w13_type: int, w2_type: int) -> str:
    if group is None:
        return "hot/cold cold tier"
    return f"hot/cold cold group types {w13_type}/{w2_type}"


def _mmq_types():
    """The cold types the MoE MMQ kernel serves now: its tables of the ik types and
    IQ2_S, and ggml's classic types where the GGUF model path runs them on it
    (_classic_cold_mmq_types)."""
    try:
        from sglang.kernels.ops.moe.gguf_moe_mmq import (
            GGUF_MOE_MMQ_NT_TYPES,
            GGUF_MOE_MMQ_TYPES,
        )
    except ImportError:
        return frozenset()
    return (
        frozenset(GGUF_MOE_MMQ_TYPES)
        | GGUF_MOE_MMQ_NT_TYPES
        | _classic_cold_mmq_types()
        | frozenset(FITQ_COLD_TYPES)
    )


def _classic_cold_mmq_types() -> frozenset:
    """ggml's classic types on the MoE MMQ kernel (GGUF_MOE_MMQ_CLASSIC_TYPES, the int8
    tensor-core path): none on a GPU older than sm_80, under
    SGLANG_GGUF_CLASSIC_MMQ=legacy or SGLANG_GGUF_NATIVE_TYPES=none (the GGUF model
    path's classic_mmq_types), or in the cold tier's legacy mode (the earlier
    kernels). Such a cold type then runs the vector kernel at every batch size."""
    if envs.SGLANG_HOTCOLD_COLD_KERNEL.get() == "legacy":
        return frozenset()
    try:
        from sglang.kernels.ops.moe.gguf_moe_mmq import GGUF_MOE_MMQ_CLASSIC_TYPES
        from sglang.srt.layers.quantization.gguf import classic_mmq_types
    except ImportError:
        return frozenset()
    return frozenset(classic_mmq_types()) & frozenset(GGUF_MOE_MMQ_CLASSIC_TYPES)


_COLD_KERNEL_MODES = ("auto", "vec", "vecm", "mmq", "legacy")
_IQ2_S = 22
# Routes of one expert per CTA the wide-block MMQ kernel is built for (gguf_moe_mmq_wide.py).
_MMQ_WIDE_BLOCKS = (16, 32, 64, 128)
# The same for the staged MMQ kernel (gguf_moe_mmq_staged.py).
_MMQ_STAGED_BLOCKS = (32, 64)
# The cold types each specialised path serves; a group takes a path when both of its
# types are in the set (cold_moe asks it per group). A type is in a set when its path is
# bit-equal to the type's default path and faster on one DeepSeek-V4.1 cold layer (RTX
# 5090, 189 cold experts, 14 % of the routes): the multi-route kernel with the decode pack
# not slower than the single-route kernel at 3, 6, 18 and 54 rows (IQ2_KS is, by 2 % at
# 3 rows); the wide-block kernel not slower than the 16-route kernel at 150 rows and a
# 2048-token prefill (IQ4_KS is, by 2 % at 150); the staged kernel with compact rows at
# most 0.80 of the 16-route time at the prefill (Q6_0 0.81, Q8_KV 0.92 are not).
COLD_PATH_TYPES: Dict[str, frozenset] = {
    # multi-route vector kernel and its decode pack
    "vecm": frozenset(
        {2, 22, 133, 137, 138, 139, 140, 141, 144, 146, 151, 152, 153, 154, 155, 156}
        | {157, 158}
    ),
    # wide-block MoE MMQ
    "wide": frozenset(
        {22, 133, 137, 138, 139, 140, 141, 145, 146, 151, 152, 153, 154, 155, 156, 157}
        | {158}
    ),
    # staged MMQ, compact rows
    "staged": frozenset(
        {22, 137, 138, 139, 140, 141, 144, 145, 146, 152, 153, 154, 155, 156, 157, 158}
    ),
    "f16_staged": frozenset({22}),  # half-float staged products (IQ2_S only)
}
# The nibble trellis types IQ4_NT and IQ3_NT, on kernels of their own (the ops' modules
# for a list of tensors that has one: gguf_moe_vec_fused.py, gguf_moe_mmq_staged.py).
COLD_PATH_TYPES["vecm"] |= frozenset(COLD_NT_TYPES)
COLD_PATH_TYPES["staged"] |= frozenset(COLD_NT_TYPES)
# FITQ's codes (model_loader/fitq_matrix.py): the same paths on kernels of their own
# (kernels/ops/moe/fitq_*.py). A layer that has one makes its call in hotcold_fitq.py, or in
# hotcold_fitq_codes.py when one of them is a code of FITQ 2.0.
COLD_PATH_TYPES["vecm"] |= frozenset(FITQ_COLD_TYPES)
COLD_PATH_TYPES["staged"] |= frozenset(FITQ_COLD_TYPES)


def cold_path_serves(path: str, w13_type: int, w2_type: int) -> bool:
    """Whether the specialised path ``path`` is built for both cold types."""
    return {int(w13_type), int(w2_type)} <= COLD_PATH_TYPES[path]


def _cold_kernel_mode() -> str:
    mode = envs.SGLANG_HOTCOLD_COLD_KERNEL.get()
    if mode not in _COLD_KERNEL_MODES:
        raise ValueError(
            f"SGLANG_HOTCOLD_COLD_KERNEL must be auto, vec, vecm, mmq or legacy, got {mode!r}"
        )
    return mode


def cold_dequant_types(w13_type: int, w2_type: int) -> frozenset:
    """The cold types of a layer that SGLANG_GGUF_NATIVE_TYPES takes off their
    matmul kernels (empty for a type the switch does not govern, IQ2_S among them)."""
    types = {int(w13_type), int(w2_type)} & GGUF_NATIVE_IDS
    return frozenset(types - native_served_ids()) if types else frozenset()


def select_cold_kernel(tokens: int, w13_type: int, w2_type: int) -> str:
    """'mmq', 'vecm', 'vec' or 'dequant' for a batch of ``tokens``; the same answer
    for a given (tokens, types), so a captured graph and its replay agree. The
    choice never looks at the routes: a captured graph has no data-dependent branch.

    auto: MMQ above SGLANG_HOTCOLD_MMQ_MIN_TOKENS tokens when it is built for the
    types; up to that many tokens, for the types of COLD_PATH_TYPES["vecm"], the
    multi-route vector kernel from SGLANG_HOTCOLD_VEC_MULTI_MIN_TOKENS tokens
    (SGLANG_HOTCOLD_VEC_MULTI=0 turns it off), else the vector kernel. legacy:
    the earlier kernels (the vector
    kernel at one row per CTA, MMQ in blocks of 16). dequant, whatever the mode:
    SGLANG_GGUF_NATIVE_TYPES leaves out one of the layer's types (dequantise and
    multiply expert by expert, eager only)."""
    mode = _cold_kernel_mode()
    if cold_dequant_types(w13_type, w2_type):
        return "dequant"
    if mode == "vec":
        return "vec"
    if mode == "vecm":
        if not cold_path_serves("vecm", w13_type, w2_type):
            raise RuntimeError(
                "SGLANG_HOTCOLD_COLD_KERNEL=vecm serves types "
                f"{sorted(COLD_PATH_TYPES['vecm'])} only, not {w13_type}/{w2_type}"
            )
        return "vecm"
    supported = {int(w13_type), int(w2_type)} <= _mmq_types()
    if mode == "mmq":
        if not supported:
            raise RuntimeError(
                f"SGLANG_HOTCOLD_COLD_KERNEL=mmq but gguf_moe_mmq does not serve types "
                f"{w13_type}/{w2_type}"
            )
        return "mmq"
    if supported and tokens > envs.SGLANG_HOTCOLD_MMQ_MIN_TOKENS.get():
        return "mmq"
    if (
        mode == "auto"
        and cold_path_serves("vecm", w13_type, w2_type)
        and envs.SGLANG_HOTCOLD_VEC_MULTI.get()
        and envs.SGLANG_HOTCOLD_VEC_MULTI_MIN_TOKENS.get()
        <= tokens
        <= envs.SGLANG_HOTCOLD_MMQ_MIN_TOKENS.get()
    ):
        return "vecm"
    return "vec"


def select_mmq_wide(tokens: int, w13_type: int, w2_type: int) -> int:
    """Routes of one expert per CTA of the wide-block MMQ kernel for this batch
    (SGLANG_HOTCOLD_MMQ_WIDE; the types of COLD_PATH_TYPES["wide"]), or 0 for the
    16-route kernel. Same bits either way; one answer per (tokens, types)."""
    if _cold_kernel_mode() == "legacy" or not cold_path_serves(
        "wide", w13_type, w2_type
    ):
        return 0
    wide = envs.SGLANG_HOTCOLD_MMQ_WIDE.get()
    if wide <= 0:
        return 0
    if wide not in _MMQ_WIDE_BLOCKS:
        raise ValueError(
            f"SGLANG_HOTCOLD_MMQ_WIDE must be 0 or one of {_MMQ_WIDE_BLOCKS}, got {wide}"
        )
    return wide


def select_mmq_staged(tokens: int, w13_type: int, w2_type: int) -> int:
    """Routes of one expert per CTA of the staged MMQ kernel for this batch
    (SGLANG_HOTCOLD_MMQ_STAGED; the types of COLD_PATH_TYPES["staged"]), or 0 for
    the wide-block or 16-route kernel. Same bits either way; one answer per
    (tokens, types)."""
    if _cold_kernel_mode() == "legacy" or not cold_path_serves(
        "staged", w13_type, w2_type
    ):
        return 0
    staged = envs.SGLANG_HOTCOLD_MMQ_STAGED.get()
    if staged <= 0:
        return 0
    if staged not in _MMQ_STAGED_BLOCKS:
        raise ValueError(
            f"SGLANG_HOTCOLD_MMQ_STAGED must be 0 or one of {_MMQ_STAGED_BLOCKS}, got {staged}"
        )
    return staged


def select_prefill_float(tokens: int, w13_type: int, w2_type: int) -> bool:
    """Whether the staged kernel's products run in half-float arithmetic on the
    unquantised activations (SGLANG_HOTCOLD_PREFILL_FLOAT; IQ2_S on the staged
    kernel only). It changes the output bits of the calls above the MMQ threshold
    (closer to the fp32 product of the dequantised weights: no 8-bit rounding of
    the activations); one answer per (tokens, types)."""
    return (
        bool(envs.SGLANG_HOTCOLD_PREFILL_FLOAT.get())
        and cold_path_serves("f16_staged", w13_type, w2_type)
        and select_mmq_staged(tokens, w13_type, w2_type) > 0
    )


def select_prefill_compact(
    x: torch.Tensor, top_k: int, collector, swiglu_limit: Optional[float] = 1.0
) -> bool:
    """Whether a staged MMQ call keeps the rows of the cold routes only: the
    SwiGLU, the down projection's activation quantisation and the weighted sum
    touch one row per cold route instead of one per route. The buffers keep the
    dense sizes ([tokens * top_k, .]) and the number of cold routes stays on the
    device (the kernels read it there), so the call has no host read, no shape
    that depends on the routes, and can sit in a captured graph. The imatrix
    collector reads the dense layout; moe_sum has kernels of its own for a top-k
    of 2 to 4 that the compact sum does not reproduce; the counted SwiGLU is the
    clamped one (a layer without a SwiGLU limit keeps the dense layout)."""
    if not envs.SGLANG_HOTCOLD_PREFILL_COMPACT.get() or collector is not None:
        return False
    if _cold_kernel_mode() == "legacy" or swiglu_limit is None:
        return False
    return _compact_sum_serves(x.dtype, top_k)


@functools.lru_cache(maxsize=16)
def _parse_lane_table(table: str):
    """((max tokens, lanes), ...) of SGLANG_HOTCOLD_VECM_LANE_TABLE; () when it is off."""
    table = table.strip()
    if table in ("", "0"):
        return ()
    entries = []
    for item in table.split(","):
        try:
            tokens, lanes = (int(v) for v in item.split(":"))
        except ValueError:
            raise ValueError(
                f"SGLANG_HOTCOLD_VECM_LANE_TABLE must read tokens:lanes,..., got {table!r}"
            ) from None
        if tokens < 1 or not 1 <= lanes <= 65535:
            raise ValueError(
                f"SGLANG_HOTCOLD_VECM_LANE_TABLE: {item!r} is not a token count and a lane count"
            )
        if entries and tokens <= entries[-1][0]:
            raise ValueError(
                f"SGLANG_HOTCOLD_VECM_LANE_TABLE: the token counts must ascend, got {table!r}"
            )
        entries.append((tokens, lanes))
    return tuple(entries)


def select_vecm_lanes(tokens: int) -> int:
    """CTAs per group of rows of the multi-route vector kernel for a batch of
    ``tokens`` (SGLANG_HOTCOLD_VECM_LANE_TABLE, else SGLANG_HOTCOLD_VECM_LANES); one
    answer per token count, so both projections of a call and a captured graph
    and its replay agree. Same bits at any lane count."""
    lanes = envs.SGLANG_HOTCOLD_VECM_LANES.get()
    if _cold_kernel_mode() == "legacy":
        return lanes
    for max_tokens, table_lanes in _parse_lane_table(
        envs.SGLANG_HOTCOLD_VECM_LANE_TABLE.get()
    ):
        if tokens <= max_tokens:
            return table_lanes
    return lanes


def select_decode_align(tokens: int, w13_type: int, w2_type: int, num_cold: int) -> int:
    """The block of routes when the layer's route split also groups the cold routes
    per cold expert for this batch (SGLANG_HOTCOLD_DECODE_ALIGN: one launch for the
    split and the alignment the multi-route vector kernel reads), else 0: the
    cold tier aligns its routes itself. One answer per token count. The grouping
    gives every cold route a column of its expert's blocks, as
    moe_align_block_size does; no output bit depends on which."""
    if not envs.SGLANG_HOTCOLD_DECODE_ALIGN.get() or _cold_kernel_mode() == "legacy":
        return 0
    if select_cold_kernel(tokens, w13_type, w2_type) != "vecm":
        return 0
    block = envs.SGLANG_HOTCOLD_VECM_ROUTES.get()
    return block if _split_align_serves(num_cold, block) else 0


def select_decode_align_groups(tokens: int, groups: tuple, num_cold: int) -> int:
    """select_decode_align for a layer of several cold groups: the block when one of
    its groups runs the multi-route vector kernel in the groups' one call."""
    if not envs.SGLANG_HOTCOLD_DECODE_ALIGN.get() or _cold_kernel_mode() == "legacy":
        return 0
    plans = select_cold_group_paths(tokens, groups)
    if plans is None or "vecm" not in [path for path, _ in plans]:
        return 0
    block = envs.SGLANG_HOTCOLD_VECM_ROUTES.get()
    return block if _split_align_serves(num_cold, block) else 0


def select_decode_swiglu_q8(
    h: torch.Tensor, swiglu_limit: Optional[float], collector
) -> bool:
    """Whether a multi-route vector call computes its clamped SwiGLU and the down
    projection's Q8_1 activation quantisation in one launch, for the rows of the
    cold routes only (SGLANG_HOTCOLD_DECODE_SWIGLU_Q8). Same output bits. The
    imatrix collector reads the activations of the earlier launches, and the
    kernel is the clamped SwiGLU's (a layer without a limit keeps two launches)."""
    if not envs.SGLANG_HOTCOLD_DECODE_SWIGLU_Q8.get() or collector is not None:
        return False
    if _cold_kernel_mode() == "legacy" or swiglu_limit is None:
        return False
    return _swiglu_q8_serves(h.dtype, h.shape[1] // 2)


def select_decode_vec_pack(tokens: int, top_k: int) -> bool:
    """Whether a call on the vector kernel's own path (a one-type layer below the
    multi-route kernel's first batch size, or of a type that kernel does not serve)
    takes the decode pack's shape (SGLANG_HOTCOLD_DECODE_VEC_PACK). Neither
    projection's output is zero-filled first: with the layer's own experts as its
    range the kernel writes every element, zero for a route that is not cold. With
    select_decode_swiglu_q8 the SwiGLU's launch also writes the Q8_1 rows the down
    projection reads, for the rows of the cold routes, and that projection makes no
    quantisation launch of its own. Same output bits from three launches fewer (the
    two fills and that quantisation). A batch the kernel takes in one grid only;
    one answer per (tokens, top_k), so a captured graph and its replay agree."""
    if not envs.SGLANG_HOTCOLD_DECODE_VEC_PACK.get():
        return False
    if _cold_kernel_mode() == "legacy":
        return False
    return tokens * top_k <= VEC_MAX_ROWS


def select_decode_sum_fold(
    y: torch.Tensor, top_k: int, fold_into: Optional[torch.Tensor]
) -> bool:
    """Whether a vector-kernel call (a decode batch) applies its route weights,
    sums over top-k and adds the sum into ``fold_into`` (the hot tier's output)
    in one launch (SGLANG_HOTCOLD_DECODE_SUM_FOLD). Same output bits as
    apply_gguf_moe_weights, moe_sum and add_. moe_sum has kernels of its own for
    a top-k of 2 to 4 that the kernel does not reproduce."""
    if fold_into is None or not envs.SGLANG_HOTCOLD_DECODE_SUM_FOLD.get():
        return False
    if _cold_kernel_mode() == "legacy":
        return False
    return (
        fold_into.dtype == y.dtype
        and fold_into.is_contiguous()
        and tuple(fold_into.shape) == (y.shape[0] // top_k, y.shape[1])
        and _compact_sum_serves(y.dtype, top_k)
    )


def select_mmq_block(tokens: int, qtype: int) -> int:
    """BLOCK of the 16-route MMQ kernel for a batch of ``tokens``: 32 from
    ``SGLANG_HOTCOLD_MMQ_WIDE_MIN_TOKENS`` tokens (0 = never), else the type's
    default; one answer per token count, so both projections of a call agree."""
    wide = envs.SGLANG_HOTCOLD_MMQ_WIDE_MIN_TOKENS.get()
    if wide > 0 and tokens >= wide and _cold_kernel_mode() != "legacy":
        return 32
    return _mmq_block(qtype)


def _clamped_swiglu_reference(h: torch.Tensor, limit: Optional[float]) -> torch.Tensor:
    """The SiluAndMulClamp kernel's arithmetic: clamp in bf16 (gate above, up both
    sides), silu * up in fp32, rounded to the input dtype."""
    half = h.shape[-1] // 2
    gate, up = h[..., :half], h[..., half:]
    if limit is not None:
        gate = gate.clamp(max=limit)
        up = up.clamp(-limit, limit)
    gate = gate.float()
    return (gate * torch.sigmoid(gate) * up.float()).to(h.dtype)


def dequantize_cold_rows(
    packed: torch.Tensor, ggml_type: int, matrices: int = 1
) -> torch.Tensor:
    """float32 [..., K] from packed rows [..., row_bytes]; CPU, gguf-py types and FITQ's
    codes, whose tensor holds ``matrices`` whole matrices an expert one after the
    other (2: gate, up)."""
    if int(ggml_type) in FITQ_COLD_TYPES:
        experts, rows, size = packed.shape
        whole = packed.detach().to("cpu").view(-1, rows // matrices, size)
        out = [fitq_matrix.dequantize(int(ggml_type), m) for m in whole]
        return torch.stack(out).view(experts, rows, -1)
    import gguf
    import numpy as np

    try:
        qtype = gguf.GGMLQuantizationType(int(ggml_type))
        data = packed.detach().to("cpu").contiguous().numpy()
        out = gguf.quants.dequantize(data, qtype)
    except (ValueError, NotImplementedError) as e:
        raise NotImplementedError(
            f"gguf-py cannot dequantise ggml type {ggml_type} ({e}); the CPU "
            "reference serves the types gguf-py knows, IQ2_S (22) among them"
        ) from e
    return torch.from_numpy(np.ascontiguousarray(out, dtype=np.float32))


class HotColdImatrixCollector:
    """Per (layer, cold slot): Σx² over the gate/up input channels and Σa² over the
    clamped SwiGLU output channels of the routes the cold tier ran, and the route
    count. Routes with a negative cold id (hot or padded) are never counted.
    Eager only; dumped as one ``.npz`` per rank at exit and on SIGUSR1."""

    _instance: Optional[HotColdImatrixCollector] = None
    _lock = threading.Lock()

    def __init__(self, directory: str):
        self.directory = directory
        self.sum_x2: Dict[int, torch.Tensor] = {}
        self.sum_a2: Dict[int, torch.Tensor] = {}
        self.count: Dict[int, torch.Tensor] = {}

    @classmethod
    def get(cls) -> Optional[HotColdImatrixCollector]:
        directory = envs.SGLANG_DSV41_HOTCOLD_IMATRIX_DIR.get()
        if not directory:
            return None
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls(directory)
                atexit.register(cls._instance.dump)
                try:
                    signal.signal(signal.SIGUSR1, lambda *_: cls._instance.dump())
                except ValueError:  # not the main thread
                    logger.warning("hot/cold imatrix: SIGUSR1 dump not installed")
            return cls._instance

    def accumulate(
        self, layer_id: int, x: torch.Tensor, a: torch.Tensor, cold_ids: torch.Tensor
    ) -> None:
        if x.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "the hot/cold imatrix collector is eager only; run with CUDA graphs disabled"
            )
        if layer_id not in self.count:
            raise RuntimeError(f"hot/cold imatrix: layer {layer_id} has no slot table")
        top_k = cold_ids.shape[1]
        flat = cold_ids.reshape(-1).long()
        valid = flat >= 0
        slots = flat[valid]
        x2 = x.float().pow(2).repeat_interleave(top_k, dim=0)[valid]
        a2 = a.float().pow(2)[valid]
        self.sum_x2[layer_id].index_add_(0, slots, x2.double())
        self.sum_a2[layer_id].index_add_(0, slots, a2.double())
        self.count[layer_id].index_add_(0, slots, torch.ones_like(slots))

    def set_num_slots(
        self, layer_id: int, num_slots: int, x_width: int, a_width: int, device
    ) -> None:
        if layer_id not in self.sum_x2:
            self.sum_x2[layer_id] = torch.zeros(
                num_slots, x_width, dtype=torch.float64, device=device
            )
            self.sum_a2[layer_id] = torch.zeros(
                num_slots, a_width, dtype=torch.float64, device=device
            )
            self.count[layer_id] = torch.zeros(
                num_slots, dtype=torch.int64, device=device
            )

    def dump(self) -> Optional[str]:
        import numpy as np

        if not self.count:
            return None
        rank = (
            os.environ.get("RANK") or os.environ.get("LOCAL_RANK") or str(os.getpid())
        )
        os.makedirs(self.directory, exist_ok=True)
        path = os.path.join(self.directory, f"hotcold-imatrix-rank{rank}.npz")
        arrays = {}
        for layer_id in sorted(self.count):
            arrays[f"l{layer_id}.sum_x2"] = self.sum_x2[layer_id].cpu().numpy()
            arrays[f"l{layer_id}.sum_a2"] = self.sum_a2[layer_id].cpu().numpy()
            arrays[f"l{layer_id}.count"] = self.count[layer_id].cpu().numpy()
        tmp = path + ".tmp.npz"
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
        logger.info("hot/cold imatrix: wrote %s (%d layers)", path, len(self.count))
        return path


# Kernel seams: the CPU tests replace these to drive cold_moe's CUDA branch.
def _vec_rows_per_block():
    """ggml's one row per CTA under "legacy"; else None (the op's own default)."""
    return 1 if envs.SGLANG_HOTCOLD_COLD_KERNEL.get() == "legacy" else None


def _nt_vec_project(
    x,
    weight,
    ids,
    top_k,
    qtype,
    rows,
    tokens,
    *,
    expert_range=None,
    out=None,
    quantized_input=None,
    prequantized=False,
):
    """gguf_moe_a8_vec for a nibble trellis type: the kernel of a list of tensors that
    has one, with a list of one (the same rows; the exact columns read ahead)."""
    from sglang.kernels.ops.moe.gguf_moe_vec_fused import gguf_moe_vec_fused

    return gguf_moe_vec_fused(
        x,
        (weight,),
        (int(qtype),),
        ids,
        top_k,
        rows,
        tokens,
        rows_per_block=_vec_rows_per_block(),
        quantized_input=quantized_input if prequantized else None,
        first_expert=0 if expert_range is None else expert_range[0],
        out=out,
    )


def _nt_vecm_project(
    x,
    weight,
    sorted_ids,
    expert_ids,
    post_padded,
    qtype,
    rows,
    top_k,
    tokens,
    routes,
    *,
    lanes,
    expert_range=None,
    out=None,
    quantized_input=None,
):
    """gguf_moe_vec_multi for a nibble trellis type, as _nt_vec_project."""
    from sglang.kernels.ops.moe.gguf_moe_vec_fused import gguf_moe_vec_multi_fused

    return gguf_moe_vec_multi_fused(
        x,
        (weight,),
        (int(qtype),),
        sorted_ids,
        expert_ids,
        post_padded,
        rows,
        top_k,
        tokens,
        routes,
        lanes=lanes,
        zero_init=False,
        quantized_input=quantized_input,
        first_expert=0 if expert_range is None else expert_range[0],
        out=out,
    )


def _build_vec(qtype) -> None:
    """The modules of _vec_project and _vec_quantize for a cold type."""
    from sglang.kernels.ops.moe.gguf_moe_vec import _jit_gguf_moe_vec_module

    _jit_gguf_moe_vec_module(torch.bfloat16, qtype, _vec_rows_per_block())
    if int(qtype) in COLD_NT_TYPES:
        from sglang.kernels.ops.moe.gguf_moe_vec_fused import (
            _jit_gguf_moe_vec_fused_module,
        )

        _jit_gguf_moe_vec_fused_module(
            torch.bfloat16, (int(qtype),), 0, _vec_rows_per_block()
        )


def _build_vecm(qtype, routes) -> None:
    """The module of _vecm_project for a cold type."""
    if int(qtype) in COLD_NT_TYPES:
        from sglang.kernels.ops.moe.gguf_moe_vec_fused import (
            _jit_gguf_moe_vec_fused_module,
        )

        _jit_gguf_moe_vec_fused_module(torch.bfloat16, (int(qtype),), routes)
        return
    from sglang.kernels.ops.moe.gguf_moe_vec_multi import (
        GGUF_MOE_VEC_MULTI_DEFAULT_ROWS,
        _jit_gguf_moe_vec_multi_module,
    )

    _jit_gguf_moe_vec_multi_module(
        torch.bfloat16, qtype, routes, GGUF_MOE_VEC_MULTI_DEFAULT_ROWS, True
    )


def _vec_project(x, weight, ids, top_k, qtype, rows, tokens, **group):
    if int(qtype) in COLD_NT_TYPES:
        return _nt_vec_project(x, weight, ids, top_k, qtype, rows, tokens, **group)
    from sglang.kernels.ops.moe.gguf_moe_vec import gguf_moe_a8_vec

    return gguf_moe_a8_vec(
        x,
        weight,
        ids,
        top_k,
        qtype,
        rows,
        tokens,
        rows_per_block=_vec_rows_per_block(),
        **group,
    )


def _vec_quantize(x, qtype):
    """The Q8_1 rows of x the vector kernels read (one launch), for several groups."""
    from sglang.kernels.ops.moe.gguf_moe_vec import gguf_moe_a8_vec_quantize

    return gguf_moe_a8_vec_quantize(x, qtype, _vec_rows_per_block())


def _mmq_layout(qtype) -> str:
    from sglang.kernels.ops.moe.gguf_moe_mmq import gguf_moe_mmq_layout

    return gguf_moe_mmq_layout(qtype)


def _dequant_serves(qtype) -> bool:
    from sglang.kernels.ops.quantization.gguf_dequantize import GGUF_DEQUANTIZE_TYPES

    return int(qtype) in GGUF_DEQUANTIZE_TYPES


def _dequant_project(x, weight, ids, top_k, qtype, rows, tokens):
    """The vector projection's result shape and routes through dequantise-and-multiply:
    each expert that has a route is dequantised into the shared scratch buffer and
    multiplied with the rows of its routes. It reads the routes on the host, so it
    cannot be captured in a CUDA graph."""
    from sglang.kernels.ops.quantization.gguf_dequantize import gguf_dequantize_matmul

    if x.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "the cold tier's dequantise path (SGLANG_GGUF_NATIVE_TYPES leaves out a "
            "cold type) is eager only; run with CUDA graphs disabled, or keep the type "
            "on its kernels"
        )
    flat = ids.reshape(-1)
    out = torch.zeros((flat.numel(), rows), dtype=x.dtype, device=x.device)
    for expert in torch.unique(flat[flat >= 0]).tolist():
        routes = (flat == expert).nonzero().squeeze(1)
        src = x.index_select(0, routes // top_k if top_k > 1 else routes)
        out[routes] = gguf_dequantize_matmul(src, weight[expert], qtype)
    return out


def _mmq_block(qtype):
    if int(qtype) in FITQ_COLD_TYPES:
        return 16
    from sglang.kernels.ops.moe.gguf_moe_mmq import gguf_moe_mmq_block_size

    return gguf_moe_mmq_block_size(qtype)


def _mmq_align(ids, block, num_experts):
    from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
        moe_align_block_size,
    )

    return moe_align_block_size(ids, block, num_experts, pad_expert_ids=True)


def _mmq_project(
    x,
    weight,
    sorted_ids,
    expert_ids,
    post_padded,
    qtype,
    rows,
    top_k,
    tokens,
    block,
    **group,
):
    from sglang.kernels.ops.moe.gguf_moe_mmq import gguf_moe_mmq

    return gguf_moe_mmq(
        x,
        weight,
        sorted_ids,
        expert_ids,
        post_padded,
        qtype,
        rows,
        top_k,
        tokens,
        block,
        **group,
    )


def _mmq_wide_project(
    x,
    weight,
    sorted_ids,
    expert_ids,
    post_padded,
    qtype,
    rows,
    top_k,
    tokens,
    wide,
    sorted_rows=None,
    out_rows=None,
    **group,
):
    from sglang.kernels.ops.moe.gguf_moe_mmq_wide import gguf_moe_mmq_wide

    # No zero fill of the output: see cold_moe (only the rows of the cold routes are read).
    return gguf_moe_mmq_wide(
        x,
        weight,
        sorted_ids,
        expert_ids,
        post_padded,
        qtype,
        rows,
        top_k,
        tokens,
        wide,
        zero_init=False,
        sorted_rows=sorted_rows,
        out_rows=out_rows,
        **group,
    )


def _mmq_staged_project(
    x,
    weight,
    sorted_ids,
    expert_ids,
    post_padded,
    qtype,
    rows,
    top_k,
    tokens,
    wide,
    sorted_rows=None,
    out_rows=None,
    **group,
):
    from sglang.kernels.ops.moe.gguf_moe_mmq_staged import gguf_moe_mmq_staged

    return gguf_moe_mmq_staged(
        x,
        weight,
        sorted_ids,
        expert_ids,
        post_padded,
        qtype,
        rows,
        top_k,
        tokens,
        wide,
        zero_init=False,
        sorted_rows=sorted_rows,
        out_rows=out_rows,
        **group,
    )


def _f16_staged_project(
    x,
    weight,
    sorted_ids,
    expert_ids,
    post_padded,
    qtype,
    rows,
    top_k,
    tokens,
    wide,
    sorted_rows=None,
    out_rows=None,
    **group,
):
    from sglang.kernels.ops.moe.gguf_moe_f16_staged import gguf_moe_f16_staged

    return gguf_moe_f16_staged(
        x,
        weight,
        sorted_ids,
        expert_ids,
        post_padded,
        qtype,
        rows,
        top_k,
        tokens,
        wide,
        zero_init=False,
        sorted_rows=sorted_rows,
        out_rows=out_rows,
        **group,
    )


def _compact_sum_serves(dtype, top_k):
    from sglang.kernels.ops.moe.gguf_moe_cold_sum import gguf_moe_cold_sum_serves

    return gguf_moe_cold_sum_serves(dtype, top_k)


def _compact_row_map_reference(ids, sorted_ids, post_padded):
    """The row map in torch ops (what gguf_moe_cold_rows computes in one launch;
    the CPU tests' stand-in and the kernel's reference): ``rows`` int32
    [tokens, top_k], 0, 1, 2, ... over the cold routes in route order and -1 for
    the others; ``sorted_rows``, the row of every sorted column of the alignment
    (``tokens * top_k`` for a padding column: an id past the routes; -1 for a
    route that is not cold; both are skipped by the kernels, as outputs and as
    the down projection's sorted ids); ``count`` int32 [1], the cold routes."""
    numel = ids.numel()
    active = ids.reshape(-1) >= 0
    rows = torch.cumsum(active, dim=0, dtype=torch.int32) - 1
    count = (rows[-1:] + 1).to(torch.int32)
    rows = rows.masked_fill(~active, -1)
    picked = rows.index_select(0, sorted_ids.clamp(0, numel - 1))
    sorted_rows = torch.where(
        (sorted_ids >= 0) & (sorted_ids < numel), picked, torch.full_like(picked, numel)
    )
    return rows.view(ids.shape), sorted_rows, count


def _compact_row_map(ids, sorted_ids, post_padded):
    """(rows, sorted_rows, count) of a compact call, one launch, nothing read on the host."""
    if not ids.is_cuda:
        return _compact_row_map_reference(ids, sorted_ids, post_padded)
    from sglang.kernels.ops.moe.gguf_moe_cold_rows import gguf_moe_cold_rows

    return gguf_moe_cold_rows(ids, sorted_ids, post_padded)


def _counted_swiglu(h, count, limit):
    """The clamped SwiGLU of the first count[0] rows of h (the count read on the device)."""
    from sglang.kernels.ops.moe.gguf_moe_cold_swiglu import gguf_moe_cold_swiglu

    return gguf_moe_cold_swiglu(h, count, limit)


def _mmq_staged_project_counted(
    a,
    weight,
    sorted_rows,
    expert_ids,
    post_padded,
    qtype,
    rows,
    bound,
    wide,
    count,
    **group,
):
    """The down projection of a compact call: a holds one row per cold route in a buffer of
    ``bound`` rows, its sorted ids are the compact rows, and only the first count[0] rows are
    quantised (the count read on the device)."""
    from sglang.kernels.ops.moe.gguf_moe_mmq_staged import gguf_moe_mmq_staged

    return gguf_moe_mmq_staged(
        a,
        weight,
        sorted_rows,
        expert_ids,
        post_padded,
        qtype,
        rows,
        1,
        bound,
        wide,
        zero_init=False,
        row_count=count,
        **group,
    )


def _compact_weight_and_sum(y, topk_weights, rows):
    from sglang.kernels.ops.moe.gguf_moe_cold_sum import gguf_moe_cold_sum

    return gguf_moe_cold_sum(y, rows, topk_weights)


def _vecm_project(
    x,
    weight,
    sorted_ids,
    expert_ids,
    post_padded,
    qtype,
    rows,
    top_k,
    tokens,
    routes,
    lanes=None,
    **group,
):
    if lanes is None:
        lanes = envs.SGLANG_HOTCOLD_VECM_LANES.get()
    aligned = (sorted_ids, expert_ids, post_padded)
    shape = (qtype, rows, top_k, tokens, routes)
    if int(qtype) in COLD_NT_TYPES:
        return _nt_vecm_project(x, weight, *aligned, *shape, lanes=lanes, **group)
    from sglang.kernels.ops.moe.gguf_moe_vec_multi import gguf_moe_vec_multi

    return gguf_moe_vec_multi(
        x, weight, *aligned, *shape, lanes=lanes, zero_init=False, **group
    )


def _split_align_serves(num_cold, block):
    from sglang.kernels.ops.moe.gguf_moe_split import gguf_moe_split_align_serves

    return gguf_moe_split_align_serves(num_cold, block)


def _swiglu_q8_serves(dtype, dim):
    from sglang.kernels.ops.moe.gguf_moe_cold_swiglu import (
        gguf_moe_cold_swiglu_q8_serves,
    )

    return gguf_moe_cold_swiglu_q8_serves(dtype, dim)


def _swiglu_q8(h, ids, limit):
    """(a, quantized): the clamped SwiGLU of the rows of the cold routes and the Q8_1
    blocks the down projection reads, one launch."""
    from sglang.kernels.ops.moe.gguf_moe_cold_swiglu import gguf_moe_cold_swiglu_q8

    return gguf_moe_cold_swiglu_q8(h, ids.view(-1), limit)


def _vecm_project_q8(
    a,
    quantized,
    weight,
    sorted_ids,
    expert_ids,
    post_padded,
    qtype,
    rows,
    tokens,
    routes,
    lanes=None,
):
    """The down projection of a decode call whose activations come quantised: one launch."""
    if lanes is None:
        lanes = envs.SGLANG_HOTCOLD_VECM_LANES.get()
    aligned = (sorted_ids, expert_ids, post_padded)
    shape = (qtype, rows, 1, tokens, routes)
    if int(qtype) in COLD_NT_TYPES:
        return _nt_vecm_project(
            a, weight, *aligned, *shape, lanes=lanes, quantized_input=quantized
        )
    from sglang.kernels.ops.moe.gguf_moe_vec_multi import gguf_moe_vec_multi

    return gguf_moe_vec_multi(
        a,
        weight,
        *aligned,
        *shape,
        lanes=lanes,
        zero_init=False,
        quantized_input=quantized,
    )


def _vec_project_q8(a, quantized, weight, ids, qtype, rows, routes):
    """The down projection of a vector-kernel call whose activations come quantised
    (select_decode_vec_pack): one launch into a buffer it does not fill first. The
    kernel writes zero for a route that is not cold without reading its row of
    ``quantized``, and reads the blocks of ``a``'s columns for the others."""
    packed = {
        "out": a.new_empty((routes, rows)),
        "quantized_input": quantized,
        "prequantized": True,
    }
    if int(qtype) in COLD_NT_TYPES:
        return _nt_vec_project(a, weight, ids, 1, qtype, rows, routes, **packed)
    from sglang.kernels.ops.moe.gguf_moe_vec import gguf_moe_a8_vec

    return gguf_moe_a8_vec(
        a,
        weight,
        ids,
        1,
        qtype,
        rows,
        routes,
        rows_per_block=_vec_rows_per_block(),
        **packed,
    )


def _dense_sum_fold(y, topk_weights, ids, fold_into):
    """fold_into += sum over top-k of weight * y, the rows of the cold routes only: one launch."""
    from sglang.kernels.ops.moe.gguf_moe_cold_sum import gguf_moe_cold_sum

    return gguf_moe_cold_sum(y, ids, topk_weights, dense=True, out=fold_into)


def _clamped_swiglu(h, limit):
    if limit is None:
        from sglang.kernels.ops.activation.activation import silu_and_mul

        return silu_and_mul(h)
    from sglang.kernels.ops.activation.silu_and_mul_clamp import silu_and_mul_clamp

    a = torch.empty((h.shape[0], h.shape[1] // 2), dtype=h.dtype, device=h.device)
    silu_and_mul_clamp(h, a, float(limit))
    return a


def _weight_and_sum(y, topk_weights, ids, tokens, top_k):
    from sgl_kernel import moe_sum

    from sglang.kernels.ops.moe.gguf_moe_weights import apply_gguf_moe_weights

    apply_gguf_moe_weights(y, topk_weights, ids)
    out = torch.empty((tokens, y.shape[1]), dtype=y.dtype, device=y.device)
    moe_sum(y.view(tokens, top_k, -1), out)
    return out


def _reference_weight_and_sum(y, topk_weights, cold_ids, tokens, top_k):
    """The CPU path's route weights and sum over top-k (negative ids add 0)."""
    valid = (cold_ids >= 0).reshape(-1, 1)
    weights = topk_weights.reshape(-1, 1).float().masked_fill(~valid, 0.0)
    y = (y.float() * weights).to(y.dtype).masked_fill(~valid, 0)
    return y.view(tokens, top_k, -1).float().sum(dim=1).to(y.dtype)


def _reference_project(x, dequantized, ids, top_k, rows):
    """[tokens * top_k, rows] in x's dtype; zero for negative ids."""
    flat = ids.reshape(-1).long()
    src = x.repeat_interleave(top_k, dim=0) if top_k > 1 else x
    out = torch.zeros(flat.numel(), rows, dtype=torch.float32, device=x.device)
    valid = flat >= 0
    if valid.any():
        w = dequantized[flat[valid]]  # [n, rows, K]
        out[valid] = torch.bmm(w, src[valid].float().unsqueeze(-1)).squeeze(-1)
    return out.to(x.dtype)


def cold_moe(
    x: torch.Tensor,
    w13_qweight: torch.Tensor,
    w2_qweight: torch.Tensor,
    topk_weights: torch.Tensor,
    cold_ids: torch.Tensor,
    w13_type: int,
    w2_type: int,
    swiglu_limit: Optional[float],
    *,
    layer_id: int = -1,
    reference_weights: Optional[tuple] = None,
    collector: Optional[HotColdImatrixCollector] = None,
    use_kernels: Optional[bool] = None,
    kernel: Optional[str] = None,
    fold_into: Optional[torch.Tensor] = None,
    aligned: Optional[tuple] = None,
    rows_only: bool = False,
) -> torch.Tensor:
    """Sum over the cold routes of ``topk_weights * expert(x)``; [tokens, hidden].

    ``fold_into`` [tokens, hidden] (the hot tier's output): the sum is added to it
    in place and it is returned, by ``add_`` or, on a decode batch, by the kernel
    that makes the sum (``select_decode_sum_fold``); the same bits either way.
    ``aligned`` (block, sorted_ids, expert_ids, num_post_padded): the cold routes
    already grouped per expert by the layer's route split (``select_decode_align``);
    the multi-route vector kernel takes it when the block is its own, and nothing
    else reads it.

    ``rows_only`` (cold_moe_groups): each route's projected row before the route
    weights, [tokens * top_k, hidden] in the dense layout (no compact rows); the
    rows of the routes with a negative id are undefined."""
    tokens, hidden = x.shape
    top_k = cold_ids.shape[1]
    inter2 = w13_qweight.shape[1]
    if tokens == 0:
        if rows_only:
            return x.new_zeros((0, w2_qweight.shape[1]))
        if fold_into is not None:
            return fold_into
        return x.new_zeros((0, w2_qweight.shape[1]))
    if use_kernels is None:
        use_kernels = x.is_cuda
    if not use_kernels:
        if reference_weights is None:
            raise RuntimeError("the CPU cold path needs dequantised reference weights")
        w13_f, w2_f = reference_weights
        h = _reference_project(x, w13_f, cold_ids, top_k, inter2)
        a = _clamped_swiglu_reference(h, swiglu_limit)
        if collector is not None:
            collector.accumulate(layer_id, x, a, cold_ids)
        y = _reference_project(a, w2_f, cold_ids, 1, w2_qweight.shape[1])
        if rows_only:
            return y
        out = _reference_weight_and_sum(y, topk_weights, cold_ids, tokens, top_k)
        return out if fold_into is None else fold_into.add_(out)
    if w13_type in FITQ_COLD_TYPES:
        from sglang.srt.layers.quantization.hotcold_fitq import fitq_cold_moe
        from sglang.srt.model_loader.hotcold_manifest import ColdGroupSlots

        only = ColdGroupSlots("fitq", w13_type, w2_type, 0, w13_qweight.shape[0])
        return fitq_cold_moe(
            x,
            (only,),
            ((w13_qweight, w2_qweight),),
            topk_weights,
            cold_ids,
            swiglu_limit,
            layer_id=layer_id,
            collector=collector,
            kernel=kernel,
            fold_into=fold_into,
            aligned=aligned,
            rows_only=rows_only,
        )

    ids = (
        cold_ids
        if cold_ids.dtype == torch.int32
        else cold_ids.clamp_min(-1).to(torch.int32)
    )
    ids = ids.contiguous()
    rows2 = w2_qweight.shape[1]
    if kernel is None:
        kernel = select_cold_kernel(tokens, w13_type, w2_type)
    if kernel in ("mmq", "vecm"):
        # Both take the routes grouped per expert in blocks (moe_align_block_size):
        # a CTA reads or unpacks its weight rows once for the routes of its block.
        # The grouped kernels write the rows of the cold routes only and their
        # outputs are not zero-filled: the rows of the other routes are undefined in
        # h, a and y. Nothing reads them: the down projection gathers the rows of
        # its routes (a padded column reads row 0 and its product is dropped), the
        # collector indexes the cold routes, and _weight_and_sum writes zero for an
        # inactive route without reading its row.
        lanes = None
        if kernel == "vecm":
            # the vector kernel's arithmetic, `block` routes of one expert per CTA
            block, project = envs.SGLANG_HOTCOLD_VECM_ROUTES.get(), _vecm_project
            lanes = select_vecm_lanes(tokens)
            if lanes == envs.SGLANG_HOTCOLD_VECM_LANES.get():
                lanes = None  # the op's own reading of the switch, as before the table
            else:
                project = functools.partial(_vecm_project, lanes=lanes)
        else:
            compact = False
            block, project = (
                select_mmq_staged(tokens, w13_type, w2_type),
                _mmq_staged_project,
            )
            if block and select_prefill_float(tokens, w13_type, w2_type):
                project = (
                    _f16_staged_project  # not the int8 kernels' bits: behind its switch
                )
            elif block and not rows_only:
                # the int8 staged kernel: the one whose activation quantisation takes a device count
                compact = select_prefill_compact(x, top_k, collector, swiglu_limit)
            if block == 0:
                block, project = (
                    select_mmq_wide(tokens, w13_type, w2_type),
                    _mmq_wide_project,
                )
            if block == 0:
                block, project = select_mmq_block(tokens, w13_type), _mmq_project
                if select_mmq_block(tokens, w2_type) != block:
                    raise RuntimeError(
                        "the cold w13 and w2 types need one MMQ block size"
                    )
            if compact:
                # The same arithmetic per route with one row per COLD route: the kernels write
                # each route's row at its compact position, the SwiGLU and the down projection's
                # activation quantisation run over those rows only, and one kernel applies the
                # route weights and sums in the dense path's rounding and order
                # (gguf_moe_cold_sum.py). Same output bits. The buffers keep the dense sizes
                # (`bound` rows: no shape depends on the routes) and the number of cold routes
                # never leaves the device: the row map leaves it in `count`, the counted
                # kernels read it there. Nothing below waits on the host, so the launches of
                # the whole call are queued behind one another as on the dense layout (a host
                # read of the count here left the card idle after every gate/up kernel).
                bound = tokens * top_k
                sorted_ids, expert_ids, post_padded = _mmq_align(
                    ids, block, w13_qweight.shape[0]
                )
                rows, sorted_rows, count = _compact_row_map(
                    ids, sorted_ids, post_padded
                )
                h = project(
                    x,
                    w13_qweight,
                    sorted_ids,
                    expert_ids,
                    post_padded,
                    w13_type,
                    inter2,
                    top_k,
                    tokens,
                    block,
                    sorted_rows=sorted_rows,
                    out_rows=bound,
                )
                a = _counted_swiglu(h, count, swiglu_limit)
                # the down projection's input is one row per cold route: its sorted ids are the compact rows
                y = _mmq_staged_project_counted(
                    a,
                    w2_qweight,
                    sorted_rows,
                    expert_ids,
                    post_padded,
                    w2_type,
                    rows2,
                    bound,
                    block,
                    count,
                )
                # every output row is written: a token without a cold route gets +0
                out = _compact_weight_and_sum(y, topk_weights, rows)
                return out if fold_into is None else fold_into.add_(out)
        if kernel == "vecm" and aligned is not None and aligned[0] == block:
            # decode pack: the route split grouped the cold routes in its own launch
            _, sorted_ids, expert_ids, post_padded = aligned
        else:
            sorted_ids, expert_ids, post_padded = _mmq_align(
                ids, block, w13_qweight.shape[0]
            )
        h = project(
            x,
            w13_qweight,
            sorted_ids,
            expert_ids,
            post_padded,
            w13_type,
            inter2,
            top_k,
            tokens,
            block,
        )
        if kernel == "vecm" and select_decode_swiglu_q8(h, swiglu_limit, collector):
            # Decode pack: the SwiGLU and the down projection's activation quantisation
            # in one launch, over the rows of the cold routes only (the two launches
            # below walk every route's row); the projection then takes the quantised
            # rows as they are. Same bits per cold route.
            a, quantized = _swiglu_q8(h, ids, swiglu_limit)
            y = _vecm_project_q8(
                a,
                quantized,
                w2_qweight,
                sorted_ids,
                expert_ids,
                post_padded,
                w2_type,
                rows2,
                tokens * top_k,
                block,
                lanes,
            )
        else:
            a = _clamped_swiglu(h, swiglu_limit)
            if collector is not None:
                collector.accumulate(layer_id, x, a, cold_ids)
            y = project(
                a,
                w2_qweight,
                sorted_ids,
                expert_ids,
                post_padded,
                w2_type,
                rows2,
                1,
                tokens * top_k,
                block,
            )
    elif kernel == "vec" and select_decode_vec_pack(tokens, top_k):
        # Decode pack on the vector kernel's own path (one grid: no chunks). The
        # kernel writes every element of its output with this layer's experts as its
        # range (zero for a route that is not cold, without reading a weight or an
        # activation), so neither buffer is filled first. The SwiGLU's launch leaves
        # the rows of the other routes unwritten in a and in the Q8_1 rows: the down
        # projection reads a row of them for a cold route only. Same bits per route
        # as the launches below, and y is the same in every element.
        routes = tokens * top_k
        h = _vec_project(
            x,
            w13_qweight,
            ids,
            top_k,
            w13_type,
            inter2,
            tokens,
            out=x.new_empty((routes, inter2)),
        )
        if select_decode_swiglu_q8(h, swiglu_limit, collector):
            a, quantized = _swiglu_q8(h, ids, swiglu_limit)
            y = _vec_project_q8(a, quantized, w2_qweight, ids, w2_type, rows2, routes)
        else:
            a = _clamped_swiglu(h, swiglu_limit)
            if collector is not None:
                collector.accumulate(layer_id, x, a, cold_ids)
            y = _vec_project(
                a,
                w2_qweight,
                ids,
                1,
                w2_type,
                rows2,
                routes,
                out=x.new_empty((routes, rows2)),
            )
    else:
        # The vector kernel's grid holds tokens * top_k <= 65535 rows: an eager
        # prefill above that runs in chunks (no captured batch comes near it).
        # "dequant": the same steps with dequantise-and-multiply in place of the
        # kernel, for each type the dequantise kernel serves.
        dequant = kernel == "dequant"
        project13 = (
            _dequant_project if dequant and _dequant_serves(w13_type) else _vec_project
        )
        project2 = (
            _dequant_project if dequant and _dequant_serves(w2_type) else _vec_project
        )
        step = VEC_MAX_ROWS // top_k
        parts = []
        for start in range(0, tokens, step):
            end = min(tokens, start + step)
            xs = x if (start, end) == (0, tokens) else x[start:end].contiguous()
            part_ids = (
                ids if (start, end) == (0, tokens) else ids[start:end].contiguous()
            )
            h = project13(
                xs, w13_qweight, part_ids, top_k, w13_type, inter2, end - start
            )
            a = _clamped_swiglu(h, swiglu_limit)
            if collector is not None:
                collector.accumulate(layer_id, xs, a, cold_ids[start:end])
            parts.append(
                project2(
                    a, w2_qweight, part_ids, 1, w2_type, rows2, (end - start) * top_k
                )
            )
        y = parts[0] if len(parts) == 1 else torch.cat(parts)
    if rows_only:
        return y
    if kernel in ("vec", "vecm") and select_decode_sum_fold(y, top_k, fold_into):
        # Decode pack: route weights, the sum over top-k and the add into the hot
        # tier's output in one launch that reads the rows of the cold routes only,
        # in the rounding and order of the three launches below.
        return _dense_sum_fold(y, topk_weights, ids, fold_into)
    out = _weight_and_sum(y, topk_weights, ids, tokens, top_k)
    return out if fold_into is None else fold_into.add_(out)


class _SlotOffsetCollector:
    """The imatrix collector seen from one cold group: the group's local slot ids
    become the layer's slots (group-major: local + lo) before they are counted."""

    def __init__(self, collector: HotColdImatrixCollector, lo: int):
        self.collector, self.lo = collector, lo

    def accumulate(self, layer_id, x, a, ids):
        slots = torch.where(ids >= 0, ids + self.lo, torch.full_like(ids, -1))
        self.collector.accumulate(layer_id, x, a, slots)


# The paths whose ops take a cold group's expert range and the shared output buffer
# (expert_range, out). A group whose slots start above 0 runs on these only; the first
# group (slots from 0) may take any path, its kernel's own expert count being the end
# of its range.
_RANGE_PATHS = frozenset({"vec", "vecm", "mmq", "wide", "staged"})


def _group_path(tokens: int, w13_type: int, w2_type: int, kernel=None) -> tuple:
    """(path, block) of a cold group's projections at this token count, as cold_moe
    chooses them for a one-type layer of its types: 'vec', 'vecm', 'mmq' (the 16-route
    MMQ), 'wide', 'staged', 'f16_staged' or 'dequant'; block = routes a block (0 for
    the paths without an alignment)."""
    chosen = (
        kernel if kernel is not None else select_cold_kernel(tokens, w13_type, w2_type)
    )
    if chosen in ("vec", "dequant"):
        return chosen, 0
    if chosen == "vecm":
        return "vecm", envs.SGLANG_HOTCOLD_VECM_ROUTES.get()
    staged = select_mmq_staged(tokens, w13_type, w2_type)
    if staged:
        if select_prefill_float(tokens, w13_type, w2_type):
            return "f16_staged", staged
        return "staged", staged
    wide = select_mmq_wide(tokens, w13_type, w2_type)
    if wide:
        return "wide", wide
    block = select_mmq_block(tokens, w13_type)
    if select_mmq_block(tokens, w2_type) != block:
        raise RuntimeError("the cold w13 and w2 types need one MMQ block size")
    return "mmq", block


def select_cold_group_paths(
    tokens: int, groups: tuple, kernel=None, top_k: int = 1
) -> Optional[tuple]:
    """((path, block), ...) a group of a layer of several cold groups for one call
    (cold_moe_groups): each group's path and block are those a one-type layer of its
    types takes at this token count. None when the layer runs its groups one after
    the other instead: a group on dequantise-and-multiply, the vector kernel above its
    route limit, or a group whose slots start above 0 on a path whose kernel takes no
    expert range (a path outside _RANGE_PATHS): such a group would leave its fast path
    for the kernel every type has, which costs more than the loop's own alignment. One
    answer per (tokens, groups): a captured graph and its replay agree."""
    plans = []
    for g in groups:
        path, block = _group_path(tokens, g.w13_type, g.w2_type, kernel)
        if path == "dequant" or (g.lo > 0 and path not in _RANGE_PATHS):
            return None
        if path == "vec" and tokens * top_k > VEC_MAX_ROWS:
            return None
        plans.append((path, block))
    return tuple(plans)


# The paths on which one launch makes a projection of every cold group of a layer (one
# module a list of the groups' types: gguf_moe_vec_fused.py for the vector kernels,
# gguf_moe_mmq_staged.py for the staged MMQ).
_FUSED_PATHS = frozenset({"vec", "vecm", "staged"})


def select_group_fused(plans: tuple, types) -> Optional[str]:
    """The path on which ONE launch makes a projection of every cold group of a layer
    ('vec', 'vecm' or 'staged'; SGLANG_HOTCOLD_GROUP_FUSED), or None: one launch a
    group. One launch when every group takes that same path and block and the fused
    kernels are built for the types of this projection (``types``: one a group). Same
    bits either way; one answer per (plans, types), so a captured graph and its
    replay agree."""
    if len(plans) < 2 or not envs.SGLANG_HOTCOLD_GROUP_FUSED.get():
        return None
    path, block = plans[0]
    if path not in _FUSED_PATHS or any(plan != plans[0] for plan in plans):
        return None
    if _cold_kernel_mode() == "legacy":
        return None
    if path == "staged":
        from sglang.kernels.ops.moe.gguf_moe_mmq_staged import (
            gguf_moe_mmq_staged_fused_serves,
        )

        return path if gguf_moe_mmq_staged_fused_serves(types, block) else None
    from sglang.kernels.ops.moe.gguf_moe_vec_fused import gguf_moe_vec_fused_serves

    return path if gguf_moe_vec_fused_serves(types) else None


def _groups_in_one_range(groups, weights) -> bool:
    """Whether the groups' slots follow each other from the first group's first slot
    up and each weight tensor (``weights``: one a group) holds its group's experts:
    the one launch takes the first group's first expert and finds every tensor's
    range from the tensors' shapes. ColdGGUFExperts' groups always do; for any other
    list each group launches with its own range instead. Static per layer."""
    lo = groups[0].lo
    for g, weight in zip(groups, weights):
        if g.lo != lo or g.hi <= g.lo or weight.shape[0] != g.hi - g.lo:
            return False
        lo = g.hi
    return True


def _mmq_staged_fused_project(
    x,
    weights,
    types,
    first,
    sorted_ids,
    expert_ids,
    post_padded,
    rows,
    top_k,
    tokens,
    wide,
    **compact,
):
    """The staged MMQ projection of every cold group in one launch; ``compact``:
    sorted_rows with out_rows (the compact gate/up rows) or row_count (the down
    projection of a compact call), as _mmq_staged_project and
    _mmq_staged_project_counted pass them."""
    from sglang.kernels.ops.moe.gguf_moe_mmq_staged import gguf_moe_mmq_staged_fused

    return gguf_moe_mmq_staged_fused(
        x,
        weights,
        types,
        sorted_ids,
        expert_ids,
        post_padded,
        rows,
        top_k,
        tokens,
        wide,
        zero_init=False,
        first_expert=first,
        **compact,
    )


def _fused_project(
    path,
    inp,
    groups,
    weights,
    types,
    block,
    ids,
    aligns,
    rows,
    top_k,
    tokens,
    lanes,
    quantized,
):
    """One projection of every cold group in one launch (select_group_fused): the
    rows of all cold routes, [tokens * top_k, rows] (not zero-filled, as the groups'
    own launches leave it). The groups' slots are consecutive ranges in ascending
    order (_groups_in_one_range), which is what the kernels take."""
    first = groups[0].lo
    if path == "staged":
        return _mmq_staged_fused_project(
            inp, weights, types, first, *aligns[block], rows, top_k, tokens, block
        )
    from sglang.kernels.ops.moe.gguf_moe_vec_fused import (
        gguf_moe_vec_fused,
        gguf_moe_vec_multi_fused,
    )

    if path == "vec":
        return gguf_moe_vec_fused(
            inp,
            weights,
            types,
            ids,
            top_k,
            rows,
            tokens,
            rows_per_block=_vec_rows_per_block(),
            quantized_input=quantized,
            first_expert=first,
            out=inp.new_empty((tokens * top_k, rows)),
        )
    sorted_ids, expert_ids, post_padded = aligns[block]
    return gguf_moe_vec_multi_fused(
        inp,
        weights,
        types,
        sorted_ids,
        expert_ids,
        post_padded,
        rows,
        top_k,
        tokens,
        block,
        lanes=envs.SGLANG_HOTCOLD_VECM_LANES.get() if lanes is None else lanes,
        zero_init=False,
        quantized_input=quantized,
        first_expert=first,
    )


def _project_groups(
    inp,
    groups,
    weights,
    types,
    plans,
    ids,
    aligns,
    rows,
    top_k,
    tokens,
    lanes,
    quantized=None,
):
    """One projection of every cold group into one buffer [tokens * top_k, rows]: each
    group writes the rows of its routes (its expert range), on its path. The first
    group makes the buffer when its path takes no range (its op allocates it, as in a
    one-type layer); else the buffer is new and every group writes into it. The vector
    kernels' Q8_1 rows of ``inp`` are made once for every vector-kernel group
    (``quantized``: already made, the decode pack's), the 16-route MMQ's once a layout.
    On the vector kernels and the staged MMQ one launch writes every group's rows
    when the fused kernels serve the groups' types (select_group_fused)."""
    fused = select_group_fused(plans, types)
    if fused is not None and _groups_in_one_range(groups, weights):
        return _fused_project(
            fused,
            inp,
            groups,
            weights,
            types,
            plans[0][1],
            ids,
            aligns,
            rows,
            top_k,
            tokens,
            lanes,
            quantized,
        )
    vec_groups = [i for i, (path, _) in enumerate(plans) if path in ("vec", "vecm")]
    if quantized is None and len(vec_groups) > 1:
        quantized = _vec_quantize(inp, types[vec_groups[0]])
    mmq_layouts = [
        _mmq_layout(t) if p == "mmq" else None for t, (p, _) in zip(types, plans)
    ]
    mmq_scratch = {}
    out = None
    if plans[0][0] in _RANGE_PATHS:
        out = inp.new_empty((tokens * top_k, rows))
    for i, g in enumerate(groups):
        path, block = plans[i]
        weight, qtype = weights[i], types[i]
        sorted_ids, expert_ids, post_padded = aligns.get(block, (None, None, None))
        kw = {}
        if path in _RANGE_PATHS:
            kw = {"expert_range": (g.lo, g.hi), "out": out}
        if path == "vec":
            if quantized is not None:
                kw.update(quantized_input=quantized, prequantized=True)
            result = _vec_project(inp, weight, ids, top_k, qtype, rows, tokens, **kw)
        elif path == "vecm":
            if quantized is not None:
                kw["quantized_input"] = quantized
            result = _vecm_project(
                inp,
                weight,
                sorted_ids,
                expert_ids,
                post_padded,
                qtype,
                rows,
                top_k,
                tokens,
                block,
                lanes,
                **kw,
            )
        elif path == "mmq":
            layout = mmq_layouts[i]
            if layout in mmq_scratch:
                kw.update(quantized_input=mmq_scratch[layout], prequantized=True)
            elif mmq_layouts.count(layout) > 1:
                mmq_scratch[layout] = torch.empty(
                    (inp.shape[1] // 128, tokens, 36),
                    dtype=torch.int32,
                    device=inp.device,
                )
                kw["quantized_input"] = mmq_scratch[layout]
            result = _mmq_project(
                inp,
                weight,
                sorted_ids,
                expert_ids,
                post_padded,
                qtype,
                rows,
                top_k,
                tokens,
                block,
                **kw,
            )
        else:
            project = {
                "wide": _mmq_wide_project,
                "staged": _mmq_staged_project,
                "f16_staged": _f16_staged_project,
            }[path]
            result = project(
                inp,
                weight,
                sorted_ids,
                expert_ids,
                post_padded,
                qtype,
                rows,
                top_k,
                tokens,
                block,
                **kw,
            )
        if out is None:
            out = result
    return out


def _cold_moe_one_call(
    x,
    groups,
    weights,
    plans,
    topk_weights,
    ids,
    swiglu_limit,
    *,
    layer_id,
    collector,
    fold_into,
    aligned,
):
    """cold_moe_groups' call on the kernels (plans: select_cold_group_paths)."""
    tokens, top_k = ids.shape
    routes = tokens * top_k
    num_cold = max(g.hi for g in groups)
    inter2, rows2 = weights[0][0].shape[1], weights[0][1].shape[1]
    paths = [path for path, _ in plans]
    # One alignment over all cold slots a block size (one for the groups of one kernel
    # family; the route split's for its block): a group's blocks are its own experts'.
    aligns = {}
    for path, block in plans:
        if block and block not in aligns:
            if aligned is not None and aligned[0] == block:
                aligns[block] = tuple(aligned[1:])
            else:
                aligns[block] = _mmq_align(ids, block, num_cold)
    lanes = select_vecm_lanes(tokens) if "vecm" in paths else None
    if lanes is not None and lanes == envs.SGLANG_HOTCOLD_VECM_LANES.get():
        lanes = None  # the op's own reading of the switch, as cold_moe
    w13s = [w13 for w13, _ in weights]
    w2s = [w2 for _, w2 in weights]
    t13 = [g.w13_type for g in groups]
    t2 = [g.w2_type for g in groups]
    if (
        all(path == "staged" for path in paths)
        and len(aligns) == 1
        and "staged" in _RANGE_PATHS
        and select_prefill_compact(x, top_k, collector, swiglu_limit)
    ):
        ((block, (sorted_ids, expert_ids, post_padded)),) = aligns.items()
        # the compact rows (cold_moe): one row map for all groups, each group's staged
        # calls write the compact rows of its routes
        rows, sorted_rows, count = _compact_row_map(ids, sorted_ids, post_padded)
        first = groups[0].lo
        if select_group_fused(plans, t13) is not None and _groups_in_one_range(
            groups, w13s
        ):
            # one launch for the groups (and one quantisation of x)
            h = _mmq_staged_fused_project(
                x,
                w13s,
                t13,
                first,
                sorted_ids,
                expert_ids,
                post_padded,
                inter2,
                top_k,
                tokens,
                block,
                sorted_rows=sorted_rows,
                out_rows=routes,
            )
        else:
            h = x.new_empty((routes, inter2))
            for g, w13 in zip(groups, w13s):
                _mmq_staged_project(
                    x,
                    w13,
                    sorted_ids,
                    expert_ids,
                    post_padded,
                    g.w13_type,
                    inter2,
                    top_k,
                    tokens,
                    block,
                    sorted_rows=sorted_rows,
                    out_rows=routes,
                    expert_range=(g.lo, g.hi),
                    out=h,
                )
        a = _counted_swiglu(h, count, swiglu_limit)
        if select_group_fused(plans, t2) is not None and _groups_in_one_range(
            groups, w2s
        ):
            y = _mmq_staged_fused_project(
                a,
                w2s,
                t2,
                first,
                sorted_rows,
                expert_ids,
                post_padded,
                rows2,
                1,
                routes,
                block,
                row_count=count,
            )
        else:
            y = x.new_empty((routes, rows2))
            for g, w2 in zip(groups, w2s):
                _mmq_staged_project_counted(
                    a,
                    w2,
                    sorted_rows,
                    expert_ids,
                    post_padded,
                    g.w2_type,
                    rows2,
                    routes,
                    block,
                    count,
                    expert_range=(g.lo, g.hi),
                    out=y,
                )
        out = _compact_weight_and_sum(y, topk_weights, rows)
        return out if fold_into is None else fold_into.add_(out)
    h = _project_groups(
        x, groups, w13s, t13, plans, ids, aligns, inter2, top_k, tokens, lanes
    )
    decode = all(path in ("vec", "vecm") for path in paths)
    quantized = None
    if decode and select_decode_swiglu_q8(h, swiglu_limit, collector):
        # the decode pack's SwiGLU and Q8_1 rows of the cold routes, once for all groups
        a, quantized = _swiglu_q8(h, ids, swiglu_limit)
    else:
        a = _clamped_swiglu(h, swiglu_limit)
        if collector is not None:
            collector.accumulate(layer_id, x, a, ids)
    y = _project_groups(
        a, groups, w2s, t2, plans, ids, aligns, rows2, 1, routes, lanes, quantized
    )
    if decode and select_decode_sum_fold(y, top_k, fold_into):
        return _dense_sum_fold(y, topk_weights, ids, fold_into)
    out = _weight_and_sum(y, topk_weights, ids, tokens, top_k)
    return out if fold_into is None else fold_into.add_(out)


def cold_moe_groups(
    x: torch.Tensor,
    groups: tuple,
    weights: tuple,
    slot_tables: tuple,
    topk_weights: torch.Tensor,
    cold_ids: torch.Tensor,
    swiglu_limit: Optional[float],
    *,
    layer_id: int = -1,
    reference_weights: Optional[tuple] = None,
    collector: Optional[HotColdImatrixCollector] = None,
    use_kernels: Optional[bool] = None,
    kernel: Optional[str] = None,
    fold_into: Optional[torch.Tensor] = None,
    aligned: Optional[tuple] = None,
) -> torch.Tensor:
    """cold_moe for a layer whose cold experts are in several groups of their own
    ggml types (``groups``: ColdGroupSlots, contiguous slot ranges; ``weights``: each
    group's (w13_qweight, w2_qweight); ``slot_tables``: each group's int32
    [num_cold + 1] table from ``cold_ids + 1`` to the group's local slot, -1 outside).

    On the kernels, one call (select_cold_group_paths): one alignment of the routes
    over all cold slots (the slots are group-major, so a group's experts are one
    range; ``aligned``: the route split's, as for cold_moe), the gate/up projection
    once a group into one buffer (each group's kernel takes its expert range and
    skips the others' routes), one activation over all routes, the down projection
    once a group into one buffer, one route-weight-and-sum. Each group's kernel is
    the one a one-type layer of its types takes at this token count (see
    select_cold_group_paths for the exceptions, all of the same bits). A route's row
    is bit for bit the one a one-type layer of its group's type gives, and the sum is
    that layer's sum. Nothing is read on the host: the call can be captured in a
    CUDA graph, and a group with no route in the batch still launches.

    Off the kernels (the CPU reference) and when select_cold_group_paths gives None,
    the group loop below."""
    tokens = x.shape[0]
    if use_kernels is None:
        use_kernels = x.is_cuda
    if use_kernels and tokens > 0:
        plans = select_cold_group_paths(tokens, groups, kernel, cold_ids.shape[1])
        if plans is not None and any(g.w13_type in FITQ_COLD_TYPES for g in groups):
            from sglang.srt.layers.quantization.hotcold_fitq import fitq_cold_moe

            return fitq_cold_moe(
                x,
                groups,
                weights,
                topk_weights,
                cold_ids,
                swiglu_limit,
                plans=plans,
                layer_id=layer_id,
                collector=collector,
                fold_into=fold_into,
                aligned=aligned,
            )
        if plans is not None:
            ids = (
                cold_ids
                if cold_ids.dtype == torch.int32
                else cold_ids.clamp_min(-1).to(torch.int32)
            ).contiguous()
            return _cold_moe_one_call(
                x,
                groups,
                weights,
                plans,
                topk_weights,
                ids,
                swiglu_limit,
                layer_id=layer_id,
                collector=collector,
                fold_into=fold_into,
                aligned=aligned,
            )
    return _cold_moe_group_loop(
        x,
        groups,
        weights,
        slot_tables,
        topk_weights,
        cold_ids,
        swiglu_limit,
        layer_id=layer_id,
        reference_weights=reference_weights,
        collector=collector,
        use_kernels=use_kernels,
        kernel=kernel,
        fold_into=fold_into,
    )


def _cold_moe_group_loop(
    x: torch.Tensor,
    groups: tuple,
    weights: tuple,
    slot_tables: tuple,
    topk_weights: torch.Tensor,
    cold_ids: torch.Tensor,
    swiglu_limit: Optional[float],
    *,
    layer_id: int = -1,
    reference_weights: Optional[tuple] = None,
    collector: Optional[HotColdImatrixCollector] = None,
    use_kernels: Optional[bool] = None,
    kernel: Optional[str] = None,
    fold_into: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """cold_moe_groups as a loop over the groups.

    Each group runs cold_moe on its own routes (the others at -1), on the kernels of
    its types as a one-type layer chooses them, up to the projected rows; the rows of
    its routes are written into one shared buffer and the route weights and the sum
    over top-k run once over all routes, as in a one-type layer. A route's row is
    bit for bit the one a one-type layer of its group's type gives, and the sum is
    that layer's sum. The group loop is fixed at load: nothing is read on the host,
    so the call can be captured in a CUDA graph."""
    tokens = x.shape[0]
    top_k = cold_ids.shape[1]
    hidden = weights[0][1].shape[1]
    if tokens == 0:
        if fold_into is not None:
            return fold_into
        return x.new_zeros((0, hidden))
    if use_kernels is None:
        use_kernels = x.is_cuda
    if use_kernels:
        ids = (
            cold_ids
            if cold_ids.dtype == torch.int32
            else cold_ids.clamp_min(-1).to(torch.int32)
        ).contiguous()
    else:
        ids = cold_ids
    index = (ids + 1).reshape(-1)
    y = None
    kernels = []
    for i, group in enumerate(groups):
        ids_g = slot_tables[i].index_select(0, index).view(ids.shape)
        if ids_g.dtype != ids.dtype:
            ids_g = ids_g.to(ids.dtype)
        chosen = None
        if use_kernels:
            chosen = (
                kernel
                if kernel is not None
                else select_cold_kernel(tokens, group.w13_type, group.w2_type)
            )
        kernels.append(chosen)
        w13, w2 = weights[i]
        y_g = cold_moe(
            x,
            w13,
            w2,
            topk_weights,
            ids_g,
            group.w13_type,
            group.w2_type,
            swiglu_limit,
            layer_id=layer_id,
            reference_weights=None
            if reference_weights is None
            else reference_weights[i],
            collector=(
                None if collector is None else _SlotOffsetCollector(collector, group.lo)
            ),
            use_kernels=use_kernels,
            kernel=chosen,
            rows_only=True,
        )
        if y is None:
            # the first group's buffer is the shared one: the other groups write the
            # rows of their routes into it
            y = y_g
        else:
            torch.where((ids_g >= 0).view(-1, 1), y_g, y, out=y)
    if not use_kernels:
        out = _reference_weight_and_sum(y, topk_weights, ids, tokens, top_k)
        return out if fold_into is None else fold_into.add_(out)
    if all(k in ("vec", "vecm") for k in kernels) and select_decode_sum_fold(
        y, top_k, fold_into
    ):
        return _dense_sum_fold(y, topk_weights, ids, fold_into)
    out = _weight_and_sum(y, topk_weights, ids, tokens, top_k)
    return out if fold_into is None else fold_into.add_(out)


class ColdGGUFExperts(nn.Module):
    """The cold experts of one layer, packed ggml rows by slot.

    ``groups`` (a format 2 layer with several cold groups: ColdGroupSlots, the
    contiguous slot ranges of hotcold_manifest.groups_of): one parameter pair a
    group, ``w13_qweight_<group>`` / ``w2_qweight_<group>``, each of its own type,
    and the forward runs cold_moe_groups. Without it (or with one group) the layer
    is the one-type layer it always was: ``w13_qweight`` / ``w2_qweight``."""

    def __init__(
        self,
        *,
        num_cold: int,
        hidden_size: int,
        intermediate_size: int,
        w13_type: Optional[int],
        w2_type: Optional[int],
        swiglu_limit: Optional[float],
        layer_id: int,
        groups: Optional[tuple] = None,
    ):
        super().__init__()
        self.num_cold = num_cold
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.swiglu_limit = swiglu_limit
        self.layer_id = layer_id
        self.groups = None
        if groups is not None and len(groups) > 1:
            self._init_groups(tuple(groups))
            return
        if groups is not None:
            w13_type, w2_type = groups[0].w13_type, groups[0].w2_type
        self.w13_type = int(w13_type)
        self.w2_type = int(w2_type)
        self.w13_qweight = Parameter(
            torch.empty(
                num_cold,
                2 * intermediate_size,
                cold_row_bytes(w13_type, hidden_size),
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        self.w2_qweight = Parameter(
            torch.empty(
                num_cold,
                hidden_size,
                cold_row_bytes(w2_type, intermediate_size),
                dtype=torch.uint8,
            ),
            requires_grad=False,
        )
        for p in (self.w13_qweight, self.w2_qweight):
            p.weight_loader = self.weight_loader
        self._reference = None
        self._loaded = {"w13": set(), "w2": False}

    def _init_groups(self, groups: tuple) -> None:
        lo = 0
        for g in groups:
            if g.lo != lo or g.hi <= g.lo:
                raise ValueError(
                    f"hot/cold layer {self.layer_id}: cold groups must be contiguous "
                    f"non-empty slot ranges from 0, got {[(g.name, g.lo, g.hi) for g in groups]}"
                )
            lo = g.hi
        coded = [g.w13_type for g in groups if g.w13_type in FITQ_COLD_TYPES]
        if len(set(coded)) != len(coded):
            raise ValueError(
                f"hot/cold layer {self.layer_id}: one cold group at most in one FITQ "
                f"code, got the types {coded}"
            )
        if lo != self.num_cold:
            raise ValueError(
                f"hot/cold layer {self.layer_id}: the cold groups cover {lo} slots of "
                f"{self.num_cold}"
            )
        self.groups = groups
        self.w13_type = self.w2_type = None
        for g in groups:
            w13 = Parameter(
                torch.empty(
                    g.count,
                    2 * self.intermediate_size,
                    cold_row_bytes(g.w13_type, self.hidden_size),
                    dtype=torch.uint8,
                ),
                requires_grad=False,
            )
            w2 = Parameter(
                torch.empty(
                    g.count,
                    self.hidden_size,
                    cold_row_bytes(g.w2_type, self.intermediate_size),
                    dtype=torch.uint8,
                ),
                requires_grad=False,
            )
            self.register_parameter(f"w13_qweight_{g.name}", w13)
            self.register_parameter(f"w2_qweight_{g.name}", w2)
            for p in (w13, w2):
                p.weight_loader = self.weight_loader
            # cold slot + 1 -> the group's own slot, -1 for a slot of another group
            # and for the padded or hot route (entry 0)
            table = torch.full((self.num_cold + 1,), -1, dtype=torch.int32)
            table[g.lo + 1 : g.hi + 1] = torch.arange(g.count, dtype=torch.int32)
            self.register_buffer(f"slot_table_{g.name}", table, persistent=False)
        self._reference = None
        self._loaded = {g.name: {"w13": set(), "w2": False} for g in groups}

    def group_weights(self) -> tuple:
        """((w13, w2), ...) a group, in group order (a one-type layer: one pair)."""
        if self.groups is None:
            return ((self.w13_qweight, self.w2_qweight),)
        return tuple(
            (
                getattr(self, f"w13_qweight_{g.name}"),
                getattr(self, f"w2_qweight_{g.name}"),
            )
            for g in self.groups
        )

    def qweights(self) -> list:
        """Every cold parameter: [w13, w2] of a one-type layer, else a pair a group."""
        return [p for pair in self.group_weights() for p in pair]

    def _param_role(self, param: Parameter):
        """(projection pair, group name or None, w13 type, w2 type) of a parameter."""
        if self.groups is None:
            if param is self.w13_qweight:
                return "w13", None, self.w13_type, self.w2_type
            if param is self.w2_qweight:
                return "w2", None, self.w13_type, self.w2_type
            return None, None, None, None
        for g, (w13, w2) in zip(self.groups, self.group_weights()):
            if param is w13:
                return "w13", g.name, g.w13_type, g.w2_type
            if param is w2:
                return "w2", g.name, g.w13_type, g.w2_type
        return None, None, None, None

    def weight_loader(
        self, param: Parameter, loaded: torch.Tensor, shard_id: Optional[int]
    ) -> None:
        if loaded.dtype != torch.uint8:
            raise TypeError(
                f"cold tensor dtype {loaded.dtype}, expected uint8 (layer {self.layer_id})"
            )
        inter = self.intermediate_size
        role, group, w13_type, w2_type = self._param_role(param)
        loaded_of = self._loaded if group is None else self._loaded[group]
        if role == "w13":
            if shard_id not in (0, 1):
                raise ValueError(
                    f"w13 shard id must be 0 (gate) or 1 (up), got {shard_id}"
                )
            target = param.data[:, shard_id * inter : (shard_id + 1) * inter]
            loaded_of["w13"].add(shard_id)
        elif role == "w2":
            target = param.data
            loaded_of["w2"] = True
        else:
            raise ValueError("not a cold parameter of this layer")
        if tuple(loaded.shape) != tuple(target.shape):
            raise ValueError(
                f"cold tensor of layer {self.layer_id} has shape {tuple(loaded.shape)}, "
                f"expected {tuple(target.shape)} (ggml types {w13_type}/{w2_type})"
                + ("" if group is None else f", cold group {group}")
            )
        ggml_type = w13_type if role == "w13" else w2_type
        name = f"cold tensor {role} of layer {self.layer_id}" + (
            "" if group is None else f", cold group {group}"
        )
        if ggml_type in COLD_NT_TYPES:
            check_cold_nt_rows(
                loaded, self.hidden_size if role == "w13" else inter, name
            )
        target.copy_(loaded)
        if ggml_type in FITQ_COLD_TYPES:
            # on the parameter's device: every packed value is decoded once
            others = self._loaded_fitq_inputs(param, shard_id) if role == "w13" else ()
            check_cold_fitq(target, ggml_type, name, role == "w13", others)
            param.fitq_input_block = None  # hotcold_fitq_codes.py reads it again
        self._reference = None

    def _loaded_fitq_inputs(self, param: Parameter, shard_id: int) -> list:
        """(type, matrices) of the layer's loaded gate and up halves in FITQ codes, of
        every group, without the half ``shard_id`` of ``param``: all of them read one
        rotated copy of the layer's input."""
        inter = self.intermediate_size
        halves = []
        for w13, _ in self.group_weights():
            _, group, w13_type, _ = self._param_role(w13)
            loaded = self._loaded if group is None else self._loaded[group]
            if w13_type in FITQ_COLD_TYPES:
                halves += [
                    (w13_type, w13.data[:, i * inter : (i + 1) * inter])
                    for i in sorted(loaded["w13"])
                    if w13 is not param or i != shard_id
                ]
        return halves

    def check_kernels(self) -> None:
        """At load on CUDA: build the kernels this layer will run (the JIT compiles
        here instead of at the first request) and refuse a type they lack. A layer
        of several cold groups builds every group's."""
        if self.groups is not None:
            if any(g.w13_type in FITQ_COLD_TYPES for g in self.groups):
                self._check_fitq_kernels()
                return
            for g, pair in zip(self.groups, self.group_weights()):
                if not pair[0].is_cuda:
                    return
                self._check_kernels_of(
                    g.w13_type, g.w2_type, g.count, pair, group=g.name
                )
            self._check_group_call_kernels()
            return
        if not self.w13_qweight.is_cuda:
            return
        if self.w13_type in FITQ_COLD_TYPES:
            self._check_fitq_kernels()
            return
        self._check_kernels_of(
            self.w13_type,
            self.w2_type,
            self.num_cold,
            (self.w13_qweight, self.w2_qweight),
        )

    def _check_fitq_kernels(self) -> None:
        """check_kernels of a layer with experts in FITQ's codes: the kernels of
        its own call, and those of each other group alone (the group loop's, and the
        activation and sum launches they share)."""
        from sglang.srt.layers.quantization.hotcold_fitq import build_kernels
        from sglang.srt.model_loader.hotcold_manifest import ColdGroupSlots

        if not self.group_weights()[0][0].is_cuda:
            return
        groups = self.groups or (
            ColdGroupSlots("fitq", self.w13_type, self.w2_type, 0, self.num_cold),
        )
        for g, pair in zip(groups, self.group_weights()):
            if g.w13_type not in FITQ_COLD_TYPES:
                self._check_kernels_of(
                    g.w13_type, g.w2_type, g.count, pair, group=g.name
                )
        shapes = (2 * self.intermediate_size, self.hidden_size)
        build_kernels(groups, shapes, self.swiglu_limit, self.group_weights())

    def _check_group_call_kernels(self) -> None:
        """The builds of the groups' one call (cold_moe_groups) beyond each group's
        own: a path a group takes there and not alone (a fast path's place given to the
        kernel every type has, the block the aligned groups share) and the decode
        pack's SwiGLU with Q8_1, at every token count that changes the answer."""
        mode = _cold_kernel_mode()
        counts = {
            1,
            envs.SGLANG_HOTCOLD_VEC_MULTI_MIN_TOKENS.get(),
            envs.SGLANG_HOTCOLD_MMQ_MIN_TOKENS.get(),
            envs.SGLANG_HOTCOLD_MMQ_MIN_TOKENS.get() + 1,
            envs.SGLANG_HOTCOLD_MMQ_WIDE_MIN_TOKENS.get(),
        }
        builds = set()
        fused = set()
        decode = False
        for tokens in sorted(t for t in counts if t > 0):
            plans = select_cold_group_paths(tokens, self.groups)
            if plans is None:
                continue
            decode |= all(path in ("vec", "vecm") for path, _ in plans)
            for g, (path, block) in zip(self.groups, plans):
                for t in sorted({g.w13_type, g.w2_type}):
                    builds.add((path, t, block))
            # one launch for the groups: a module a list of types, per projection
            for types in (
                tuple(g.w13_type for g in self.groups),
                tuple(g.w2_type for g in self.groups),
            ):
                if select_group_fused(plans, types) is not None:
                    fused.add((plans[0][0], types, plans[0][1]))
        bf16 = torch.bfloat16
        if fused:
            from sglang.kernels.ops.moe.gguf_moe_mmq_staged import (
                _jit_gguf_moe_mmq_staged_fused_module,
            )
            from sglang.kernels.ops.moe.gguf_moe_vec_fused import (
                _jit_gguf_moe_vec_fused_module,
            )

            for path, types, block in sorted(fused):
                if path == "vec":
                    _jit_gguf_moe_vec_fused_module(
                        bf16, types, 0, _vec_rows_per_block()
                    )
                elif path == "vecm":
                    _jit_gguf_moe_vec_fused_module(bf16, types, block)
                else:
                    _jit_gguf_moe_mmq_staged_fused_module(bf16, types, block)
        for path, t, block in sorted(builds):
            if path == "vec":
                _build_vec(t)
            elif path == "vecm":
                _build_vecm(t, block)
            elif path == "mmq":
                from sglang.kernels.ops.moe.gguf_moe_mmq import _jit_gguf_moe_mmq_module

                _jit_gguf_moe_mmq_module(bf16, t, block)
            elif path == "wide":
                from sglang.kernels.ops.moe.gguf_moe_mmq_wide import (
                    _jit_gguf_moe_mmq_wide_module,
                )

                _jit_gguf_moe_mmq_wide_module(bf16, t, block, True)
            elif path == "staged":
                from sglang.kernels.ops.moe.gguf_moe_mmq_staged import (
                    _jit_gguf_moe_mmq_staged_module,
                )

                _jit_gguf_moe_mmq_staged_module(bf16, t, block)
            elif path == "f16_staged":
                from sglang.kernels.ops.moe.gguf_moe_f16_staged import (
                    _jit_gguf_moe_f16_staged_module,
                )

                _jit_gguf_moe_f16_staged_module(bf16, t, block)
        if (
            decode
            and mode != "legacy"
            and self.swiglu_limit is not None
            and envs.SGLANG_HOTCOLD_DECODE_SWIGLU_Q8.get()
        ):
            from sglang.kernels.ops.moe.gguf_moe_cold_swiglu import (
                _jit_gguf_moe_cold_swiglu_q8_module,
            )

            _jit_gguf_moe_cold_swiglu_q8_module(bf16)
        key = tuple((g.w13_type, g.w2_type) for g in self.groups)
        if key not in _GROUP_CALLS_LOGGED:
            _GROUP_CALLS_LOGGED.add(key)
            logger.info(
                "hot/cold cold groups %s: one call a layer (one alignment, activation "
                "and sum; each group's projections on its own kernels%s), paths %s",
                "+".join(f"{a}/{b}" for a, b in key),
                (
                    "; one launch a projection for all groups on "
                    + ", ".join(sorted({path for path, _, _ in fused}))
                    if fused
                    else ""
                ),
                "; ".join(
                    f"{t} tokens "
                    + (
                        "group loop"
                        if plans is None
                        else ", ".join(
                            f"{p}{'/' + str(b) if b else ''}" for p, b in plans
                        )
                    )
                    for t in sorted(t for t in counts if t > 0)
                    for plans in [select_cold_group_paths(t, self.groups)]
                ),
            )

    def _check_kernels_of(
        self,
        w13_type: int,
        w2_type: int,
        num_cold: int,
        pair: tuple,
        group: Optional[str] = None,
    ) -> None:
        """check_kernels for one type pair: a one-type layer, or one cold group
        (``group``: its kernels log once a process a type pair, on a line of their
        own; the route split groups its routes when the layer's one call runs the
        multi-route vector kernel, select_decode_align_groups)."""
        types = sorted({w13_type, w2_type})
        if select_cold_kernel(0, w13_type, w2_type) == "dequant":
            self._check_dequant_kernels(types, w13_type, w2_type, pair, group)
            return
        for t in types:
            try:
                _build_vec(t)
            except ValueError as e:
                raise RuntimeError(
                    f"hot/cold layer {self.layer_id}: the GGUF vector kernel does not "
                    f"serve cold type {t} (IQ4_KS = 144 and IQ2_KS = 145 need the GGUF MoE"
                    f" kernels that add those types): {e}"
                ) from e
        # The MMQ build too, when auto or mmq can take it: a prefill above the
        # token threshold then runs a kernel compiled at load, not at its first call.
        mode = _cold_kernel_mode()
        multi = cold_path_serves("vecm", w13_type, w2_type) and (
            mode == "vecm" or (mode == "auto" and envs.SGLANG_HOTCOLD_VEC_MULTI.get())
        )
        if multi:
            for t in types:
                _build_vecm(t, envs.SGLANG_HOTCOLD_VECM_ROUTES.get())
        # The decode pack's kernels (cold_moe, HotColdFusedMoE.split_routes), built here
        # too: the first decode batch compiles nothing.
        pack = []
        if envs.SGLANG_HOTCOLD_SPLIT_KERNEL.get():
            from sglang.kernels.ops.moe.gguf_moe_split import (
                _jit_gguf_moe_split_module,
            )

            _jit_gguf_moe_split_module()
            pack.append("route split")
            if group is not None:
                # one alignment over the layer's cold slots in the groups' one call
                grouped = multi and bool(
                    select_decode_align_groups(
                        max(1, envs.SGLANG_HOTCOLD_VEC_MULTI_MIN_TOKENS.get()),
                        self.groups,
                        self.num_cold,
                    )
                )
            else:
                grouped = (
                    multi
                    and mode != "legacy"
                    and envs.SGLANG_HOTCOLD_DECODE_ALIGN.get()
                    and _split_align_serves(
                        num_cold, envs.SGLANG_HOTCOLD_VECM_ROUTES.get()
                    )
                )
            if grouped:
                pack.append("cold routes grouped in the split")
        # The vector kernel's own calls take the pack's shape too
        # (select_decode_vec_pack): the SwiGLU with Q8_1 is then built for a type
        # without the multi-route kernel as well, so no call compiles it later.
        vec_pack = mode != "legacy" and bool(envs.SGLANG_HOTCOLD_DECODE_VEC_PACK.get())
        if (
            (multi or vec_pack)
            and mode != "legacy"
            and self.swiglu_limit is not None
            and envs.SGLANG_HOTCOLD_DECODE_SWIGLU_Q8.get()
        ):
            from sglang.kernels.ops.moe.gguf_moe_cold_swiglu import (
                _jit_gguf_moe_cold_swiglu_q8_module,
            )

            _jit_gguf_moe_cold_swiglu_q8_module(torch.bfloat16)
            pack.append("SwiGLU with Q8_1")
        if mode != "legacy" and envs.SGLANG_HOTCOLD_DECODE_SUM_FOLD.get():
            from sglang.kernels.ops.moe.gguf_moe_cold_sum import (
                _jit_gguf_moe_cold_sum_module,
            )

            # built for DeepSeek-V4's top-k of six, as the compact sum below
            _jit_gguf_moe_cold_sum_module(torch.bfloat16, 6, True, True)
            pack.append("sum folded into the hot output")
        if vec_pack:
            pack.append("vector kernel calls packed")
        mmq = mode not in ("vec", "vecm") and set(types) <= _mmq_types()
        # one answer per types: the token count does not enter
        staged = select_mmq_staged(0, w13_type, w2_type) if mmq else 0
        wide = select_mmq_wide(0, w13_type, w2_type) if mmq and not staged else 0
        half_float = bool(staged) and select_prefill_float(0, w13_type, w2_type)
        # the compact rows run on the int8 staged kernel and the clamped SwiGLU (cold_moe)
        compact = (
            bool(staged)
            and not half_float
            and self.swiglu_limit is not None
            and bool(envs.SGLANG_HOTCOLD_PREFILL_COMPACT.get())
        )
        if compact:
            from sglang.kernels.ops.moe.gguf_moe_cold_rows import (
                _jit_gguf_moe_cold_rows_module,
            )
            from sglang.kernels.ops.moe.gguf_moe_cold_sum import (
                _jit_gguf_moe_cold_sum_module,
            )
            from sglang.kernels.ops.moe.gguf_moe_cold_swiglu import (
                _jit_gguf_moe_cold_swiglu_module,
            )

            _jit_gguf_moe_cold_rows_module()
            _jit_gguf_moe_cold_swiglu_module(torch.bfloat16)
            # the routed top-k is not known here: built for DeepSeek-V4's six; another top-k builds at its first call
            _jit_gguf_moe_cold_sum_module(torch.bfloat16, 6, False, False)
        if half_float:
            from sglang.kernels.ops.moe.gguf_moe_f16_staged import (
                _jit_gguf_moe_f16_staged_module,
            )

            for t in types:
                _jit_gguf_moe_f16_staged_module(torch.bfloat16, t, staged)
        elif staged:
            from sglang.kernels.ops.moe.gguf_moe_mmq_staged import (
                _jit_gguf_moe_mmq_staged_module,
            )

            for t in types:
                _jit_gguf_moe_mmq_staged_module(torch.bfloat16, t, staged)
        elif wide:
            from sglang.kernels.ops.moe.gguf_moe_mmq_wide import (
                _jit_gguf_moe_mmq_wide_module,
            )

            for t in types:
                _jit_gguf_moe_mmq_wide_module(torch.bfloat16, t, wide, True)
        elif mmq:
            from sglang.kernels.ops.moe.gguf_moe_mmq import _jit_gguf_moe_mmq_module

            blocks = {_mmq_block(t) for t in types}
            if envs.SGLANG_HOTCOLD_MMQ_WIDE_MIN_TOKENS.get() > 0 and mode != "legacy":
                blocks.add(32)
            for t in types:
                for block in sorted(blocks):
                    _jit_gguf_moe_mmq_module(torch.bfloat16, t, block)
        if _first_kernels_log(group, w13_type, w2_type):
            if multi:
                decode = (
                    f"multi-route vector kernel ({envs.SGLANG_HOTCOLD_VECM_ROUTES.get()} routes a block, "
                    f"{envs.SGLANG_HOTCOLD_VECM_LANES.get()} lanes)"
                    + (
                        ""
                        if mode == "vecm"
                        else f" from {envs.SGLANG_HOTCOLD_VEC_MULTI_MIN_TOKENS.get()} tokens"
                    )
                )
            else:
                decode = (
                    "vector kernel at 1 row per CTA"
                    if mode == "legacy"
                    else "vector kernel"
                )
            lane_table = envs.SGLANG_HOTCOLD_VECM_LANE_TABLE.get().strip()
            if multi and mode != "legacy" and _parse_lane_table(lane_table):
                decode += f", lanes by tokens {lane_table}"
            decode += "; decode pack: " + (", ".join(pack) if pack else "off")
            if staged:
                build = f"staged block {staged}"
            elif wide:
                build = f"wide block {wide}"
            else:
                build = f"block {_mmq_block(types[0])}" if mmq else ""
            if mmq and (staged or wide):
                # which layout serves a call above the threshold (SGLANG_HOTCOLD_PREFILL_COMPACT)
                build += (
                    ", compact rows by a device count" if compact else ", dense rows"
                )
            if half_float:
                # SGLANG_HOTCOLD_PREFILL_FLOAT: other output bits than the int8 kernels above the threshold
                build += ", half-float products"
            # The line keeps its first three fields (the boot proof reads them); the rest names the builds.
            logger.info(
                "%s: kernel mode %s, vector kernel built for ggml type %s, "
                "MMQ %s; decode: %s",
                _kernels_log_label(group, w13_type, w2_type),
                mode,
                "/".join(str(t) for t in types),
                (
                    f"built ({build}) above {envs.SGLANG_HOTCOLD_MMQ_MIN_TOKENS.get()} tokens"
                    if mmq
                    else "off"
                ),
                decode,
            )

    def _check_dequant_kernels(
        self, types, w13_type, w2_type, pair, group: Optional[str] = None
    ) -> None:
        """The builds of the dequantise path (SGLANG_GGUF_NATIVE_TYPES leaves out a
        cold type of this layer): the dequantise kernel and its scratch for one
        expert, and the vector kernel for a type the dequantise kernel lacks."""
        from sglang.kernels.ops.moe.gguf_moe_vec import _jit_gguf_moe_vec_module
        from sglang.kernels.ops.quantization.gguf_dequantize import (
            gguf_dequantize_reserve,
            gguf_dequantize_warmup,
        )

        for t in types:
            if _dequant_serves(t):
                gguf_dequantize_warmup(torch.bfloat16, [t])
            else:
                _jit_gguf_moe_vec_module(torch.bfloat16, t, _vec_rows_per_block())
        for qweight, qtype, k in (
            (pair[0], w13_type, self.hidden_size),
            (pair[1], w2_type, self.intermediate_size),
        ):
            if _dequant_serves(qtype):
                gguf_dequantize_reserve(
                    qweight.device, torch.bfloat16, qweight.shape[1], k
                )
        if _first_kernels_log(group, w13_type, w2_type):
            logger.warning(
                "%s: SGLANG_GGUF_NATIVE_TYPES=%s takes ggml type %s off "
                "its matmul kernels: the cold experts are dequantised and multiplied "
                "expert by expert, eager only (no CUDA graph), for comparing the two paths",
                _kernels_log_label(group, w13_type, w2_type),
                envs.SGLANG_GGUF_NATIVE_TYPES.get(),
                "/".join(str(t) for t in sorted(cold_dequant_types(w13_type, w2_type))),
            )

    def reference_weights(self):
        if self._reference is None:
            if self.groups is not None:
                self._reference = tuple(
                    (
                        dequantize_cold_rows(w13.data, g.w13_type, 2).to(w13.device),
                        dequantize_cold_rows(w2.data, g.w2_type).to(w2.device),
                    )
                    for g, (w13, w2) in zip(self.groups, self.group_weights())
                )
                return self._reference
            self._reference = (
                dequantize_cold_rows(self.w13_qweight.data, self.w13_type, 2).to(
                    self.w13_qweight.device
                ),
                dequantize_cold_rows(self.w2_qweight.data, self.w2_type).to(
                    self.w2_qweight.device
                ),
            )
        return self._reference

    def forward(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        cold_ids: torch.Tensor,
        kernel: Optional[str] = None,
        fold_into: Optional[torch.Tensor] = None,
        aligned: Optional[tuple] = None,
    ) -> torch.Tensor:
        collector = HotColdImatrixCollector.get()
        if collector is not None:
            collector.set_num_slots(
                self.layer_id,
                self.num_cold,
                self.hidden_size,
                self.intermediate_size,
                x.device,
            )
        if self.groups is not None:
            return cold_moe_groups(
                x,
                self.groups,
                self.group_weights(),
                tuple(getattr(self, f"slot_table_{g.name}") for g in self.groups),
                topk_weights,
                cold_ids,
                self.swiglu_limit,
                layer_id=self.layer_id,
                reference_weights=None if x.is_cuda else self.reference_weights(),
                collector=collector,
                kernel=kernel,
                fold_into=fold_into,
                aligned=aligned,
            )
        return cold_moe(
            x,
            self.w13_qweight,
            self.w2_qweight,
            topk_weights,
            cold_ids,
            self.w13_type,
            self.w2_type,
            self.swiglu_limit,
            layer_id=self.layer_id,
            reference_weights=None if x.is_cuda else self.reference_weights(),
            collector=collector,
            kernel=kernel,
            fold_into=fold_into,
            aligned=aligned,
        )

    def decode_align_block(self, tokens: int) -> int:
        """The block of routes when the layer's route split should also group this
        batch's cold routes for the multi-route vector kernel, else 0. A layer of
        several cold groups: when a group runs that kernel in the groups' one call (the
        alignment is over all cold slots, one for every group)."""
        if self.groups is not None:
            return select_decode_align_groups(tokens, self.groups, self.num_cold)
        return select_decode_align(tokens, self.w13_type, self.w2_type, self.num_cold)

    def split_with_rows(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        remap_hot: torch.Tensor,
        remap_cold: torch.Tensor,
    ) -> Optional[tuple]:
        """(hot_ids, cold_ids, ``aligned`` for the forward) when the layer has experts in
        FITQ 2.0's codes and its route split makes their activations too, else None
        (hotcold_fitq_codes.py, split_with_rows)."""
        from sglang.srt.model_loader.fitq_codes import FITQ_CODES
        from sglang.srt.model_loader.hotcold_manifest import ColdGroupSlots

        groups = self.groups or (
            ColdGroupSlots("all", self.w13_type, self.w2_type, 0, self.num_cold),
        )
        if not any(g.w13_type in FITQ_CODES for g in groups):
            return None
        from sglang.srt.layers.quantization.hotcold_fitq_codes import split_with_rows

        remaps = (remap_hot, remap_cold)
        weights = self.group_weights()
        return split_with_rows(x, topk_ids, *remaps, groups, weights, self.num_cold)
