"""GGUF experts of the FP4 and FP8 types on the Marlin MoE kernel.

A gated SiLU MoE layer whose experts are all MXFP4 (39), NVFP4_KS (168), F8_E4M3_KS (169)
or F8_E4M3_B128 (170), repacked into the kernel's layout at load. NVFP4_KS and F8_E4M3_KS
rows carry a float scale each (what ik_llama.cpp's quantiser and converter write, and what
its loader makes of NVFP4 and F8_E4M3 tensors), where the kernel knows one scale an expert
or holds the scales in the activations' dtype. The two projections of these types run with
unit scales, and the row scales multiply their output columns in fp32 where the layer
computes on them anyway: in the SwiGLU between the projections and in the route-weighted
sum over top-k (``kernels/ops/moe/gguf_row_scale.py``). The layer makes as many launches as
one without row scales, and rounds as often.

The composition is ``fused_marlin_moe``'s without expert parallelism, always with Marlin's
fp32 reduce (its atomic-add reduce adds the K-split partial sums in the activations'
dtype) and with the CUDA kernels of the route alignment at every batch size, so that
``build`` can load every module a batch runs.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

# ggml type ids
MXFP4, NVFP4_KS, F8_E4M3_KS, F8_E4M3_B128 = 39, 168, 169, 170
_ROW_SCALE_TYPES = (NVFP4_KS, F8_E4M3_KS)
# Experts repacked at a time: a repack needs several times the bytes it converts
_REPACK_EXPERTS = 8
# Largest route block of the FP8 types. Marlin's 64-route FP8 kernel counts 256 bytes for its
# route tables and takes 2 KB: 102,400 bytes of shared memory in all, where a thread block has
# 101,376 at most on an RTX PRO 6000 or RTX 5090. It passes its check and writes past the end.
_FP8_BLOCK_M = 32


class _Holder(torch.nn.Module):
    """The attributes Marlin's preparation helpers read from a layer."""


def _native_experts(
    qtype: int, w13: torch.Tensor, w2: torch.Tensor, dtype: torch.dtype
) -> dict:
    """Marlin's tensors for some experts of packed rows: for ``name`` in ("w13", "w2")
    ``name.weight``, ``name.scale`` (the block scales), ``name.expert_scale`` (NVFP4: ones)
    and ``name.rows`` fp32 [experts, rows] (the row scales; [1, rows] of ones where the
    type has none)."""
    from sglang.kernels.ops.quantization.gguf_dequantize import gguf_dequantize_columns
    from sglang.srt.layers.quantization import gguf_native_bridge as repack
    from sglang.srt.layers.quantization import marlin_utils_fp4, marlin_utils_fp8

    h = _Holder()
    h.params_dtype = h.orig_dtype = dtype
    h.moe_runner_config = SimpleNamespace(is_gated=True)
    h.intermediate_size_per_partition = gguf_dequantize_columns(qtype, w2.shape[-1])
    out = {}
    for name, rows in (("w13", w13), ("w2", w2)):
        k = gguf_dequantize_columns(qtype, rows.shape[-1])
        ones = torch.ones(rows.shape[:2], device=rows.device)
        row_scales = ones[:1]
        if qtype == MXFP4:
            weight, scales = repack.mxfp4_to_native(rows, k)
            setattr(h, f"{name}_weight_scale", scales)
        elif qtype == NVFP4_KS:
            weight, scales, row_scales = repack.nvfp4_ks_to_native(rows, k)
            # a zero scale makes its 16 values zero: so are their codes then
            weight = weight * (scales != 0).repeat_interleave(8, dim=-1)
            setattr(h, f"{name}_weight_scale", scales)
            setattr(h, f"{name}_weight_scale_2", ones[:, 0].clone())
        elif qtype == F8_E4M3_KS:
            weight, row_scales = repack.f8_ks_to_native(rows, k)
            weight = weight.view(torch.float8_e4m3fn)
            setattr(h, f"{name}_weight_scale_inv", ones[..., None])
        elif qtype == F8_E4M3_B128:
            weight, scales = repack.f8_b128_to_native(rows, k)
            weight = weight.view(torch.float8_e4m3fn)
            setattr(h, f"{name}_weight_scale_inv", scales)
        else:
            raise ValueError(f"not an FP type: {qtype}")
        setattr(h, f"{name}_weight", weight)
        out[f"{name}.rows"] = row_scales
    if qtype == MXFP4:
        marlin_utils_fp4.prepare_moe_mxfp4_layer_for_marlin(h)
    elif qtype == NVFP4_KS:
        marlin_utils_fp4.prepare_moe_nvfp4_layer_for_marlin(h, 16)
    else:
        marlin_utils_fp8.prepare_moe_fp8_layer_for_marlin(h, [1, 128], dtype)
    for name in ("w13", "w2"):
        out[f"{name}.weight"] = getattr(h, f"{name}_weight").data
        out[f"{name}.scale"] = getattr(h, f"{name}_weight_scale").data
        if qtype == NVFP4_KS:
            out[f"{name}.expert_scale"] = getattr(h, f"{name}_weight_scale_2").data
    return out


class NativeMoE:
    """The layer on the Marlin MoE kernel: ``apply(x, topk_weights, topk_ids)``.

    ``w13`` uint8 [experts, 2 inter, row bytes] (gate rows, then up rows) and ``w2``
    [experts, hidden, row bytes] are the packed rows of ``qtype``; they are not kept."""

    def __init__(
        self, qtype: int, w13: torch.Tensor, w2: torch.Tensor, dtype: torch.dtype
    ):
        from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
        from sglang.srt.layers.quantization.utils import get_scalar_types

        self.qtype, self.dtype, self.experts = qtype, dtype, w13.shape[0]
        self.hidden = w2.shape[1]
        scalar_types = get_scalar_types()[1]
        self.b_q_type = (
            scalar_types.float4_e2m1f
            if qtype in (MXFP4, NVFP4_KS)
            else scalar_types.float8_e4m3fn
        )
        parts = {}
        for first in range(0, self.experts, _REPACK_EXPERTS):
            last = min(first + _REPACK_EXPERTS, self.experts)
            some = _native_experts(qtype, w13[first:last], w2[first:last], dtype)
            for name, part in some.items():
                if name.endswith(".rows") and qtype not in _ROW_SCALE_TYPES:
                    parts[name] = part  # one row of ones for every expert
                    continue
                if name not in parts:
                    shape = (self.experts,) + tuple(part.shape[1:])
                    parts[name] = part.new_empty(shape)
                parts[name][first:last] = part
        self.parts = parts
        self.workspace = marlin_make_workspace(w13.device, 4)
        # the inner width as the kernel has it: the repack may have padded the experts
        w2_k = parts["w2.weight"].shape[1] * 16
        for name, n in (("w13.rows", 2 * w2_k), ("w2.rows", self.hidden)):
            if parts[name].shape[1] != n:
                if qtype in _ROW_SCALE_TYPES:
                    raise ValueError(f"{name}: {tuple(parts[name].shape)} for {n} rows")
                parts[name] = parts[name].new_ones((1, n))
        self.inter = w2_k
        # the grouping of one token's routes by its top-k (_one_token)
        self.one_token = {}

    def _project(self, x, weights, name, n, k, top_k, aligned, block, ordered):
        """One projection of the aligned routes without the row scales: [routes, n]."""
        from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm

        parts = self.parts
        # the rows of the inactive routes stay undefined: neither the SwiGLU nor the sum
        # reads them, and the second projection skips them
        out = x.new_empty((x.shape[0] * top_k, n))
        return moe_wna16_marlin_gemm(
            x,
            out,
            parts[f"{name}.weight"],
            None,
            parts[f"{name}.scale"],
            parts.get(f"{name}.expert_scale"),
            None,
            None,
            None,
            self.workspace,
            *aligned,
            weights,  # of the routes: not multiplied here
            moe_block_size=block,
            top_k=top_k,
            mul_topk_weights=False,
            is_ep=False,
            expert_ids_are_sorted=ordered,
            has_inactive_prefix_count=ordered,
            b_q_type=self.b_q_type,
            size_m=x.shape[0],
            size_n=n,
            size_k=k,
            use_atomic_add=False,
            use_fp32_reduce=True,
        )

    def _one_token(self, ids: torch.Tensor, block: int):
        """The routes of one token, which go to different experts: a block each, in the
        order of the ids. Only the expert of a block depends on them."""
        top_k = ids.shape[1]
        tables = self.one_token.get(top_k)
        if tables is None:
            rows = torch.full((top_k, block), top_k, dtype=torch.int32)
            rows[:, 0] = torch.arange(top_k, dtype=torch.int32)
            count = torch.tensor([top_k * block], dtype=torch.int32)
            tables = tuple(t.to(ids.device) for t in (rows.reshape(-1), count))
            self.one_token[top_k] = tables
        return tables[0], ids.reshape(-1), tables[1]

    def _align(self, ids: torch.Tensor, block: int):
        from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
            moe_align_block_size,
        )

        # padded expert ids: the alignment's CUDA kernels at every batch size
        return moe_align_block_size(
            ids,
            block,
            self.experts,
            return_inactive_prefix_count=True,
            pad_expert_ids=True,
        )

    def apply(
        self, x: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor
    ) -> torch.Tensor:
        """[tokens, hidden] in ``x``'s dtype; a route with a negative id adds nothing."""
        from sglang.kernels.ops.moe.gguf_row_scale import (
            gguf_moe_sum_row_scale,
            gguf_moe_swiglu_row_scale,
        )
        from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import (
            _select_marlin_block_size_m,
        )

        tokens, top_k = topk_ids.shape
        if tokens == 0:
            return torch.empty_like(x)
        ids = topk_ids
        if ids.dtype != torch.int32:
            ids = ids.clamp_min(-1).to(torch.int32)
        ids = ids.contiguous()
        weights = topk_weights.to(torch.float32).contiguous()
        block = _select_marlin_block_size_m(tokens, top_k, self.experts)
        if self.qtype not in (MXFP4, NVFP4_KS):
            block = min(block, _FP8_BLOCK_M)
        # one token: nothing to sort, and no launch for it
        ordered = tokens > 1
        aligned = self._align(ids, block) if ordered else self._one_token(ids, block)
        groups = (aligned, block, ordered)
        shape = (2 * self.inter, self.hidden, top_k)
        y = self._project(x.contiguous(), weights, "w13", *shape, *groups)
        y = gguf_moe_swiglu_row_scale(y, ids, self.parts["w13.rows"])
        shape = (self.hidden, self.inter, 1)
        y = self._project(y, weights, "w2", *shape, *groups)
        return gguf_moe_sum_row_scale(y, ids, weights, self.parts["w2.rows"])

    def build(self, top_k: int) -> None:
        """Load every module ``apply`` runs for ``top_k`` routes a token: a call of one token
        and one on each of the two forms of the route alignment, so that no batch
        compiles in service."""
        device = self.workspace.device
        for tokens in (1, 2, 1024 // top_k + 1):
            ids = torch.arange(top_k, dtype=torch.int32, device=device) % self.experts
            self.apply(
                torch.zeros((tokens, self.hidden), dtype=self.dtype, device=device),
                torch.ones((tokens, top_k), dtype=torch.float32, device=device),
                ids.repeat(tokens, 1),
            )
