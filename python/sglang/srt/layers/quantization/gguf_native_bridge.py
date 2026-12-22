"""GGUF FP4 and FP8 layers on SGLang's own FP4 / FP8 kernels (Marlin), with no kernel of their own.

The GGUF types MXFP4 (39), NVFP4_KS (168), F8_E4M3_KS (169) and F8_E4M3_B128 (170)
hold the same values as the checkpoints SGLang already serves with Marlin's
weight-only kernels; only the byte layout differs. At load a GGUF layer whose
weights are all of one of these types is repacked exactly into what the native
method expects, and multiplied there instead of dequantising at every call:

* MXFP4: value j of a 32-block sits in the low nibble of byte j and value j + 16 in
  the high one; the native layout keeps value 2i in the low nibble of byte i and
  value 2i + 1 in the high one. The E8M0 byte is the OCP scale as it is (GGUF's
  ``2^(e - 128) * kvalues`` is ``2^(e - 127) * E2M1``); e = 255 (2^127 in ik, NaN
  in E8M0) keeps the layer on the GGUF path. Dense: the MXFP4 W4A16 Marlin linear;
  MoE: the Marlin MoE kernel production's MXFP4 experts run on.
* NVFP4_KS: the four UE4M3 scales of a 64-block are the E4M3 block scales of 16
  values (a scale byte with bit 7 set, or 0x7f, keeps the layer on the GGUF path),
  the nibbles are reordered from (j, j + 8) a 16-group to (2i, 2i + 1), and the row
  scale is applied to the output columns in fp32 (dense only; an NVFP4_KS MoE layer
  stays on the GGUF path, whose kernels take a scale a row).
* F8_E4M3_KS: the E4M3 bytes as they are, unit channel scales, and the row scale
  applied to the output columns in fp32. F8_E4M3_B128: the E4M3 bytes and one scale
  for 128 values of a row, Marlin's FP8 group scales of 128 (held in bf16).

The rounding rule of these paths (what the tests hold them to): activations in the
layer's 16-bit dtype as on the GGUF path, every weight decoded exactly into it but
for the scales Marlin holds in that dtype (F8_E4M3_B128 and the MoE FP8 scales:
a relative 2^-9 at most in bf16), fp32 accumulation, the output rounded once to
the 16-bit dtype, and once more after a row scale.

SGLANG_GGUF_FP_NATIVE=none keeps every such layer on the GGUF path.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

SWITCH = "SGLANG_GGUF_FP_NATIVE"
FP_TYPES = (39, 168, 169, 170)


def enabled() -> bool:
    return os.environ.get(SWITCH, "auto").strip().lower() not in ("none", "0", "off")


# ------------------------------------------------------------------ repacks
def _lead(rows: torch.Tensor):
    return tuple(rows.shape[:-1])


def _f32(b: torch.Tensor) -> torch.Tensor:
    """uint8 [..., 4] -> float32 [...] (little-endian bytes)."""
    return b.contiguous().view(torch.float32).squeeze(-1)


def _pair_nibbles(v: torch.Tensor) -> torch.Tensor:
    """Codes [..., 2m] in value order -> bytes [..., m]: value 2i low, 2i + 1 high."""
    return v[..., 0::2] | (v[..., 1::2] << 4)


def mxfp4_to_native(rows: torch.Tensor, k: int):
    """MXFP4 rows uint8 [..., k / 32 * 17] -> (weight uint8 [..., k / 2], E8M0 uint8 [..., k / 32])."""
    lead = _lead(rows)
    b = rows.reshape(lead + (k // 32, 17))
    qs = b[..., 1:]
    v = torch.cat([qs & 0xF, qs >> 4], dim=-1)  # values 0..15, then 16..31
    return _pair_nibbles(v).reshape(lead + (k // 2,)), b[..., 0].contiguous()


def nvfp4_ks_to_native(rows: torch.Tensor, k: int):
    """NVFP4_KS rows uint8 [..., 4 + k / 64 * 36] -> (weight uint8 [..., k / 2],
    E4M3 block scales uint8 [..., k / 16], row scale float32 [...])."""
    lead = _lead(rows)
    rs = _f32(rows[..., :4])
    b = rows[..., 4:].reshape(lead + (k // 64, 36))
    qs = b[..., 4:].reshape(lead + (k // 64, 4, 8))
    v = torch.cat([qs & 0xF, qs >> 4], dim=-1)  # a 16-group: values 0..7, then 8..15
    w = _pair_nibbles(v).reshape(lead + (k // 2,))
    return w, b[..., :4].reshape(lead + (k // 16,)).contiguous(), rs


def f8_ks_to_native(rows: torch.Tensor, k: int):
    """F8_E4M3_KS rows uint8 [..., 16 + k] -> (E4M3 uint8 [..., k], row scale float32 [...])."""
    return rows[..., 16:].contiguous(), _f32(rows[..., :4])


def f8_b128_to_native(rows: torch.Tensor, k: int):
    """F8_E4M3_B128 rows uint8 [..., k / 128 * 132] -> (E4M3 uint8 [..., k], scales float32 [..., k / 128])."""
    lead = _lead(rows)
    b = rows.reshape(lead + (k // 128, 132))
    return b[..., 4:].reshape(lead + (k,)).contiguous(), _f32(b[..., :4])


def _why_not(qtype: int, rows: torch.Tensor, k: int) -> Optional[str]:
    """Why these rows cannot take the native path exactly, or None."""
    if qtype == 39:
        e = rows.reshape(_lead(rows) + (k // 32, 17))[..., 0]
        if bool((e == 255).any()):
            return "an E8M0 exponent of 255 (2^127 in GGUF, NaN in E8M0)"
    elif qtype == 168:
        s = rows[..., 4:].reshape(_lead(rows) + (k // 64, 36))[..., :4]
        if bool(((s & 0x80) != 0).any() or (s == 0x7F).any()):
            return (
                "UE4M3 scale bytes with bit 7 set or 0x7f, which E4M3 reads otherwise"
            )
    return None


# ------------------------------------------------------------------ dense
class _Holder(torch.nn.Module):
    """The attributes the Marlin preparation helpers read from a layer."""


class NativeDense:
    """A GGUF dense layer of an FP type on Marlin: ``apply(x, bias)``."""

    def __init__(self, qtype: int, rows: torch.Tensor, k: int, dtype: torch.dtype):
        from sglang.srt.layers.quantization import marlin_utils_fp4 as M4
        from sglang.srt.layers.quantization import marlin_utils_fp8 as M8

        n = rows.shape[0]
        h = _Holder()
        h.output_size_per_partition, h.input_size_per_partition = n, k
        h.params_dtype = h.orig_dtype = dtype
        self.qtype, self.n, self.k, self.row_scale = qtype, n, k, None
        if qtype == 39:
            w, e = mxfp4_to_native(rows, k)
            h.weight, h.weight_scale = w, e
            M4.prepare_mxfp4_layer_for_marlin(h)
        elif qtype == 168:
            w, s, rs = nvfp4_ks_to_native(rows, k)
            h.weight, h.weight_scale = w, s.view(torch.float8_e4m3fn)
            h.weight_global_scale = torch.ones(
                (), dtype=torch.float32, device=rows.device
            )
            M4.prepare_nvfp4_layer_for_marlin(h)
            self.row_scale = rs.contiguous()
        elif qtype == 169:
            w, rs = f8_ks_to_native(rows, k)
            h.weight = w.view(torch.float8_e4m3fn)
            h.weight_scale = torch.ones(n, dtype=torch.float32, device=rows.device)
            M8.prepare_fp8_layer_for_marlin(h, size_k_first=False)
            self.row_scale = rs.contiguous()
        elif qtype == 170:
            w, s = f8_b128_to_native(rows, k)
            h.weight = w.view(torch.float8_e4m3fn)
            h.weight_scale = s
            h.weight_block_size = [1, 128]
            M8.prepare_fp8_layer_for_marlin(h, size_k_first=False)
        else:
            raise ValueError(f"not an FP type: {qtype}")
        self.h = h

    def apply(
        self, x: torch.Tensor, bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # gptq_marlin_gemm as apply_fp4_marlin_linear / apply_fp8_marlin_linear call
        # it, but always with the fp32 global reduce: the atomic-add reduce they pick
        # for narrow layers adds the K-split partial sums in bf16
        from sglang.kernels.ops.gemm.gptq_marlin import gptq_marlin_gemm
        from sglang.srt.layers.quantization.utils import get_scalar_types

        st = get_scalar_types()[1]
        h = self.h
        x2 = x.reshape(-1, x.shape[-1])
        fp4 = self.qtype in (39, 168)
        size_k = h.weight.size(0) * 16 if fp4 else self.k
        size_n = h.weight.size(1) * 8 // 16 if fp4 else self.n
        if size_k != self.k:
            x2 = torch.nn.functional.pad(x2, (0, size_k - self.k))
        out = gptq_marlin_gemm(
            a=x2, c=None, b_q_weight=h.weight, b_scales=h.weight_scale,
            global_scale=getattr(h, "weight_global_scale", None) if fp4 else None,
            b_zeros=None, g_idx=None, perm=None, workspace=h.workspace,
            b_q_type=st.float4_e2m1f if fp4 else st.float8_e4m3fn,
            size_m=x2.size(0), size_n=size_n, size_k=size_k, is_k_full=True,
            use_atomic_add=False, use_fp32_reduce=True,
        )  # fmt: skip
        if size_n != self.n:
            out = out[:, : self.n]
        if self.row_scale is not None:
            out = (out.float() * self.row_scale).to(out.dtype)
        out = out.reshape(x.shape[:-1] + (self.n,))
        if bias is not None:
            out = out + bias
        return out


def _dense_type(layer) -> Optional[int]:
    shard_types = getattr(layer.qweight_type, "shard_weight_type", {}) or {}
    types = {int(t) for t in shard_types.values()} or {
        int(layer.qweight_type.weight_type)
    }
    return types.pop() if len(types) == 1 else None


def attach_dense(layer, dtype: torch.dtype) -> bool:
    """Move a GGUF dense layer of one FP type onto Marlin (``layer.gguf_native``).

    Returns False, leaving the layer as it is, when the switch is off, the layer is
    not all of one FP type, the rows cannot be taken exactly, or the native helpers
    refuse its shape or GPU.
    """
    from torch.nn.parameter import UninitializedParameter

    qweight = getattr(layer, "qweight", None)
    if not enabled() or qweight is None or isinstance(qweight, UninitializedParameter):
        return False
    qtype = _dense_type(layer)
    if qtype not in FP_TYPES or not qweight.is_cuda or qweight.dim() != 2:
        return False
    from sglang.kernels.ops.quantization.gguf_dequantize import gguf_dequantize_columns

    try:
        k = gguf_dequantize_columns(qtype, qweight.shape[-1])
        why = _why_not(qtype, qweight, k)
        if why is None and qtype == 39 and dtype != torch.bfloat16:
            why = "the MXFP4 Marlin linear takes bf16 activations only"
        if why is None:
            native = NativeDense(qtype, qweight.data, k, dtype)
    except Exception as e:  # a shape or GPU the native helpers refuse
        why = f"{type(e).__name__}: {e}"
    if why is not None:
        logger.info("GGUF type %d layer stays on the GGUF path: %s", qtype, why)
        return False
    layer.gguf_native = native
    # the packed rows are not read again: keep the parameter (and its attributes)
    qweight.data = torch.empty(0, dtype=torch.uint8, device=qweight.device)
    return True


# ------------------------------------------------------------------ MoE
class NativeMoE:
    """A GGUF MoE layer whose experts are all MXFP4, F8_E4M3_KS or F8_E4M3_B128, on
    the Marlin MoE kernel: ``apply(x, topk_weights, topk_ids)``."""

    def __init__(
        self, qtype: int, w13: torch.Tensor, w2: torch.Tensor, dtype: torch.dtype
    ):
        from sglang.kernels.ops.quantization.gguf_dequantize import (
            gguf_dequantize_columns,
        )
        from sglang.srt.layers.quantization import marlin_utils_fp4 as M4
        from sglang.srt.layers.quantization import marlin_utils_fp8 as M8

        hidden = gguf_dequantize_columns(qtype, w13.shape[-1])
        inter = gguf_dequantize_columns(qtype, w2.shape[-1])
        h = _Holder()
        h.orig_dtype = h.params_dtype = dtype
        self.qtype, self.hidden = qtype, hidden
        if qtype == 39:
            (a, ea), (b, eb) = mxfp4_to_native(w13, hidden), mxfp4_to_native(w2, inter)
            h.w13_weight, h.w13_weight_scale = a, ea
            h.w2_weight, h.w2_weight_scale = b, eb
            M4.prepare_moe_mxfp4_layer_for_marlin(h)
            self.num_bits, self.quant_type_id = 4, None
        else:
            conv = f8_ks_to_native if qtype == 169 else f8_b128_to_native
            (a, sa), (b, sb) = conv(w13, hidden), conv(w2, inter)
            h.w13_weight, h.w2_weight = (t.view(torch.float8_e4m3fn) for t in (a, b))
            if qtype == 169:  # one scale a row: [E, rows, 1]
                sa, sb = sa.unsqueeze(-1), sb.unsqueeze(-1)
            h.w13_weight_scale_inv, h.w2_weight_scale_inv = sa, sb
            M8.prepare_moe_fp8_layer_for_marlin(h, [1, 128], dtype)
            from sglang.srt.layers.quantization.utils import get_scalar_types

            self.num_bits = 8
            self.quant_type_id = get_scalar_types()[1].float8_e4m3fn.id
        self.h = h

    def apply(self, x, topk_weights, topk_ids):
        from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import (
            fused_marlin_moe,
        )

        h = self.h
        width = h.w13_weight.shape[1] * 16
        if x.shape[-1] != width:
            x = torch.nn.functional.pad(x, (0, width - x.shape[-1]))
        out = fused_marlin_moe(
            hidden_states=x, w1=h.w13_weight, w2=h.w2_weight,
            w1_scale=h.w13_weight_scale, w2_scale=h.w2_weight_scale,
            gating_output=x.new_empty((x.shape[0], 0)),
            topk_weights=topk_weights, topk_ids=topk_ids,
            workspace=None, num_bits=self.num_bits, quant_type_id=self.quant_type_id,
        )  # fmt: skip
        return out[..., : self.hidden] if out.shape[-1] != self.hidden else out


def attach_moe(layer, dtype: torch.dtype = torch.bfloat16) -> bool:
    """Move a GGUF MoE layer whose w13 and w2 are of one FP type onto the Marlin MoE
    kernel (``layer.gguf_native_moe``); False leaves it on the GGUF path."""
    from torch.nn.parameter import UninitializedParameter

    w13, w2 = getattr(layer, "w13_qweight", None), getattr(layer, "w2_qweight", None)
    if not enabled() or w13 is None or w2 is None:
        return False
    if isinstance(w13, UninitializedParameter) or isinstance(
        w2, UninitializedParameter
    ):
        return False
    t13 = int(getattr(layer.w13_qweight_type, "weight_type", 0))
    t2 = int(getattr(layer.w2_qweight_type, "weight_type", 0))
    if t13 != t2 or t13 not in (39, 169, 170) or not w13.is_cuda or w13.dim() != 3:
        return False
    cfg = getattr(layer, "moe_runner_config", None)
    if cfg is not None and (
        getattr(cfg, "activation", "silu") != "silu"
        or not getattr(cfg, "is_gated", True)
    ):
        return False
    from sglang.kernels.ops.quantization.gguf_dequantize import gguf_dequantize_columns

    try:
        why = _why_not(t13, w13, gguf_dequantize_columns(t13, w13.shape[-1]))
        why = why or _why_not(t2, w2, gguf_dequantize_columns(t2, w2.shape[-1]))
        if why is None and dtype != torch.bfloat16:
            why = "the Marlin MoE path here takes bf16 activations only"
        if why is None:
            native = NativeMoE(t13, w13.data, w2.data, dtype)
    except Exception as e:
        why = f"{type(e).__name__}: {e}"
    if why is not None:
        logger.info("GGUF type %d MoE layer stays on the GGUF path: %s", t13, why)
        return False
    layer.gguf_native_moe = native
    w13.data = torch.empty(0, dtype=torch.uint8, device=w13.device)
    w2.data = torch.empty(0, dtype=torch.uint8, device=w2.device)
    return True
