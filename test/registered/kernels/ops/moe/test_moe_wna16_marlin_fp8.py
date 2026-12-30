"""Block-FP8 and per-expert FP8 experts on Marlin at every wide route block."""

import sys

import pytest
import torch
from sgl_kernel.scalar_type import scalar_types

from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import (
    _select_marlin_block_size_m,
    fused_marlin_moe,
)
from sglang.srt.layers.quantization.marlin_utils_fp8 import (
    prepare_moe_fp8_layer_for_marlin,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="extra-a", runner_config="1-gpu-large")

EXPERTS, TOPK, HIDDEN, INTER = 8, 2, 1024, 512


def _fp8_experts(size_n: int, size_k: int, block_scales: bool):
    """E4M3 experts, their scales and the float32 weights they stand for."""
    values = torch.randn(EXPERTS, size_n, size_k, device="cuda") * 30
    weight = values.to(torch.float8_e4m3fn)
    shape = (size_n // 128, size_k // 128) if block_scales else (1, 1)
    scale = (torch.rand(EXPERTS, *shape, device="cuda") + 0.5) / 512
    wide = scale.repeat_interleave(size_n // shape[0], 1)
    wide = wide.repeat_interleave(size_k // shape[1], 2)
    return weight, scale, weight.float() * wide


# A 64 x 256 tile with 64 routes fills the 99 KiB a block may use on SM89 and SM12x:
# a launch that counts less than the kernel uses faults there.
@pytest.mark.parametrize("block_scales", [True, False])
@pytest.mark.parametrize("tokens, routes", [(80, 32), (160, 48), (300, 64), (2048, 64)])
def test_fused_marlin_moe_fp8_wide_blocks(tokens, routes, block_scales):
    assert _select_marlin_block_size_m(tokens, TOPK, EXPERTS) == routes
    torch.manual_seed(0)
    w13, s13, ref13 = _fp8_experts(2 * INTER, HIDDEN, block_scales)
    w2, s2, ref2 = _fp8_experts(HIDDEN, INTER, block_scales)
    layer = torch.nn.Module()
    for name, value in (
        ("w13_weight", w13),
        ("w2_weight", w2),
        ("w13_weight_scale_inv", s13),
        ("w2_weight_scale_inv", s2),
    ):
        setattr(layer, name, torch.nn.Parameter(value, requires_grad=False))
    prepare_moe_fp8_layer_for_marlin(layer, [128, 128], torch.bfloat16)

    x = torch.randn(tokens, HIDDEN, device="cuda", dtype=torch.bfloat16)
    logits = torch.randn(tokens, EXPERTS, device="cuda", dtype=torch.bfloat16)
    weights, ids = torch.topk(logits.float().softmax(-1), TOPK)
    output = fused_marlin_moe(
        hidden_states=x,
        w1=layer.w13_weight,
        w2=layer.w2_weight,
        w1_scale=layer.w13_weight_scale,
        w2_scale=layer.w2_weight_scale,
        gating_output=logits,
        topk_weights=weights,
        topk_ids=ids.to(torch.int32),
        num_bits=8,
        quant_type_id=scalar_types.float8_e4m3fn.id,
    )
    torch.cuda.synchronize()

    expected = torch.zeros(tokens, HIDDEN, device="cuda")
    for expert in range(EXPERTS):
        rows, slot = torch.where(ids == expert)
        gate_up = (x[rows].float() @ ref13[expert].T).bfloat16().float()
        gate, up = gate_up.chunk(2, dim=-1)
        hidden = (torch.nn.functional.silu(gate) * up).bfloat16().float()
        route = (hidden @ ref2[expert].T) * weights[rows, slot, None]
        expected.index_add_(0, rows, route)
    error = (output.float() - expected).norm(dim=-1) / expected.norm(dim=-1)
    assert error.max() < 0.02


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
