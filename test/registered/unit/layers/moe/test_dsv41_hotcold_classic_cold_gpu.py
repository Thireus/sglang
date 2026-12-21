"""ggml's classic types as a hot/cold layer's cold type, on the GPU.

For Q4_K, IQ4_XS and IQ3_S: the cold module builds its kernels at load (the vector
kernel, and the MoE MMQ kernel's classic build where the GPU runs the int8 tensor-core
path), ``cold_moe`` takes the vector kernel up to the MMQ threshold and the MMQ kernel
above it, and its output is that of the two projections on those kernels called
directly with the clamped SwiGLU, the route weights and the sum between them (bit for
bit), within the activations' 8-bit rounding of the float product of the rows that
gguf-py dequantises.
"""

import unittest

import torch

from sglang.srt.layers.quantization import hotcold as hc
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="nightly", runner_config="1-gpu-large")

HIDDEN, INTER, COLD, TOP_K = 1024, 512, 8, 6
LIMIT = 10.0
# ggml type -> (bytes a 256 values, offsets of the fp16 scales of a block)
CLASSIC = {12: (144, (0, 2)), 23: (136, (0,)), 21: (110, (0,))}


def packed_rows(qtype, shape, k, gen):
    block, offsets = CLASSIC[qtype]
    nblk = k // 256
    data = torch.randint(
        0, 256, (*shape, nblk, block), dtype=torch.uint8, generator=gen
    )
    for off in offsets:
        d = torch.empty(*shape, nblk).uniform_(2e-4, 6e-4, generator=gen)
        data[..., off : off + 2] = (
            d.to(torch.float16).unsqueeze(-1).view(torch.uint8).view(*shape, nblk, 2)
        )
    return data.reshape(*shape, nblk * block)


def reference(x, w13, w2, ids, weights, qtype):
    """float64 [T, hidden]: the clamped SwiGLU expert sum on gguf-py's weights."""
    g13 = hc.dequantize_cold_rows(w13, qtype).double()
    g2 = hc.dequantize_cold_rows(w2, qtype).double()
    out = torch.zeros(x.shape[0], HIDDEN, dtype=torch.float64)
    xd = x.double().cpu()
    for t in range(x.shape[0]):
        for k in range(TOP_K):
            e = int(ids[t, k])
            if e < 0:
                continue
            h = g13[e] @ xd[t]
            gate, up = h[:INTER].clamp(max=LIMIT), h[INTER:].clamp(-LIMIT, LIMIT)
            out[t] += float(weights[t, k]) * (g2[e] @ (gate * torch.sigmoid(gate) * up))
    return out


class TestClassicColdTypes(CustomTestCase):
    @torch.inference_mode()
    def test_classic_cold_tier(self):
        from sglang.kernels.ops.moe.gguf_moe_mmq import gguf_moe_mmq
        from sglang.kernels.ops.moe.gguf_moe_vec import gguf_moe_a8_vec

        gen = torch.Generator().manual_seed(8)
        mma = torch.cuda.get_device_capability() >= (8, 0)
        for qtype in CLASSIC:
            w13 = packed_rows(qtype, (COLD, 2 * INTER), HIDDEN, gen)
            w2 = packed_rows(qtype, (COLD, HIDDEN), INTER, gen)
            module = hc.ColdGGUFExperts(
                num_cold=COLD,
                hidden_size=HIDDEN,
                intermediate_size=INTER,
                w13_type=qtype,
                w2_type=qtype,
                swiglu_limit=LIMIT,
                layer_id=0,
            ).cuda()
            module.weight_loader(module.w13_qweight, w13[:, :INTER].cuda(), 0)
            module.weight_loader(module.w13_qweight, w13[:, INTER:].cuda(), 1)
            module.weight_loader(module.w2_qweight, w2.cuda(), None)
            module.check_kernels()
            for tokens in (6, 200):
                x = torch.randn(tokens, HIDDEN, generator=gen).bfloat16().cuda()
                ids = torch.randint(-COLD, COLD, (tokens, TOP_K), generator=gen)
                ids = ids.clamp_min(-1).to(torch.int32).cuda()
                weights = (
                    (torch.rand(tokens, TOP_K, generator=gen) + 0.05).bfloat16().cuda()
                )
                chosen = hc.select_cold_kernel(tokens, qtype, qtype)
                self.assertEqual(chosen, "mmq" if tokens > 64 and mma else "vec")
                got = module(x, weights, ids)
                # the same kernels called directly
                if chosen == "vec":
                    h = gguf_moe_a8_vec(
                        x, module.w13_qweight, ids, TOP_K, qtype, 2 * INTER, tokens
                    )
                    a = hc._clamped_swiglu(h, LIMIT)
                    y = gguf_moe_a8_vec(
                        a, module.w2_qweight, ids, 1, qtype, HIDDEN, tokens * TOP_K
                    )
                else:
                    block = hc.select_mmq_block(tokens, qtype)
                    s, e, p = hc._mmq_align(ids, block, COLD)
                    h = gguf_moe_mmq(
                        x,
                        module.w13_qweight,
                        s,
                        e,
                        p,
                        qtype,
                        2 * INTER,
                        TOP_K,
                        tokens,
                        block,
                    )
                    a = hc._clamped_swiglu(h, LIMIT)
                    y = gguf_moe_mmq(
                        a,
                        module.w2_qweight,
                        s,
                        e,
                        p,
                        qtype,
                        HIDDEN,
                        1,
                        tokens * TOP_K,
                        block,
                    )
                want = hc._weight_and_sum(y, weights, ids, tokens, TOP_K)
                self.assertTrue(
                    torch.equal(got, want), f"type {qtype} T={tokens} {chosen}"
                )
                ref = reference(x, w13, w2, ids.cpu(), weights.cpu(), qtype)
                err = float(
                    (got.double().cpu() - ref).pow(2).mean() / ref.pow(2).mean()
                )
                print(
                    f"classic cold type {qtype} T={tokens} ({chosen}): nmse {err:.2e}"
                )
                self.assertLess(err, 5e-3)


if __name__ == "__main__":
    unittest.main()
