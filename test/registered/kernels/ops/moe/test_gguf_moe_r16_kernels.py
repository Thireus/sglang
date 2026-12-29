"""The matmul kernels of ik_llama.cpp's two 16-row types, Q8_K_R16 (397) and IQ3_KS_R16 (346).

Both hold what an older type of the kernels holds, but for its scale: a Q8_K_R16 block is a
Q8_K_R8 block (399) with a float scale and the codes stored plus 128, an IQ3_KS_R16 row an
IQ3_KS row (156) with a float row scale. So a row of the older type can be written in the
newer one with the same weights, and every kernel must then give the same bits for both:

* the single-route and multi-route MoE vector kernels, the dense vector kernel at every
  launch shape, the 16-route, wide-block and staged MoE MMQ kernels (dense, compact and
  counted rows), the dense MMQ kernel; experts whose rows are an odd number of blocks
  included (an IQ3_KS_R16 row is then no multiple of 4 bytes);
* a graph whose activations, routes and weights change between its replays;
* a dense and an all-GGUF MoE layer of each type builds at load every module its
  forwards call.

With ``IK_LIBGGML`` naming ik's CPU library, rows its quantiser writes go through the loader's
regrouping and the kernels, and the products must be those of the weights ik's own
dequantiser gives, up to fp32 rounding. The cases every type of the kernels runs are in
test_gguf_moe_ik_native.py, test_gguf_moe_vec_multi_types.py and
test_gguf_moe_staged_types.py.
"""

import os
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sglang.kernels.jit.utils import parallel_compile
from sglang.kernels.ops.moe.gguf_moe_mmq import (
    GGUF_MMQ_DENSE_TILES,
    _jit_gguf_mmq_dense_module,
    _jit_gguf_moe_mmq_module,
    gguf_mmq_matmul,
    gguf_moe_mmq,
)
from sglang.kernels.ops.moe.gguf_moe_mmq_staged import (
    _jit_gguf_moe_mmq_staged_module,
    gguf_moe_mmq_staged,
)
from sglang.kernels.ops.moe.gguf_moe_mmq_wide import (
    _jit_gguf_moe_mmq_wide_module,
    gguf_moe_mmq_wide,
)
from sglang.kernels.ops.moe.gguf_moe_vec import (
    _jit_gguf_moe_vec_module,
    _jit_gguf_vec_rows_module,
    gguf_moe_a8_vec,
    gguf_moe_vec_whole_rows,
    gguf_vec_rows_matmul,
)
from sglang.kernels.ops.moe.gguf_moe_vec_multi import (
    GGUF_MOE_VEC_MULTI_ROUTES,
    _jit_gguf_moe_vec_multi_module,
    gguf_moe_vec_multi,
)
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)
from sglang.srt.model_loader.gguf_ik.rowgroups import split_row_groups
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.gguf_kernel_rows import kernel_row_bytes, kernel_rows
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=300, stage="nightly", runner_config="1-gpu-large")

Q8_K_R16, IQ3_KS_R16 = 397, 346
TWIN = {Q8_K_R16: 399, IQ3_KS_R16: 156}  # Q8_K_R8, IQ3_KS
ROWS_PER_CTA = 8
BF16 = torch.bfloat16
FLOAT_BOUND = 1e-6  # x the sum of the |terms|: fp32 rounding of the products and sums


def as_r16(qtype: int, rows: torch.Tensor, k: int) -> torch.Tensor:
    """Packed rows [..., row_bytes] of the older type written in ``qtype``: the same weights."""
    flat = rows.reshape(-1, rows.shape[-1])
    n = flat.shape[0]
    if qtype == IQ3_KS_R16:
        scale = flat[:, 0:2].contiguous().view(torch.float16).float()
        out = torch.cat([scale.view(torch.uint8).view(n, 4), flat[:, 2:]], dim=1)
    else:
        blocks = flat.view(n, k // 256, 258)
        scale = blocks[..., 0:2].contiguous().view(torch.float16).float()
        head = scale.contiguous().view(torch.uint8).view(n, k // 256, 4)
        out = torch.cat([head, blocks[..., 2:] ^ 0x80], dim=2).view(n, -1)
    out = out.contiguous().view(*rows.shape[:-1], -1)
    assert out.shape[-1] == kernel_row_bytes(qtype, k)
    return out


def routes(tokens, experts, top_k, gen, inactive=0.2):
    keys = torch.rand(tokens, experts, generator=gen, device="cuda")
    ids = keys.argsort(dim=1)[:, :top_k].to(torch.int32)
    ids[torch.rand(tokens, top_k, generator=gen, device="cuda") < inactive] = -1
    return ids.contiguous()


def moe_calls(x, w, ids, qtype, n):
    """Every MoE kernel on one batch: name -> rows [routes, n]; an inactive route's row,
    which some kernels leave undefined, is zero."""
    tokens, top_k = ids.shape
    experts = w.shape[0]
    off = ids.reshape(-1) < 0
    out = {"vec": gguf_moe_a8_vec(x, w, ids, top_k, qtype, n, tokens)}

    def aligned(block):
        return moe_align_block_size(ids, block, experts, pad_expert_ids=True)

    for r in GGUF_MOE_VEC_MULTI_ROUTES:
        out[f"vecm{r}"] = gguf_moe_vec_multi(
            x, w, *aligned(r), qtype, n, top_k, tokens, r, ROWS_PER_CTA
        )
    out["mmq"] = gguf_moe_mmq(x, w, *aligned(16), qtype, n, top_k, tokens, 16)
    out["wide"] = gguf_moe_mmq_wide(x, w, *aligned(64), qtype, n, top_k, tokens, 64)
    for block in (32, 64):
        out[f"staged{block}"] = gguf_moe_mmq_staged(
            x, w, *aligned(block), qtype, n, top_k, tokens, block
        )
    # the staged kernel's compact output: the rows of the active routes only
    sorted_ids, expert_ids, post = aligned(64)
    rank = torch.cumsum((~off).to(torch.int32), 0, dtype=torch.int32) - 1
    held = (sorted_ids >= 0) & (sorted_ids < off.numel())
    dest = torch.where(
        held,
        rank[sorted_ids.clamp(0, off.numel() - 1).long()],
        -torch.ones_like(rank[:1]),
    ).to(torch.int32)
    packed = gguf_moe_mmq_staged(
        x,
        w,
        sorted_ids,
        expert_ids,
        post,
        qtype,
        n,
        top_k,
        tokens,
        64,
        sorted_rows=dest,
        out_rows=off.numel(),
    )
    rows = torch.zeros_like(out["mmq"])
    rows[~off] = packed[: int((~off).sum())]
    out["compact"] = rows
    # and its counted input: the first rows of a longer buffer hold the activations
    longer = torch.cat([x, x.new_full((3, x.shape[1]), float("nan"))])
    count = torch.tensor([tokens], dtype=torch.int32, device="cuda")
    more = torch.cat(
        [ids, torch.full((3, top_k), -1, dtype=torch.int32, device="cuda")]
    )
    out["counted"] = gguf_moe_mmq_staged(
        longer,
        w,
        *moe_align_block_size(more, 64, experts, pad_expert_ids=True),
        qtype,
        n,
        top_k,
        tokens + 3,
        64,
        row_count=count,
    )[: tokens * top_k]
    for y in out.values():
        y[off] = 0
    return out


class TestGgufMoeR16Kernels(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        jobs = []
        for q in (*TWIN, *TWIN.values()):
            for dt in (BF16, torch.float32):
                jobs.append(lambda q=q, d=dt: _jit_gguf_moe_vec_module(d, q, 8))
                jobs.append(lambda q=q, d=dt: _jit_gguf_moe_mmq_module(d, q, 16))
            for r in GGUF_MOE_VEC_MULTI_ROUTES:
                jobs.append(
                    lambda q=q, r=r: _jit_gguf_moe_vec_multi_module(BF16, q, r, 8)
                )
            jobs.append(lambda q=q: _jit_gguf_moe_mmq_wide_module(BF16, q, 64))
            for b in (32, 64):
                jobs.append(
                    lambda q=q, b=b: _jit_gguf_moe_mmq_staged_module(BF16, q, b)
                )
            jobs.append(lambda q=q: _jit_gguf_vec_rows_module(BF16, q))
            for m in GGUF_MMQ_DENSE_TILES:
                jobs.append(lambda q=q, m=m: _jit_gguf_mmq_dense_module(BF16, q, m))
        parallel_compile(jobs, max_workers=8)

    @torch.inference_mode()
    def test_moe_kernels_give_the_older_types_bits(self):
        gen = torch.Generator(device="cuda").manual_seed(397)
        for qtype, twin in TWIN.items():
            cases = 0
            # (values a row, rows an expert): an odd number of blocks, one block, the
            # last MMQ tile partly filled, a height off the rows a CTA of the vector
            # kernels takes (the staged kernels want experts of whole 16-byte vectors)
            for k, n in ((768, 200), (256, 16), (1024, 272), (2304, 136)):
                old = kernel_rows(twin, (6, n), k, gen)
                new = as_r16(qtype, old, k)
                for tokens in (1, 5, 24, 130):
                    x = torch.randn(tokens, k, generator=gen, device="cuda").to(BF16)
                    ids = routes(tokens, 6, 3, gen)
                    want = moe_calls(x, old, ids, twin, n)
                    got = moe_calls(x, new, ids, qtype, n)
                    for name in want:
                        label = f"type={qtype} {name} K={k} N={n} T={tokens}"
                        self.assertTrue(bool(want[name].isfinite().all()), label)
                        self.assertTrue(torch.equal(got[name], want[name]), label)
                        cases += 1
            print(f"type {qtype}: {cases} MoE cases equal to type {twin}'s bits")

    @torch.inference_mode()
    def test_dense_kernels_give_the_older_types_bits(self):
        gen = torch.Generator(device="cuda").manual_seed(346)
        for qtype, twin in TWIN.items():
            for k, n in ((768, 200), (2304, 1), (5120, 384)):
                old = kernel_rows(twin, (n,), k, gen)
                new = as_r16(qtype, old, k)
                for tokens in (1, 3, 16, 33, 200):
                    x = torch.randn(tokens, k, generator=gen, device="cuda").to(BF16)
                    label = f"type={qtype} K={k} N={n} T={tokens}"
                    if tokens <= 16:
                        for warps in (1, 2, 4, 0):
                            self.assertTrue(
                                torch.equal(
                                    gguf_vec_rows_matmul(
                                        x, new, qtype, None, None, warps
                                    ),
                                    gguf_vec_rows_matmul(
                                        x, old, twin, None, None, warps
                                    ),
                                ),
                                f"{label} warps={warps}",
                            )
                    for tile in GGUF_MMQ_DENSE_TILES:
                        for ranges in (0, 7):
                            self.assertTrue(
                                torch.equal(
                                    gguf_mmq_matmul(x, new, qtype, tile, ranges),
                                    gguf_mmq_matmul(x, old, twin, tile, ranges),
                                ),
                                f"{label} tile={tile} ranges={ranges}",
                            )

    @torch.inference_mode()
    def test_graph_replay_on_new_inputs(self):
        """A captured graph reads the weights, activations and routes of its replay."""
        gen = torch.Generator(device="cuda").manual_seed(16)
        k, n, tokens, top_k = 1024, 272, 40, 3
        for qtype, twin in TWIN.items():
            w = as_r16(qtype, kernel_rows(twin, (6, n), k, gen), k)
            x = torch.randn(tokens, k, generator=gen, device="cuda").to(BF16)
            ids = routes(tokens, 6, top_k, gen)

            def run():
                out = [gguf_moe_a8_vec(x, w, ids, top_k, qtype, n, tokens)]
                for project, block in (
                    (gguf_moe_vec_multi, 4),
                    (gguf_moe_mmq, 16),
                    (gguf_moe_mmq_staged, 64),
                ):
                    aligned = moe_align_block_size(ids, block, 6, pad_expert_ids=True)
                    out.append(project(x, w, *aligned, qtype, n, top_k, tokens, block))
                return out

            run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                recorded = run()
            for _ in range(3):
                w.copy_(as_r16(qtype, kernel_rows(twin, (6, n), k, gen), k))
                x.copy_(torch.randn(tokens, k, generator=gen, device="cuda").to(BF16))
                ids.copy_(routes(tokens, 6, top_k, gen))
                for y in recorded:
                    y.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize()
                replayed = [y.clone() for y in recorded]
                for y, e in zip(replayed, run()):
                    self.assertTrue(bool(e.isfinite().all()))
                    self.assertTrue(torch.equal(y, e), f"type={qtype}")

    @torch.inference_mode()
    def test_the_layers_build_their_modules_at_load(self):
        from sglang.kernels.ops.moe import (
            gguf_moe_cold_sum,
            gguf_moe_mmq,
            gguf_moe_mmq_staged,
            gguf_moe_mmq_wide,
            gguf_moe_vec,
            gguf_moe_vec_multi,
        )
        from sglang.srt.layers.linear import ReplicatedLinear
        from sglang.srt.layers.quantization import gguf as layer

        ops = (
            gguf_moe_cold_sum,
            gguf_moe_mmq,
            gguf_moe_mmq_staged,
            gguf_moe_mmq_wide,
            gguf_moe_vec,
            gguf_moe_vec_multi,
        )
        hidden, inter, experts, top_k = 1024, 512, 32, 8
        gen = torch.Generator(device="cuda").manual_seed(17)
        for qtype in TWIN:
            w13 = kernel_rows(qtype, (experts, 2 * inter), hidden, gen)
            w2 = kernel_rows(qtype, (experts, hidden), inter, gen)
            layer.GGUFMoEMethod(layer.GGUFConfig()).process_weights_after_loading(
                SimpleNamespace(
                    w13_qweight=w13,
                    w13_qweight_type=SimpleNamespace(weight_type=qtype),
                    w2_qweight=w2,
                    w2_qweight_type=SimpleNamespace(weight_type=qtype),
                    top_k=top_k,
                    materialize_gguf_weights=lambda: None,
                )
            )
            lin = ReplicatedLinear(
                hidden,
                2 * inter,
                bias=False,
                params_dtype=BF16,
                quant_config=layer.GGUFConfig(),
            ).cuda()
            lin.weight_loader(lin.qweight_type, torch.tensor(qtype))
            lin.weight_loader(lin.qweight, w13[0].cpu())
            lin.quant_method.process_weights_after_loading(lin)
            loads, kernels = [], set()
            with ExitStack() as stack:
                for op in ops:

                    def counting(*args, _real=op.load_jit, **kwargs):
                        loads.append(args[0])
                        return _real(*args, **kwargs)

                    stack.enter_context(patch.object(op, "load_jit", counting))
                # 32 experts, top-8: one token, half a route and four an expert, a prefill
                for tokens in (1, 2, 16, 300):
                    x = torch.randn(tokens, hidden, generator=gen, device="cuda")
                    x = (x * 0.05).to(BF16)
                    ids = routes(tokens, experts, top_k, gen)
                    weights = torch.rand(tokens, top_k, generator=gen, device="cuda")
                    served = layer.moe_native_kernels(
                        w13, w2, qtype, qtype, ids.numel()
                    )
                    kernels.add(
                        layer.select_moe_kernel(
                            "auto",
                            tokens,
                            top_k,
                            experts,
                            qtype,
                            qtype,
                            *served,
                            *layer.moe_fast_kernels(w13, w2, qtype, qtype, *served),
                        )[0]
                    )
                    layer.fused_moe_gguf(x, w13, w2, weights, ids, qtype, qtype, "silu")
                    y, _ = lin(x)
                    kernels.add(layer.native_dense_route(x, lin.qweight, qtype))
                    self.assertTrue(bool(y.isfinite().all()))
            self.assertLessEqual({"vec", "vecm", "staged", "mmq"}, kernels, qtype)
            self.assertEqual(loads, [], f"type {qtype}: modules loaded in service")

    @unittest.skipUnless(os.environ.get("IK_LIBGGML"), "no IK_LIBGGML")
    @torch.inference_mode()
    def test_rows_of_iks_quantiser(self):
        """Rows ik's quantiser writes, regrouped by the loader: the kernels' products are
        those of ik's own dequantised weights."""
        from sglang.test.kernels.ggml_quant_reference import LibGGML

        lib = LibGGML()
        rng = np.random.default_rng(5)
        gen = torch.Generator(device="cuda").manual_seed(5)
        for qtype in TWIN:
            for k, n in ((768, 208), (4096, 64)):
                src = rng.standard_normal((n, k)).astype(np.float32) * 0.03
                src *= np.exp(rng.standard_normal((n, 1)).astype(np.float32))
                stored = lib.quantize(qtype, src)
                weights = torch.from_numpy(lib.dequant(qtype, stored, k)).cuda()
                rows = np.ascontiguousarray(split_row_groups(qtype, stored))
                w = torch.from_numpy(rows).cuda().view(2, n // 2, -1)
                weights = weights.view(2, n // 2, k).double()
                x = torch.randn(24, k, generator=gen, device="cuda")
                xf = x.view(24, k // 32, 32)
                amax = xf.abs().amax(dim=-1, keepdim=True)
                d = amax / torch.full_like(amax, 127.0)
                ratio = (xf / d).double()
                q = torch.sign(ratio) * torch.floor(ratio.abs() + 0.5)
                xq = (q * d.to(torch.float16).double()).view(24, k)
                ids = torch.arange(24, dtype=torch.int32, device="cuda").view(24, 1) % 2
                want = torch.stack([weights[i % 2] @ xq[i] for i in range(24)])
                terms = torch.stack(
                    [weights[i % 2].abs() @ xq[i].abs() for i in range(24)]
                )
                aligned = moe_align_block_size(ids, 16, 2, pad_expert_ids=True)
                for name, y in (
                    ("vec", gguf_moe_a8_vec(x, w, ids, 1, qtype, n // 2, 24)),
                    ("mmq", gguf_moe_mmq(x, w, *aligned, qtype, n // 2, 1, 24, 16)),
                ):
                    err = float(((y.double() - want).abs() / terms).max())
                    print(f"ik rows type={qtype} {name} K={k}: {err:.2e} of sum|terms|")
                    self.assertLessEqual(err, FLOAT_BOUND, f"{qtype} {name} K={k}")

    def test_only_whole_rows(self):
        for qtype in TWIN:
            for k in (256, 768, 5120):
                rb = kernel_row_bytes(qtype, k)
                self.assertTrue(gguf_moe_vec_whole_rows(rb, qtype))
                self.assertFalse(gguf_moe_vec_whole_rows(rb - 2, qtype))


if __name__ == "__main__":
    unittest.main()
