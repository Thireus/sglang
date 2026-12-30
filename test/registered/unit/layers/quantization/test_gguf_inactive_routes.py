"""GGUF expert kernels drop inactive routes during padded graph replay."""

import os
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType, dequantize, quantize

from sglang.kernels.ops.moe import gguf_moe_vec
from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.standard import (
    StandardDispatcher,
    StandardDispatchOutput,
)
from sglang.srt.layers.moe.topk import StandardTopKOutput, TopK
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.quantization import gguf as gguf_runtime
from sglang.srt.layers.quantization.gguf import (
    GGUFConfig,
    GGUFMoEMethod,
    fused_moe_gguf,
    ggml_moe_get_block_size,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_flags, get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")


class TestGgufInactiveRoutes(CustomTestCase):
    def setUp(self):
        self.enterContext(
            get_context().override_server_args(model_path="dummy", device="cuda")
        )
        self.enterContext(
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.AUTO, a2a_backend=MoeA2ABackend.NONE
            )
        )
        self.enterContext(
            get_parallel().override(
                tp_size=1,
                tp_rank=0,
                attn_tp_size=1,
                attn_tp_rank=0,
                attn_dp_size=1,
                attn_cp_size=1,
                tp_group=None,
                moe_tp_size=1,
                moe_tp_rank=0,
                moe_ep_size=1,
                moe_ep_rank=0,
            )
        )

    @staticmethod
    def _weights(quant_type):
        rng = np.random.default_rng(491)
        shape13, shape2 = (4, 512, 256), (4, 256, 256)
        packed, dense = [], []
        for shape in (shape13, shape2):
            weight = rng.normal(0, 0.03, shape).astype(np.float32)
            qweight = quantize(weight, quant_type)
            packed.append(torch.from_numpy(qweight.copy()).cuda())
            dense.append(torch.from_numpy(dequantize(qweight, quant_type)).cuda())
        return packed, dense

    def test_loaded_expert_shards_are_materialized(self):
        """An odd number of packed blocks must line up through load and live reload."""
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        # Q4_0 stores 32 channels in 18 bytes. Down has three input blocks.
        qtype = torch.tensor(int(GGMLQuantizationType.Q4_0))
        gate, up = torch.arange(2 * 192 * 18).byte().view(2, 192, 18).chunk(2, dim=1)
        down = torch.arange(2 * 32 * 54).byte().view(2, 32, 54)
        # Each rank owns the half-open block range [first, last).
        cases = (
            (1, 0, 0, 3),
            (2, 0, 0, 1),
            (2, 1, 1, 3),
            (3, 1, 1, 2),
            (4, 0, 0, 0),
            (8, 5, 1, 2),
        )
        for size, rank, first, last in cases:
            with (
                self.subTest(tp_size=size, rank=rank),
                get_parallel().override(
                    tp_size=size,
                    tp_rank=rank,
                    attn_tp_size=size,
                    attn_tp_rank=rank,
                    moe_tp_size=size,
                    moe_tp_rank=rank,
                ),
                torch.device("cuda"),
            ):
                layer = FusedMoE(
                    num_experts=2,
                    top_k=2,
                    hidden_size=32,
                    intermediate_size=96,
                    layer_id=0,
                    quant_config=GGUFConfig(),
                )
                layer.weight_loader(
                    layer.w2_qweight_type, qtype, "qweight_type", "w2", 0
                )
                layer.weight_loader(
                    layer.w13_qweight_type, qtype, "qweight_type", "w1", 0
                )
                w13, w2 = layer.w13_qweight, layer.w2_qweight

                def load(expert, gate_weight, up_weight, down_weight):
                    layer.weight_loader(w13, gate_weight, "qweight", "w1", expert)
                    layer.weight_loader(w13, up_weight, "qweight", "w3", expert)
                    layer.weight_loader(w2, down_weight, "qweight", "w2", expert)

                for expert in range(2):
                    load(expert, gate[expert], up[expert], down[expert])
                layer.quant_method.process_weights_after_loading(layer)

                rows = slice(first * 32, last * 32)
                expected13 = torch.cat((gate[:, rows], up[:, rows]), dim=1)
                expected2 = down[:, :, first * 18 : last * 18]
                # Keep the storage a captured graph would read.
                live = (w13.detach(), w2.detach())
                for param in (w13, w2):
                    self.assertFalse(param.data_container or param.expert_data_map)
                if size == 1 or first == last:
                    hidden = torch.zeros((1, 32), dtype=torch.float16, device="cuda")
                    ids = torch.zeros((1, 1), dtype=torch.int32, device="cuda")
                    routes = StandardTopKOutput(
                        torch.ones_like(ids, dtype=torch.float32), ids, None
                    )
                    dispatched = StandardDispatchOutput(hidden, None, routes)
                    with patch.object(
                        gguf_runtime,
                        "select_gguf_moe",
                        side_effect=AssertionError("selected in forward"),
                    ):
                        output = layer.quant_method.apply(
                            layer, dispatched
                        ).hidden_states
                    if first == last:
                        torch.testing.assert_close(output, hidden)
                with self.assertRaisesRegex(ValueError, "expected"):
                    layer.weight_loader(w2, ~down[1, :, :36], "qweight", "w2", 1)
                for old, expected in zip(live, (expected13, expected2)):
                    torch.testing.assert_close(old.cpu(), expected)
                load(1, ~gate[1], ~up[1], ~down[1])
                for old, expected in zip(live, (expected13, expected2)):
                    torch.testing.assert_close(
                        old.cpu(), torch.stack((expected[0], ~expected[1]))
                    )

    def test_tp_rank_without_down_blocks_contributes_zero(self):
        qtype = GGMLQuantizationType.Q4_0
        hidden = torch.ones(1, 32, device="cuda", dtype=torch.float16)
        gate_up = hidden.new_empty((1, 0, 18), dtype=torch.uint8)
        down = gate_up.new_empty((1, 32, 0))
        weights = hidden.new_ones((1, 1))
        ids = weights.new_zeros((1, 1), dtype=torch.int32)
        output = fused_moe_gguf(
            hidden, gate_up, down, weights, ids, qtype, qtype, "silu"
        )
        torch.testing.assert_close(output, torch.zeros_like(hidden))

    @torch.inference_mode()
    def test_uneven_q2_k_tp_prefill(self):
        # Q2_K has 256 channels per block. TP2 splits three blocks as one and two.
        rng = np.random.default_rng(42)
        q8, q2 = GGMLQuantizationType.Q8_0, GGMLQuantizationType.Q2_K
        packed_up = quantize(rng.normal(0, 0.04, (2, 1536, 256)).astype(np.float32), q8)
        # The GGUF Python library decodes Q2_K. Construct finite packed blocks
        # with distinct payloads and FP16 super-block scales for its reference.
        blocks = rng.integers(0, 256, (2, 256, 3, 84), dtype=np.uint8)
        blocks[..., -4:] = np.array([0.003, 0.004], dtype=np.float16).view(np.uint8)
        packed_down = blocks.reshape(2, 256, -1)
        dense_up, dense_down = (
            torch.from_numpy(dequantize(w, qt)).cuda()
            for w, qt in ((packed_up, q8), (packed_down, q2))
        )
        gate, up = torch.from_numpy(packed_up).cuda().chunk(2, dim=1)
        down = torch.from_numpy(blocks).cuda()
        x = torch.from_numpy(rng.normal(0, 0.4, (80, 256)).astype(np.float16)).cuda()
        ids = torch.arange(2, device="cuda", dtype=torch.int32)[:, None].repeat(1, 80).T
        mix = torch.tensor([0.375, 0.625], device="cuda").expand_as(ids).contiguous()
        reference = torch.zeros_like(x, dtype=torch.float32)
        for expert in range(2):
            g, u = (x.float() @ dense_up[expert].T).chunk(2, dim=-1)
            reference += (
                (torch.nn.functional.silu(g) * u)
                @ dense_down[expert].T
                * mix[:, expert, None]
            )

        dp4a, staged = gguf_runtime.ggml_moe_a8, gguf_runtime.gguf_moe_mmq_staged

        def checked_dp4a(inp, weight, *args):
            if args[3] == q2:
                self.assertEqual(inp.size(1), 512)
                self.assertEqual(weight.size(-1), 2 * 84)
            return dp4a(inp, weight, *args)

        # The staged tensor-core kernel serves this batch and takes rows of any whole
        # number of blocks: no rank is padded. The dp4a kernel (the switch at legacy, a
        # GPU older than sm_80) reads two blocks a tile: the rank with one is padded.
        for classic in ("mma", "legacy"):
            combined = torch.zeros_like(reference)
            for first, last in ((0, 1), (1, 3)):
                rows = slice(first * 256, last * 256)
                w13 = torch.cat((gate[:, rows], up[:, rows]), dim=1)
                w2 = down[:, :, first:last].flatten(-2).contiguous()
                with (
                    self.subTest(classic=classic, blocks=last - first),
                    envs.SGLANG_GGUF_CLASSIC_MMQ.override(classic),
                    envs.SGLANG_GGUF_NATIVE_TYPES.override(""),
                    patch.object(
                        gguf_runtime, "ggml_moe_a8", side_effect=checked_dp4a
                    ) as dp4a_calls,
                    patch.object(
                        gguf_runtime, "gguf_moe_mmq_staged", side_effect=staged
                    ) as staged_calls,
                ):
                    out = fused_moe_gguf(x, w13, w2, mix, ids, q8, q2, "silu")
                    combined += out.float()
                    served, idle = staged_calls, dp4a_calls
                    if classic == "legacy":
                        served, idle = idle, served
                    self.assertEqual((served.call_count, idle.call_count), (2, 0))
                    passed_w2 = served.call_args.args[1]
                    if classic == "legacy" and first == 0:
                        torch.testing.assert_close(passed_w2[:, :, :84], w2)
                        self.assertEqual(passed_w2[:, :, 84:].count_nonzero().item(), 0)
                    else:
                        self.assertIs(passed_w2, w2)
            with self.subTest(classic=classic):
                self.assertLess(
                    ((combined - reference).norm() / reference.norm()).item(), 0.035
                )

    def test_mmq_expert_byte_offset_boundary(self):
        """The last expert's byte offset, including gaps between experts, determines the required kernel."""
        q2 = GGMLQuantizationType.Q2_K
        wide_op = object()
        wide_wheel = SimpleNamespace(wide_expert_offsets=wide_op)
        with patch.object(torch.ops.sgl_kernel, "ggml_moe_a8", wide_wheel):
            for stride in (2**30 - 1, 2**30, 2**31):
                # Two full Q2_K blocks per row. Metadata suffices to select the kernel.
                weight = torch.empty_strided(
                    (3, 32, 168), (stride, 168, 1), device="meta", dtype=torch.uint8
                )
                selected = gguf_runtime._select_gguf_mmq(weight, q2)
                self.assertIs(selected, None if 2 * stride < 2**31 else wide_op)

    @torch.inference_mode()
    def test_legacy_mmq_checks_the_padded_stride(self):
        """Padding can push the last expert past the old limit. Row chunks must reconstruct the same projection."""
        q2 = GGMLQuantizationType.Q2_K
        rows, tokens = 63, 8
        blocks = np.random.default_rng(42).integers(
            0, 256, (4, rows, 84), dtype=np.uint8
        )
        blocks[..., -4:] = np.array([0.003, 0.004], dtype=np.float16).view(np.uint8)
        weight = torch.from_numpy(blocks).cuda()
        x = torch.ones((tokens, 256), device="cuda", dtype=torch.float16)
        ids = (
            torch.arange(tokens, device="cuda", dtype=torch.int32)
            .remainder(4)
            .view(-1, 1)
        )
        layout = gguf_runtime.moe_align_block_size(ids, 4, 4, pad_expert_ids=True)
        native = torch.ops.sgl_kernel.ggml_moe_a8.default
        expected = native(
            torch.nn.functional.pad(x, (0, 256)),
            torch.nn.functional.pad(weight, (0, 84)),
            *layout,
            q2,
            rows,
            1,
            tokens,
        )
        # Scale the offset limit down: unpadded weights fit, padded rows split 32 + 31.
        limit = 3 * 32 * 168

        def checked(inp, packed, *args):
            self.assertLessEqual((packed.size(0) - 1) * packed.stride(0), limit)
            return native(inp, packed, *args)

        with (
            patch.object(gguf_runtime, "_GGUF_MMQ_INT32_MAX", limit),
            patch.object(torch.ops.sgl_kernel, "ggml_moe_a8", SimpleNamespace()),
            patch.object(gguf_runtime, "ggml_moe_a8", side_effect=checked) as launches,
        ):
            selected = gguf_runtime._select_gguf_mmq(weight, q2)
            actual = selected(x, weight, *layout, q2, rows, 1, tokens)
        self.assertGreater(launches.call_count, 1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_qwen3_cuda_routing_preserves_normalization(self):
        """GGUF must honor the model's selected-expert normalization on CUDA."""
        from transformers import Qwen3MoeConfig

        from sglang.srt.models.qwen3_moe import Qwen3MoeSparseMoeBlock

        hidden = torch.zeros((1, 256), device="cuda", dtype=torch.float16)
        logits = torch.tensor([[0.0, 1.0, 2.0, 3.0]], device="cuda")
        for normalize in (True, False):
            with self.subTest(norm_topk_prob=normalize), torch.device("cuda"):
                block = Qwen3MoeSparseMoeBlock(
                    layer_id=0,
                    config=Qwen3MoeConfig(
                        hidden_size=256,
                        moe_intermediate_size=256,
                        num_experts=4,
                        num_experts_per_tok=2,
                        norm_topk_prob=normalize,
                    ),
                    quant_config=GGUFConfig(),
                )
                output = block.topk(hidden, logits)
                expected = logits.softmax(dim=-1)[:, [3, 2]]
                if normalize:
                    expected /= expected.sum(dim=-1, keepdim=True)
                torch.testing.assert_close(output.topk_weights, expected)
                self.assertEqual(output.topk_ids.tolist(), [[3, 2]])

    @staticmethod
    def _padded_weight(rng, shape, quant_type):
        # The dp4a kernel reads Q4_0 rows in steps of 256 values, so past the end of a
        # row off that step: into the next row, and after the last row past the
        # tensor. SGLang's MoE parameters have no padded tail (ggml's tensors do), so
        # main's dp4a path reads past the last expert's last row there too. Zeros
        # past the end here keep that read finite.
        qweight = quantize(rng.normal(0, 0.03, shape).astype(np.float32), quant_type)
        storage = torch.zeros(qweight.size + 256, dtype=torch.uint8, device="cuda")
        storage[: qweight.size].copy_(torch.from_numpy(qweight.reshape(-1).copy()))
        return storage[: qweight.size].view(qweight.shape)

    @staticmethod
    def _method(packed, quant_type, *, global_experts=4):
        method = GGUFMoEMethod(GGUFConfig())
        layer = torch.nn.Module()
        method.create_weights(
            layer,
            num_experts=4,
            hidden_size=256,
            intermediate_size_per_partition=256,
            params_dtype=torch.float16,
        )
        for param, weight in zip((layer.w13_qweight, layer.w2_qweight), packed):
            param.materialize(weight.shape, device=weight.device, dtype=weight.dtype)
            param.data.copy_(weight)
        layer.w13_qweight_type.weight_type = int(quant_type)
        layer.w2_qweight_type.weight_type = int(quant_type)
        config = MoeRunnerConfig(
            num_experts=global_experts,
            num_local_experts=4,
            num_fused_shared_experts=0,
            hidden_size=256,
            intermediate_size_per_partition=256,
            top_k=2,
        )
        method.create_moe_runner(layer, config)
        config.runner_backend = method.get_moe_runner_backend(layer)
        return method, layer, StandardDispatcher(config)

    @staticmethod
    def _q8_1_matmul(inputs, weight, packed_weight, quant_type, input_sum=True):
        # GGUF GEMMs quantize each 32 input values to Q8_1, including an FP16
        # scale and input sum. CUDA roundf rounds halfway values away from zero.
        # input_sum=False: the block sum is the scale times the sum of the codes
        # (this tree's quantize_q8_1, up to the half it is stored in) or the int8
        # tensor-core MoE kernel applies Q4_0's zero point to the 8-bit values it
        # multiplies; input_sum=True: a prebuilt library from before this tree's
        # quantize_q8_1.cuh, which stores the sum of the inputs before rounding.
        blocks = inputs.float().unflatten(-1, (-1, 32))
        amax = blocks.abs().amax(dim=-1, keepdim=True)
        # A scalar divisor lets PyTorch multiply by its rounded reciprocal,
        # changing Q8_1 codes at ties compared with the native FP32 division.
        scale = amax / torch.full_like(amax, 127.0)
        denominator = torch.where(scale == 0, 1.0, scale)
        codes = blocks.sign() * torch.floor(blocks.abs() / denominator + 0.5)
        quantized = codes * scale.half().float()
        result = torch.einsum(
            "...bi,...nbi->...n", quantized, weight.unflatten(-1, (-1, 32))
        )
        if input_sum and quant_type == GGMLQuantizationType.Q4_0:
            # Q4_0 subtracts its zero point using the original FP16 input sum,
            # rather than summing the dequantized Q8_1 codes.
            weight_scale = (
                packed_weight.unflatten(-1, (-1, 18))[..., :2]
                .contiguous()
                .view(torch.float16)
                .squeeze(-1)
                .float()
            )
            sum_error = quantized.sum(dim=-1) - blocks.sum(dim=-1).half().float()
            result += 8 * torch.einsum("...b,...nb->...n", sum_error, weight_scale)
        return result.to(inputs.dtype)

    @classmethod
    def _reference(cls, hidden, logits, dense, packed, quant_type, input_sum=True):
        weights, ids = logits.float().softmax(dim=-1).topk(2, dim=-1)
        projected = cls._q8_1_matmul(
            hidden.unsqueeze(1), dense[0][ids], packed[0][ids], quant_type, input_sum
        )
        gate, up = projected.float().chunk(2, dim=-1)
        activated = (torch.nn.functional.silu(gate) * up).to(hidden.dtype)
        down = cls._q8_1_matmul(
            activated, dense[1][ids], packed[1][ids], quant_type, input_sum
        )
        weighted = (down.float() * weights.unsqueeze(-1)).to(hidden.dtype)
        return weighted.sum(dim=1).float()

    def test_block_size_metadata_without_tensor_arguments(self):
        # Runtime metadata must work without a Tensor-dispatched wheel operator.
        for quant_type in (GGMLQuantizationType.Q4_0, GGMLQuantizationType.Q8_0):
            with self.subTest(quant_type=quant_type):
                self.assertIn(ggml_moe_get_block_size(int(quant_type)), (4, 8))

    @torch.inference_mode()
    def test_padded_graph_replay_matches_unpadded_experts(self):
        """Changing the live count must zero dropped GGUF routes on every replay."""
        # "mma": the staged int8 tensor-core MoE kernel at the three sizes (32 routes
        # per expert and more); SGLANG_GGUF_CLASSIC_MMQ=legacy: the dp4a kernel above
        # 64 tokens, the multi-route vector kernel at 64
        for mode in ("mma", "legacy"):
            for quant_type in (GGMLQuantizationType.Q4_0, GGMLQuantizationType.Q8_0):
                packed, dense = self._weights(quant_type)
                for tokens, partial in ((64, 48), (65, 48), (96, 71)):
                    with (
                        self.subTest(mode=mode, quant_type=quant_type, tokens=tokens),
                        envs.SGLANG_GGUF_CLASSIC_MMQ.override(mode),
                        envs.SGLANG_GGUF_NATIVE_TYPES.override(""),
                    ):
                        self._check_graph(
                            packed, dense, quant_type, tokens, partial, mode
                        )

    def _check_graph(self, packed, dense, quant_type, tokens, partial, mode):
        method, layer, dispatcher = self._method(packed, quant_type)
        topk = TopK(
            top_k=2, layer_id=0, renormalize=False, allow_routed_experts_capture=False
        )
        topk.bind_runner_backend(method.get_moe_runner_backend(layer))
        generator = torch.Generator(device="cuda").manual_seed(tokens)
        base_hidden = torch.randn(
            tokens, 256, generator=generator, device="cuda"
        ).half()
        base_logits = torch.randn(tokens, 4, generator=generator, device="cuda")
        logits = base_logits.clone()
        hidden = base_hidden.clone()
        live_count = torch.tensor(tokens, device="cuda", dtype=torch.int32)
        batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=torch.zeros(tokens, device="cuda", dtype=torch.int64),
            req_pool_indices=torch.zeros(1, device="cuda", dtype=torch.int64),
            seq_lens=torch.tensor([tokens], device="cuda", dtype=torch.int32),
            out_cache_loc=torch.arange(tokens, device="cuda"),
            seq_lens_sum=tokens,
            positions=torch.arange(tokens, device="cuda"),
            num_token_non_padded=live_count,
            global_num_token_non_padded=live_count,
        )

        def run():
            with forward_context(
                ForwardContext(attn_backend=None), forward_batch=batch
            ):
                routes = topk.forward_cuda(hidden, logits)
                dispatched = dispatcher.dispatch(hidden, routes)
                combined = method.apply(layer, dispatched)
                return dispatcher.combine(combined), routes.topk_ids

        native_outputs = []
        # the tensor-core kernel takes its block size last, the dp4a kernel's is 4
        provider_name = "gguf_moe_mmq_staged" if mode == "mma" else "ggml_moe_a8"
        native_mmq = getattr(gguf_runtime, provider_name)
        observed = mode == "mma" or tokens > 64

        def record_mmq_outputs(*args, **kwargs):
            if not torch.cuda.is_current_stream_capturing():
                # Fail before native dispatch if a slack block can index expert E.
                self.assertTrue(bool((args[3] < args[1].shape[0]).all()))
                used_blocks = args[4].item() // (args[9] if mode == "mma" else 4)
                self.assertTrue(bool((args[3][used_blocks:] == -1).all()))
            result = native_mmq(*args, **kwargs)
            if torch.cuda.is_current_stream_capturing():
                native_outputs.append(result)
            return result

        # Observe the real provider's returned buffers without replacing its
        # computation. Poisoning them makes a skipped MMQ store deterministic (the
        # staged kernel's outputs are not zero-filled: the row of a dropped route
        # keeps the poison, and nothing after it may read that row).
        observe_mmq = (
            patch.object(gguf_runtime, provider_name, record_mmq_outputs)
            if observed
            else nullcontext()
        )
        with observe_mmq:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    run()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output, ids = run()
        self.assertEqual(len(native_outputs), 2 if observed else 0)
        # Dropped routes must not consume poisoned native intermediates.
        for live in (tokens, partial, 0, partial // 2, tokens):
            hidden.copy_(base_hidden)
            hidden[live:].fill_(float("nan"))
            logits.copy_(base_logits)
            logits[live:].fill_(float("nan"))
            live_count.fill_(live)
            output.fill_(float("nan"))
            for intermediate in native_outputs:
                intermediate.fill_(float("nan"))
            graph.replay()
            self.assertTrue(torch.isfinite(output).all().item())
            self.assertTrue((ids[live:] == -1).all().item())
            self.assertEqual(torch.count_nonzero(output[live:]).item(), 0)
            if live:
                # the kernels of this tree, or above 64 tokens with "legacy" the
                # prebuilt library's MMQ kernel, whose block sum is this tree's only
                # when the library is built from it (SGLANG_TEST_GGUF_AOT_Q8=1)
                expected = self._reference(
                    base_hidden[:live],
                    base_logits[:live],
                    dense,
                    packed,
                    quant_type,
                    input_sum=tokens > 64
                    and mode == "legacy"
                    and not os.environ.get("SGLANG_TEST_GGUF_AOT_Q8"),
                )
                self.assertGreater(expected.abs().max().item(), 1e-3)
                torch.testing.assert_close(
                    output[:live].float(), expected, atol=2e-3, rtol=0.06
                )

    @torch.inference_mode()
    def test_mmq_prefix_preserves_activation_memory_budget(self):
        """Preparing MMQ routes must not duplicate the caller's activation matrix."""
        tokens, hidden, intermediate, experts = 8192, 4096, 128, 4
        inputs = torch.ones(tokens, hidden, device="cuda", dtype=torch.float16)
        ids = torch.zeros(tokens, 2, device="cuda", dtype=torch.int32)
        weights = torch.full((tokens, 2), 0.5, device="cuda")
        packed_up = torch.empty(
            experts,
            2 * intermediate,
            hidden // 32 * 18,
            device="cuda",
            dtype=torch.uint8,
        )
        packed_down = torch.empty(
            experts,
            hidden,
            intermediate // 32 * 18,
            device="cuda",
            dtype=torch.uint8,
        )

        class ProjectionReached(Exception):
            pass

        def stop_before_projection(*args, **kwargs):
            raise ProjectionReached

        def run_prefix():
            with self.assertRaises(ProjectionReached):
                fused_moe_gguf(
                    inputs,
                    packed_up,
                    packed_down,
                    weights,
                    ids,
                    GGMLQuantizationType.Q4_0,
                    GGMLQuantizationType.Q4_0,
                    "silu",
                )

        from torch.utils._python_dispatch import TorchDispatchMode

        allocations = []

        class ObserveAllocations(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                result = func(*args, **(kwargs or {}))
                input_storage = {
                    arg.untyped_storage().data_ptr()
                    for arg in args
                    if isinstance(arg, torch.Tensor)
                }
                if (
                    isinstance(result, torch.Tensor)
                    and result.numel()
                    and result.untyped_storage().data_ptr() not in input_storage
                ):
                    allocations.append(result.untyped_storage().nbytes())
                return result

        with patch.object(gguf_runtime, "ggml_moe_a8", stop_before_projection):
            run_prefix()
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            with ObserveAllocations():
                run_prefix()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() - allocated
        # One output and four alignment buffers; no intermediate masks or ranges.
        self.assertLessEqual(len(allocations), 5)
        budget = inputs.numel() * inputs.element_size() + 128 * 1024
        self.assertLessEqual(peak, budget)

    @torch.inference_mode()
    def test_experts_off_the_256_step_keep_the_dp4a_kernel(self):
        """Above 64 tokens a classic type runs a tensor-core MoE kernel (the staged
        one at these loads) only when every projection of that type is whole steps of
        256 values: an expert width (128, 1408) or a hidden size off that step keeps
        the dp4a kernel."""
        rng = np.random.default_rng(1408)
        generator = torch.Generator(device="cuda").manual_seed(1408)
        experts, top_k = 4, 2

        def observe(name, calls):
            kernel = getattr(gguf_runtime, name)

            def call(*args, **kwargs):
                calls.append(name)
                return kernel(*args, **kwargs)

            return patch.object(gguf_runtime, name, call)

        for quant_type in (GGMLQuantizationType.Q4_0, GGMLQuantizationType.Q8_0):
            for hidden, width in ((256, 128), (256, 1408), (1408, 256), (256, 512)):
                whole = hidden % 256 == 0 and width % 256 == 0
                shapes = ((experts, 2 * width, hidden), (experts, hidden, width))
                packed = [self._padded_weight(rng, s, quant_type) for s in shapes]
                for tokens in (65, 300):
                    with self.subTest(
                        quant_type=quant_type, hidden=hidden, width=width, tokens=tokens
                    ):
                        x = torch.randn(
                            tokens, hidden, generator=generator, device="cuda"
                        ).half()
                        scores = torch.rand(
                            tokens, experts, generator=generator, device="cuda"
                        )
                        ids = scores.argsort(dim=1)[:, :top_k].to(torch.int32)
                        weights = torch.rand(
                            tokens, top_k, generator=generator, device="cuda"
                        )
                        args = (x, *packed, weights, ids.contiguous())
                        calls = []
                        with (
                            envs.SGLANG_GGUF_CLASSIC_MMQ.override("mma"),
                            envs.SGLANG_GGUF_NATIVE_TYPES.override(""),
                            observe("ggml_moe_a8", calls),
                            observe("gguf_moe_mmq", calls),
                            observe("gguf_moe_mmq_staged", calls),
                        ):
                            got = fused_moe_gguf(*args, quant_type, quant_type, "silu")
                        kernel = "gguf_moe_mmq_staged" if whole else "ggml_moe_a8"
                        self.assertEqual(calls, [kernel, kernel])
                        self.assertTrue(torch.isfinite(got).all().item())
                        self.assertGreater(got.abs().max().item(), 1e-3)
                        if whole:
                            continue
                        # the earlier kernel's own bits
                        with envs.SGLANG_GGUF_CLASSIC_MMQ.override("legacy"):
                            legacy = fused_moe_gguf(
                                *args, quant_type, quant_type, "silu"
                            )
                        torch.testing.assert_close(got, legacy, rtol=0, atol=0)

    def test_classic_mmq_admission_holds_the_launchers_int32_bounds(self):
        """The tensor-core MoE launcher refuses routes x rows, or an expert's rows x
        row bytes, past int32 offsets; the admission refuses the same shapes, so such
        a layer keeps the earlier kernels instead of raising."""
        quant_type = int(GGMLQuantizationType.Q4_0)
        # 4096 rows of 256 values (8 blocks of 18 bytes)
        w = torch.empty((1, 4096, 144), dtype=torch.uint8)
        limit = (2**31 - 1) // 4096
        self.assertTrue(gguf_runtime._classic_mmq_serves(w, quant_type, limit))
        self.assertFalse(gguf_runtime._classic_mmq_serves(w, quant_type, limit + 1))
        tall = torch.empty((1, 1, 144), dtype=torch.uint8)
        tall = tall.expand(1, (2**31 - 1) // 144 + 1, 144)
        self.assertFalse(gguf_runtime._classic_mmq_serves(tall, quant_type, 1))
        self.assertTrue(gguf_runtime._classic_mmq_serves(tall[:, :-1], quant_type, 1))

    def test_classic_types_keep_the_dp4a_kernel_below_sm80(self):
        """Below compute capability 8.0 the int8 tensor-core code traps or does not
        build: a classic MoE layer above 64 tokens keeps the dp4a kernel and its bits,
        and a dense layer never takes the batched MMQ kernel."""
        rng = np.random.default_rng(80)
        generator = torch.Generator(device="cuda").manual_seed(80)
        experts, top_k, tokens = 4, 2, 96
        quant_type = GGMLQuantizationType.Q4_0
        shapes = ((experts, 512, 256), (experts, 256, 256))
        packed = [self._padded_weight(rng, s, quant_type) for s in shapes]
        x = torch.randn(tokens, 256, generator=generator, device="cuda").half()
        scores = torch.rand(tokens, experts, generator=generator, device="cuda")
        ids = scores.argsort(dim=1)[:, :top_k].to(torch.int32).contiguous()
        weights = torch.rand(tokens, top_k, generator=generator, device="cuda")
        args = (x, *packed, weights, ids, quant_type, quant_type, "silu")
        dense = self._padded_weight(rng, (256, 256), quant_type)
        xd = torch.randn(20, 256, generator=generator, device="cuda").half()
        calls = []

        def observe(name):
            kernel = getattr(gguf_runtime, name)

            def call(*a, **k):
                calls.append(name)
                return kernel(*a, **k)

            return patch.object(gguf_runtime, name, call)

        self.addCleanup(gguf_runtime._mma_capable.cache_clear)
        gguf_runtime._mma_capable.cache_clear()
        with (
            patch.object(gguf_runtime, "get_device_capability", return_value=(7, 5)),
            envs.SGLANG_GGUF_CLASSIC_MMQ.override("mma"),
            envs.SGLANG_GGUF_NATIVE_TYPES.override(""),
            observe("ggml_moe_a8"),
            observe("gguf_moe_mmq"),
        ):
            self.assertEqual(gguf_runtime.classic_mmq_types(), frozenset())
            got = fused_moe_gguf(*args)
            for rows in (3, 20):
                route = gguf_runtime.native_dense_route(xd[:rows], dense, quant_type)
                self.assertIsNone(route)
        self.assertEqual(calls, ["ggml_moe_a8", "ggml_moe_a8"])
        gguf_runtime._mma_capable.cache_clear()
        with (
            envs.SGLANG_GGUF_CLASSIC_MMQ.override("mma"),
            envs.SGLANG_GGUF_NATIVE_TYPES.override(""),
        ):
            self.assertEqual(
                gguf_runtime.native_dense_route(xd, dense, quant_type), "mmq"
            )
        with envs.SGLANG_GGUF_CLASSIC_MMQ.override("legacy"):
            legacy = fused_moe_gguf(*args)
        torch.testing.assert_close(got, legacy, rtol=0, atol=0)

    def test_dense_vector_kernel_is_built_at_load(self):
        """A dense layer builds the dense vector kernel of its type when its weights
        are loaded, so its first decode-size batch compiles nothing; with
        SGLANG_GGUF_VEC_ROWS_PER_PASS=0 that kernel is off and nothing is built."""
        dtype = torch.bfloat16
        method = gguf_runtime.GGUFLinearMethod(GGUFConfig())
        method.params_dtype = dtype
        # one packed row of two blocks: Q4_K (ggml) and IQ4_KS (ik, a 4-byte row header)
        for quant_type, row_bytes in ((12, 2 * 144), (144, 4 + 2 * 136)):
            layer = SimpleNamespace(
                qweight=torch.zeros((4, row_bytes), dtype=torch.uint8),
                qweight_type=SimpleNamespace(weight_type=quant_type),
            )
            asked = []
            with (
                envs.SGLANG_GGUF_NATIVE_TYPES.override("all"),
                patch.object(gguf_runtime, "gguf_mmq_matmul_prepare"),
                patch.object(gguf_runtime, "gguf_dequantize_warmup"),
                patch.object(gguf_runtime, "gguf_dequantize_reserve"),
                patch.object(gguf_runtime, "_jit_gguf_moe_vec_module"),
                patch.object(
                    gguf_runtime,
                    "gguf_vec_rows_prepare",
                    lambda d, types: asked.append((d, {int(t) for t in types})),
                ),
            ):
                method._prepare_jit_dequant(layer)
            self.assertEqual(asked, [(dtype, {quant_type})], quant_type)
        built = []
        with (
            envs.SGLANG_GGUF_VEC_ROWS_PER_PASS.override(16),
            patch.object(
                gguf_moe_vec,
                "_jit_gguf_vec_rows_module",
                lambda d, t: built.append((d, t)),
            ),
        ):
            # a type of neither table (F16) is left out
            gguf_moe_vec.gguf_vec_rows_prepare(dtype, {12, 144, 1})
            self.assertEqual(sorted(built), [(dtype, 12), (dtype, 144)])
            gguf_moe_vec.gguf_vec_rows_prepare(torch.float64, {12})
            with envs.SGLANG_GGUF_VEC_ROWS_PER_PASS.override(0):
                gguf_moe_vec.gguf_vec_rows_prepare(dtype, {12, 144})
            self.assertEqual(len(built), 2)

    def test_dense_layer_builds_the_moe_vector_kernel_only_when_used(self):
        """A dense layer of an ik type runs the MoE vector kernel only with
        SGLANG_GGUF_VEC_ROWS_PER_PASS=0 (else the dense vector kernel): its load
        builds that kernel then and only then."""
        dtype = torch.bfloat16
        method = gguf_runtime.GGUFLinearMethod(GGUFConfig())
        method.params_dtype = dtype
        # IQ4_KS: one packed row of two blocks after a 4-byte row header
        layer = SimpleNamespace(
            qweight=torch.zeros((4, 4 + 2 * 136), dtype=torch.uint8),
            qweight_type=SimpleNamespace(weight_type=144),
        )
        for rows, expect in ((16, []), (0, [(dtype, 144)])):
            asked = []
            with (
                envs.SGLANG_GGUF_NATIVE_TYPES.override("all"),
                envs.SGLANG_GGUF_VEC_ROWS_PER_PASS.override(rows),
                patch.object(gguf_runtime, "gguf_mmq_matmul_prepare"),
                patch.object(gguf_runtime, "gguf_dequantize_warmup"),
                patch.object(gguf_runtime, "gguf_dequantize_reserve"),
                patch.object(gguf_runtime, "gguf_vec_rows_prepare"),
                patch.object(
                    gguf_runtime,
                    "_jit_gguf_moe_vec_module",
                    lambda d, t: asked.append((d, t)),
                ),
            ):
                method._prepare_jit_dequant(layer)
            self.assertEqual(asked, expect, rows)

    def test_moe_mmq_kernel_of_classic_types_is_built_at_load(self):
        """A MoE layer of classic types builds the tensor-core MMQ kernel of its types
        when its weights are loaded, so its first batch above 64 tokens compiles
        nothing: only when every projection runs on it (experts of whole 256-value
        steps) and not with SGLANG_GGUF_CLASSIC_MMQ=legacy or
        SGLANG_GGUF_NATIVE_TYPES=none."""
        method = gguf_runtime.GGUFMoEMethod(GGUFConfig())

        def layer(w13_type, w13_values, w2_type, w2_values):
            def experts(quant_type, rows, values):
                block_size, type_size = GGML_QUANT_SIZES[quant_type]
                row_bytes = values // block_size * type_size
                return torch.zeros(
                    (2, rows, row_bytes), dtype=torch.uint8, device="cuda"
                )

            return SimpleNamespace(
                w13_qweight=experts(w13_type, 512, w13_values),
                w13_qweight_type=SimpleNamespace(weight_type=int(w13_type)),
                w2_qweight=experts(w2_type, w13_values, w2_values),
                w2_qweight_type=SimpleNamespace(weight_type=int(w2_type)),
                materialize_gguf_weights=lambda: None,
            )

        Q = GGMLQuantizationType
        cases = (
            ("mma", layer(Q.Q4_K, 256, Q.Q4_K, 256), {12}),
            ("mma", layer(Q.Q4_K, 512, Q.Q6_K, 256), {12, 14}),
            ("mma", layer(Q.IQ2_S, 256, Q.IQ2_S, 512), {22}),
            # a projection of 288 values a row keeps the earlier kernels
            ("mma", layer(Q.Q4_0, 256, Q.Q4_0, 288), set()),
            ("mma", layer(Q.Q4_K, 256, Q.Q4_0, 288), set()),
            ("legacy", layer(Q.Q4_K, 256, Q.Q4_K, 256), set()),
            ("none", layer(Q.Q4_K, 256, Q.Q4_K, 256), set()),
        )
        for mode, moe_layer, expected in cases:
            built = []
            with (
                envs.SGLANG_GGUF_CLASSIC_MMQ.override(
                    "legacy" if mode == "legacy" else "mma"
                ),
                envs.SGLANG_GGUF_NATIVE_TYPES.override(
                    "none" if mode == "none" else "all"
                ),
                patch.object(
                    gguf_runtime,
                    "_jit_gguf_moe_mmq_module",
                    lambda d, t, b: built.append((d, t, b)),
                ),
            ):
                method.process_weights_after_loading(moe_layer)
            self.assertEqual({t for _, t, _ in built}, expected, (mode, expected))
            for dtype, quant_type, block in built:
                self.assertEqual(dtype, torch.bfloat16)
                self.assertEqual(
                    block, gguf_runtime.gguf_moe_mmq_block_size(quant_type)
                )

    @torch.inference_mode()
    def test_nonlocal_routes_preserve_local_contributions(self):
        """A nonlocal slot must not erase the same token's valid expert result."""
        packed, dense = self._weights(GGMLQuantizationType.Q4_0)
        with get_parallel().override(
            tp_size=2,
            tp_rank=1,
            attn_tp_size=2,
            attn_tp_rank=1,
            moe_ep_size=2,
            moe_ep_rank=1,
        ):
            method, layer, dispatcher = self._method(
                packed, GGMLQuantizationType.Q4_0, global_experts=8
            )
        hidden = torch.full((3, 256), 0.25, device="cuda", dtype=torch.float16)
        ids = torch.tensor([[4, 1], [-1, 5], [0, 2]], device="cuda", dtype=torch.int32)
        weights = torch.tensor(
            [[0.7, float("nan")], [float("nan"), 0.6], [float("nan"), float("nan")]],
            device="cuda",
        )
        hidden[2].fill_(float("nan"))
        routes = StandardTopKOutput(weights, ids, None)
        output = dispatcher.combine(
            method.apply(layer, dispatcher.dispatch(hidden, routes))
        )
        self.assertTrue(torch.isfinite(output).all().item())
        self.assertEqual(torch.count_nonzero(output[2]).item(), 0)
        for token, expert, scale in ((0, 0, 0.7), (1, 1, 0.6)):
            projected = self._q8_1_matmul(
                hidden[token],
                dense[0][expert],
                packed[0][expert],
                GGMLQuantizationType.Q4_0,
                input_sum=False,
            )
            gate, up = projected.float().chunk(2)
            activated = (torch.nn.functional.silu(gate) * up).half()
            expected = (
                (
                    self._q8_1_matmul(
                        activated,
                        dense[1][expert],
                        packed[1][expert],
                        GGMLQuantizationType.Q4_0,
                        input_sum=False,
                    ).float()
                    * scale
                )
                .half()
                .float()
            )
            torch.testing.assert_close(
                output[token].float(), expected, atol=2e-3, rtol=0.06
            )

    @torch.inference_mode()
    def test_cuda_vector_uses_original_ids_without_route_preparation(self):
        """Real CUDA projections consume negative routes without a clamp launch."""
        from sgl_kernel.quantization import ggml_moe_a8_vec as legacy_vector
        from torch.utils._python_dispatch import TorchDispatchMode

        ids = torch.tensor(
            [[-1, 1], [0, -3], [-1, -1]], device="cuda", dtype=torch.int32
        )
        scores = torch.tensor(
            [[float("nan"), 0.75], [0.5, float("nan")], [float("nan"), float("nan")]],
            device="cuda",
        )
        hidden = torch.full((3, 256), 0.25, device="cuda", dtype=torch.float16)
        hidden[-1].fill_(float("nan"))
        raw_ids = ids.clone()
        route_ops = []
        actual_vector = gguf_runtime.ggml_moe_a8_vec

        class ObserveRoutePreparation(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func in (
                    torch.ops.aten.clamp_min.default,
                    torch.ops.aten.clamp_min.out,
                    torch.ops.aten._to_copy.default,
                ):
                    route_ops.append(str(func))
                return func(*args, **(kwargs or {}))

        def observe_vector(inputs, weights, routes, *args):
            self.assertEqual(routes.data_ptr(), ids.data_ptr())
            return actual_vector(inputs, weights, routes, *args)

        # Q4_0 adds a product of the Q8_1 block sum, which the prebuilt library writes
        # with its own copy of quantize_q8_1.cuh: it gives this tree's bits only when it
        # is built from this tree (SGLANG_TEST_GGUF_AOT_Q8=1). Without that the clamped
        # reference of Q4_0 runs this tree's kernel; Q8_0 reads no sum.
        own_library = bool(os.environ.get("SGLANG_TEST_GGUF_AOT_Q8"))
        for quant_type in (GGMLQuantizationType.Q4_0, GGMLQuantizationType.Q8_0):
            packed, _ = self._weights(quant_type)
            reads_sum = quant_type == GGMLQuantizationType.Q4_0
            reference = (
                actual_vector if reads_sum and not own_library else legacy_vector
            )
            with (
                patch.object(gguf_runtime, "ggml_moe_a8_vec", reference),
                envs.SGLANG_GGUF_MOE_KERNEL.override("vec"),
            ):
                expected = fused_moe_gguf(
                    hidden.nan_to_num(),
                    *packed,
                    scores.nan_to_num(),
                    ids.clamp_min(0),
                    quant_type,
                    quant_type,
                    "silu",
                )
            route_ops.clear()
            with (
                ObserveRoutePreparation(),
                patch.object(gguf_runtime, "ggml_moe_a8_vec", observe_vector),
                # the vector kernel at this load too (4 experts: 1.5 routes each)
                envs.SGLANG_GGUF_MOE_KERNEL.override("vec"),
            ):
                actual = fused_moe_gguf(
                    hidden, *packed, scores, ids, quant_type, quant_type, "silu"
                )
            self.assertEqual(route_ops, [])
            self.assertTrue(bool(torch.isfinite(actual).all()))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(ids, raw_ids, rtol=0, atol=0)

    @torch.inference_mode()
    def test_musa_branch_preserves_input_and_route_budgets(self):
        """MUSA consumers exclude NaNs without input copies or route temporaries.

        CUDA execution covers Python dispatch; native MUSA runs in its own CI lane.
        """
        from sgl_kernel import gelu_and_mul as legacy_gelu_and_mul
        from sgl_kernel import silu_and_mul as legacy_silu_and_mul
        from torch.utils._python_dispatch import TorchDispatchMode

        from sglang.kernels.ops.moe.gguf_moe_weights_aot import resolve_gguf_moe_weights
        from sglang.srt.utils import is_musa

        finalizer = resolve_gguf_moe_weights("musa" if is_musa() else "cuda")
        finalizers = (None,) if finalizer is None else (None, finalizer)
        for finalizer in finalizers:
            with self.subTest(native_finalizer=finalizer is not None):
                for quant_type in (
                    GGMLQuantizationType.Q4_0,
                    GGMLQuantizationType.Q8_0,
                ):
                    packed, _ = self._weights(quant_type)
                    for tokens in (3, 96):
                        for activation in ("silu", "gelu"):
                            with self.subTest(
                                quant_type=quant_type,
                                tokens=tokens,
                                activation=activation,
                            ):
                                repeats = (tokens + 2) // 3
                                ids = torch.tensor(
                                    [[0, 1], [1, -1], [-1, -1]],
                                    device="cuda",
                                    dtype=torch.int32,
                                ).repeat(repeats, 1)[:tokens]
                                weights = torch.tensor(
                                    [
                                        [0.25, 0.75],
                                        [0.5, float("nan")],
                                        [float("nan"), float("nan")],
                                    ],
                                    device="cuda",
                                ).repeat(repeats, 1)[:tokens]
                                inactive = ids < 0
                                inputs = (
                                    torch.linspace(
                                        0.125,
                                        2.0,
                                        tokens,
                                        device="cuda",
                                        dtype=torch.float16,
                                    )
                                    .unsqueeze(1)
                                    .expand(tokens, 256)
                                    .contiguous()
                                )
                                inputs[inactive.all(dim=-1)] = float("nan")
                                provider_name = (
                                    "ggml_moe_a8" if tokens > 64 else "ggml_moe_a8_vec"
                                )
                                native = (
                                    gguf_runtime.ggml_moe_a8
                                    if tokens > 64
                                    else gguf_runtime.ggml_moe_a8_vec
                                )
                                calls = 0
                                route_costs = []

                                class ObserveRouteCosts(TorchDispatchMode):
                                    def __torch_dispatch__(
                                        self, func, types, args=(), kwargs=None
                                    ):
                                        if func in (
                                            torch.ops.aten.lt.Scalar,
                                            torch.ops.aten.clamp_min.default,
                                            torch.ops.aten.clamp_min.out,
                                            torch.ops.aten.masked_fill.Scalar,
                                            torch.ops.aten.masked_fill_.Scalar,
                                            torch.ops.aten.arange.default,
                                        ):
                                            route_costs.append(str(func))
                                        return func(*args, **(kwargs or {}))

                                def observe_projection(
                                    projection_input, *args, **kwargs
                                ):
                                    nonlocal calls
                                    if calls == 0:
                                        self.assertEqual(
                                            projection_input.data_ptr(),
                                            inputs.data_ptr(),
                                        )
                                    if finalizer is not None and tokens <= 64:
                                        self.assertIs(args[1], ids)
                                    calls += 1
                                    return native(projection_input, *args, **kwargs)

                                with (
                                    # the tensor-core MoE kernel is CUDA's only: on
                                    # MUSA the classic types keep the dp4a kernel
                                    envs.SGLANG_GGUF_CLASSIC_MMQ.override("legacy"),
                                    patch.object(gguf_runtime, "_is_cuda", False),
                                    patch.object(gguf_runtime, "_is_musa", True),
                                    patch.object(
                                        gguf_runtime,
                                        "_musa_apply_gguf_moe_weights",
                                        None,
                                    ),
                                    patch.object(
                                        gguf_runtime,
                                        "silu_and_mul",
                                        legacy_silu_and_mul,
                                    ),
                                    patch.object(
                                        gguf_runtime,
                                        "gelu_and_mul",
                                        legacy_gelu_and_mul,
                                    ),
                                ):
                                    expected = fused_moe_gguf(
                                        inputs.nan_to_num(),
                                        *packed,
                                        weights.masked_fill(inactive, 0),
                                        ids.clamp_min(0),
                                        quant_type,
                                        quant_type,
                                        activation,
                                    )
                                    with (
                                        ObserveRouteCosts(),
                                        patch.object(
                                            gguf_runtime,
                                            provider_name,
                                            observe_projection,
                                        ),
                                        patch.object(
                                            gguf_runtime,
                                            "_musa_apply_gguf_moe_weights",
                                            finalizer,
                                        ),
                                    ):
                                        actual = fused_moe_gguf(
                                            inputs,
                                            *packed,
                                            weights,
                                            ids,
                                            quant_type,
                                            quant_type,
                                            activation,
                                        )
                                self.assertEqual(calls, 2)
                                if finalizer is not None:
                                    self.assertEqual(route_costs, [])
                                self.assertGreater(expected.abs().max().item(), 1e-3)
                                self.assertTrue(torch.isfinite(actual).all().item())
                                self.assertEqual(
                                    torch.count_nonzero(
                                        actual[inactive.all(dim=-1)]
                                    ).item(),
                                    0,
                                )
                                torch.testing.assert_close(
                                    actual, expected, rtol=0, atol=0
                                )

    @torch.inference_mode()
    def test_unquantized_fallback_drops_negative_ids(self):
        """Dropped routes stay zero without adding a valid-route accumulator."""
        from torch.utils._python_dispatch import TorchDispatchMode

        generator = torch.Generator(device="cuda").manual_seed(17)
        w13 = torch.randn(2, 32, 16, generator=generator, device="cuda").half() / 16
        w2 = torch.randn(2, 16, 16, generator=generator, device="cuda").half() / 16
        hidden = torch.ones(4, 16, device="cuda", dtype=torch.float16)
        hidden[-1].fill_(float("nan"))
        ids = torch.tensor(
            [[0, -3, -1], [0, 1, 0], [-1, 1, 0], [-1, -3, -1]],
            device="cuda",
            dtype=torch.int32,
        )
        weights = torch.tensor(
            [
                [1.0, float("nan"), float("nan")],
                [0.2, 0.3, 0.5],
                [float("nan"), 0.75, 0.25],
                [float("nan"), float("nan"), float("nan")],
            ],
            device="cuda",
        )
        original_hidden, original_ids, original_weights = (
            hidden.clone(),
            ids.clone(),
            weights.clone(),
        )
        observed = {
            op: []
            for op in (
                torch.ops.aten.zeros_like.default,
                torch.ops.aten.add_.Tensor,
                torch.ops.aten.mul_.Tensor,
                torch.ops.aten.zero_.default,
            )
        }

        class ObserveTensorOps(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func in observed:
                    observed[func].append(args[0].data_ptr())
                return func(*args, **(kwargs or {}))

        with ObserveTensorOps():
            output = fused_moe_gguf(
                hidden,
                w13,
                w2,
                weights,
                ids,
                GGMLQuantizationType.F16,
                GGMLQuantizationType.F16,
                "silu",
            )
        projected = torch.einsum("th,enh->ten", hidden.nan_to_num(), w13)
        gate, up = projected.float().chunk(2, dim=-1)
        activated = (torch.nn.functional.silu(gate) * up).to(hidden.dtype)
        experts = torch.einsum("tek,eok->teo", activated, w2)
        selected = experts.gather(
            1, ids.clamp_min(0).long().unsqueeze(-1).expand(-1, -1, hidden.shape[1])
        )
        expected = (
            selected.float() * weights.masked_fill(ids < 0, 0).unsqueeze(-1)
        ).sum(dim=1)
        self.assertGreater(expected.abs().max().item(), 1e-3)
        self.assertTrue(torch.isfinite(output).all().item())
        self.assertEqual(torch.count_nonzero(output[-1]).item(), 0)
        torch.testing.assert_close(output.float(), expected, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(hidden, original_hidden, equal_nan=True)
        torch.testing.assert_close(ids, original_ids)
        torch.testing.assert_close(weights, original_weights, equal_nan=True)
        self.assertNotEqual(output.data_ptr(), hidden.data_ptr())
        self.assertEqual(observed[torch.ops.aten.zeros_like.default], [])
        self.assertEqual(
            observed[torch.ops.aten.zero_.default], [output[-1].data_ptr()]
        )
        weighted_outputs = observed[torch.ops.aten.mul_.Tensor]
        self.assertEqual(len(weighted_outputs), 6)
        self.assertEqual(
            observed[torch.ops.aten.add_.Tensor],
            [weighted_outputs[1], weighted_outputs[1], weighted_outputs[4]],
        )

    @torch.inference_mode()
    def test_vector_branch_of_ggml_types_chunks_routes_past_the_grid(self):
        """The vector kernel puts the routes on the CUDA z-grid (at most 65535). A
        layer of ggml's i-quants alone (no MMQ of their own) reaches it below one
        route per expert at every size when the classic MoE MMQ does not serve it
        (here: at every load, by the switch): a prefill of 8192 tokens at top-8 is
        65536 routes and runs in parts, each token's bits those of a call of its own
        part."""
        generator = torch.Generator(device="cuda").manual_seed(8192)
        experts, top_k, tokens, hidden, width = 16, 8, 8192, 256, 256
        # block scales that keep the fp16 outputs in range (IQ4_XS adds a 6-bit
        # scale a 32-value group)
        scales = {GGMLQuantizationType.IQ4_NL: 1e-3, GGMLQuantizationType.IQ4_XS: 1e-4}
        for quant_type, scale in scales.items():
            block, size = GGML_QUANT_SIZES[quant_type]
            packed = []
            for rows, cols in ((2 * width, hidden), (hidden, width)):
                data = torch.randint(
                    0,
                    256,
                    (experts, rows, cols // block, size),
                    generator=generator,
                    device="cuda",
                    dtype=torch.uint8,
                )
                # a finite block scale (both types start with an fp16 one)
                data[..., :2] = (
                    torch.tensor([scale], dtype=torch.float16).view(torch.uint8).cuda()
                )
                packed.append(data.flatten(2).contiguous())
            x = torch.randn(tokens, hidden, generator=generator, device="cuda").half()
            scores = torch.rand(tokens, experts, generator=generator, device="cuda")
            ids = scores.argsort(dim=1)[:, :top_k].to(torch.int32).contiguous()
            weights = torch.rand(tokens, top_k, generator=generator, device="cuda")
            with (
                self.subTest(quant_type=quant_type),
                envs.SGLANG_GGUF_CLASSIC_MMQ.override("legacy"),
                envs.SGLANG_GGUF_MOE_KERNEL.override("vec"),
            ):
                got = fused_moe_gguf(
                    x, *packed, weights, ids, quant_type, quant_type, "silu"
                )
                self.assertTrue(torch.isfinite(got).all().item())
                self.assertGreater(got.abs().max().item(), 1e-3)
                for part in (slice(0, 96), slice(tokens - 96, tokens)):
                    alone = fused_moe_gguf(
                        x[part],
                        *packed,
                        weights[part],
                        ids[part].contiguous(),
                        quant_type,
                        quant_type,
                        "silu",
                    )
                    torch.testing.assert_close(got[part], alone, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
