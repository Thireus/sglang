"""The DSpark draft's MXFP8 lm_head: which FlashInfer GEMM serves it on which device.

SM100 / SM103 / SM107 call mm_mxfp8's CuTe DSL backend. SM12x has none: the head runs
b12x with its slot refill fenced there, the tuner left out. A device with neither keeps
the lm_head's own dtype. The deterministic mode keeps the batch-invariant kernels."""

import sys
import types
import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.layers.quantization import batch_invariant_quant, fp8_utils
from sglang.srt.models import dspark
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

N, K, M = 256, 128, 5


class _FakeMmMxfp8(MagicMock):
    """mm_mxfp8 with FlashInfer 0.7.7's capability lists; returns bf16 zeros."""

    def is_backend_supported(self, backend, cc=None):
        return cc in {
            "cute-dsl": (100, 103, 107),
            "b12x": (120, 121),
            "cutlass": (100, 103, 107, 110, 120, 121),
        }.get(backend, ())


def _fake_flashinfer():
    module = types.ModuleType("flashinfer")

    def quantize(x, is_sf_swizzled_layout, batch_invariant=False):
        rows, k = x.shape
        scales = torch.zeros(rows * (k // 32), dtype=torch.uint8)
        return torch.zeros((rows, k), dtype=torch.float8_e4m3fn), scales

    module.mxfp8_quantize = MagicMock(side_effect=quantize)
    module.block_scale_interleave = lambda s: s.reshape(-1)
    module.mm_mxfp8 = _FakeMmMxfp8(
        side_effect=lambda a, b, *_, **__: torch.zeros(
            (a.shape[0], b.shape[1]), dtype=torch.bfloat16
        )
    )
    return module


class TestMxfp8SmallMBackend(CustomTestCase):
    def _backend(self, sm, k=K, *, b12x=True, blackwell=True):
        with (
            patch.object(
                fp8_utils,
                "get_platform",
                return_value=types.SimpleNamespace(is_blackwell=blackwell),
            ),
            patch.object(fp8_utils, "is_flashinfer_available", return_value=True),
            patch.object(fp8_utils, "get_device_sm", return_value=sm),
            patch.object(
                fp8_utils, "_raw_flashinfer_mm_mxfp8", _FakeMmMxfp8(), create=True
            ),
            patch.object(fp8_utils, "_flashinfer_b12x_mxfp8_usable", return_value=b12x),
        ):
            return fp8_utils.mxfp8_small_m_backend(k)

    def test_backend_follows_the_capability(self):
        for sm in (100, 103, 107):
            self.assertEqual(self._backend(sm, b12x=False), "cute-dsl")
        for sm in (120, 121):
            self.assertEqual(self._backend(sm), "b12x")

    def test_no_fast_gemm(self):
        self.assertIsNone(self._backend(120, b12x=False))
        self.assertIsNone(self._backend(120, 160))
        self.assertIsNone(self._backend(110, b12x=False))
        self.assertIsNone(self._backend(90, blackwell=False))


class TestDsparkMxfp8LmHead(CustomTestCase):
    def setUp(self):
        self.lm_head = torch.nn.Linear(K, N, bias=False, dtype=torch.bfloat16)
        self.lm_head.requires_grad_(False)
        self.linear = MagicMock(
            side_effect=lambda x, w, sf, **kw: x.new_zeros((x.shape[0], w.shape[0]))
        )

    def _run(self, backend, *, dtype=torch.bfloat16, batch_invariant=False):
        flashinfer = _fake_flashinfer()
        with (
            patch.dict(sys.modules, {"flashinfer": flashinfer}),
            patch.object(
                batch_invariant_quant,
                "use_flashinfer_bi_quantizers",
                return_value=batch_invariant,
            ),
            patch.object(fp8_utils, "flashinfer_mxfp8_blockscaled_linear", self.linear),
        ):
            hidden = torch.zeros((M, K), dtype=dtype)
            out = dspark._mxfp8_lm_head_matmul(hidden, self.lm_head, backend)
        self.assertEqual(out.shape, (M, N))
        self.assertEqual(out.dtype, dtype)
        return flashinfer

    def test_cute_dsl_calls_mm_mxfp8(self):
        mm = self._run("cute-dsl").mm_mxfp8
        self.assertEqual(mm.call_count, 1)
        self.assertEqual(
            mm.call_args.kwargs, {"backend": "cute-dsl", "batch_invariant": False}
        )
        self.linear.assert_not_called()

    def test_b12x_runs_the_block_fp8_linear_without_the_tuner(self):
        mm = self._run("b12x").mm_mxfp8
        mm.assert_not_called()
        self.assertEqual(self.linear.call_count, 1)
        self.assertEqual(
            self.linear.call_args.kwargs, {"backend": "b12x", "pin_tactic": True}
        )
        x, w, sf = self.linear.call_args.args
        self.assertEqual(x.dtype, torch.bfloat16)
        _, packed, scales = dspark._mxfp8_weight_cache[self.lm_head]
        self.assertIs(w, packed)
        self.assertIs(sf, scales)

    def test_batch_invariant_mode_keeps_flashinfers_auto_backend(self):
        for backend in ("cute-dsl", "b12x"):
            with self.subTest(backend=backend):
                mm = self._run(backend, batch_invariant=True).mm_mxfp8
                self.assertEqual(
                    mm.call_args.kwargs, {"backend": "auto", "batch_invariant": True}
                )
                self.linear.assert_not_called()

    def test_logits_come_back_in_the_hidden_dtype(self):
        for backend in ("cute-dsl", "b12x"):
            for dtype in (torch.float32, torch.float16):
                with self.subTest(backend=backend, dtype=dtype):
                    self._run(backend, dtype=dtype)

    def test_weight_is_quantized_once(self):
        first = self._run("b12x").mxfp8_quantize
        self.assertEqual(first.call_count, 1)
        self.assertFalse(first.call_args.kwargs["is_sf_swizzled_layout"])
        self._run("b12x").mxfp8_quantize.assert_not_called()


class _CudaHidden(torch.Tensor):
    """A CPU tensor that says it is on a GPU, to reach the MXFP8 branch."""

    is_cuda = True


class TestProjectThroughLmHead(CustomTestCase):
    def _project(self, option, backend):
        dspark._mxfp8_lm_head_backend.cache_clear()
        self.addCleanup(dspark._mxfp8_lm_head_backend.cache_clear)
        lm_head = types.SimpleNamespace(
            weight=torch.ones((N, K), dtype=torch.bfloat16), quant_method=None
        )
        hidden = torch.ones((M, K), dtype=torch.bfloat16).as_subclass(_CudaHidden)
        spec = types.SimpleNamespace(speculative_dspark_lm_head_dtype=option)
        with (
            patch.object(
                dspark, "should_apply_lm_head_quant_method", return_value=False
            ),
            patch.object(dspark, "sm12x_bf16_lm_head_applies", return_value=False),
            patch.object(dspark, "get_spec", return_value=spec),
            patch.object(
                fp8_utils, "mxfp8_small_m_backend", return_value=backend
            ) as choose,
            patch.object(dspark, "_mxfp8_lm_head_matmul") as mxfp8,
        ):
            out = [dspark.project_through_lm_head(hidden, lm_head) for _ in range(2)]
        return out[-1], choose, mxfp8

    def test_option_off_never_asks_for_a_backend(self):
        out, choose, mxfp8 = self._project(None, "b12x")
        choose.assert_not_called()
        mxfp8.assert_not_called()
        self.assertTrue((out == K).all())

    def test_backend_goes_to_the_mxfp8_matmul(self):
        _, choose, mxfp8 = self._project("mxfp8", "b12x")
        choose.assert_called_once_with(K)
        self.assertEqual(mxfp8.call_count, 2)
        self.assertEqual(mxfp8.call_args.args[2], "b12x")

    def test_no_backend_keeps_the_dtype_and_warns_once(self):
        with self.assertLogs(dspark.logger, "WARNING") as logs:
            out, _, mxfp8 = self._project("mxfp8", None)
        self.assertEqual(len(logs.records), 1)
        mxfp8.assert_not_called()
        self.assertTrue((out == K).all())


if __name__ == "__main__":
    unittest.main()
