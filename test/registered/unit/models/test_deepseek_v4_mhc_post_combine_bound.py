"""The row bound of the fused mHC post + combine + RMSNorm kernel.

SGLANG_OPT_DSV41_MHC_POST_COMBINE_MAX_ROWS lowers the kernel's own bound: the
fused normalized rows match the unfused kernels' to one bf16 ulp only, so the
bound decides the output of a prefill chunk between the two values.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest import mock

import sglang.srt.models.deepseek_v4_mhc as mhc
from sglang.kernels.ops.layernorm.mhc_post_combine_norm_decode import MAX_ROWS
from sglang.srt.environ import envs

BOUND = envs.SGLANG_OPT_DSV41_MHC_POST_COMBINE_MAX_ROWS
HIDDEN = 5120


class TestDecodePostCombineBound(unittest.TestCase):
    def setUp(self):
        self.cfg = mhc.HcConfig(4, 20, 1e-6, 1e-6, HIDDEN, True, False)
        patches = (
            mock.patch.object(
                mhc, "get_platform", lambda: SimpleNamespace(is_blackwell=True)
            ),
            mock.patch.object(mhc, "is_batch_invariant_mode_enabled", lambda: False),
        )
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def _gate(self, rows: int) -> bool:
        return mhc._can_use_decode_post_combine(self.cfg, rows)

    def test_unset_is_the_kernels_bound(self):
        self.assertFalse(BOUND.is_set())
        self.assertEqual(mhc._decode_post_combine_max_rows(), MAX_ROWS)
        self.assertTrue(self._gate(MAX_ROWS))
        self.assertFalse(self._gate(MAX_ROWS + 1))
        self.assertFalse(self._gate(0))

    def test_minus_one_is_the_kernels_bound(self):
        with BOUND.override(-1):
            self.assertEqual(mhc._decode_post_combine_max_rows(), MAX_ROWS)
            self.assertTrue(self._gate(MAX_ROWS))
            self.assertFalse(self._gate(MAX_ROWS + 1))

    def test_a_lower_bound_keeps_larger_batches_unfused(self):
        with BOUND.override(1024):
            self.assertTrue(self._gate(1))
            self.assertTrue(self._gate(1024))
            self.assertFalse(self._gate(1025))
            self.assertFalse(self._gate(MAX_ROWS))

    def test_zero_never_takes_the_fused_kernel(self):
        with BOUND.override(0):
            self.assertFalse(self._gate(1))
            self.assertFalse(self._gate(MAX_ROWS))

    def test_a_bound_above_the_kernels_stops(self):
        with BOUND.override(MAX_ROWS + 1):
            with self.assertRaisesRegex(ValueError, "above the fused kernel"):
                self._gate(1)

    def test_the_other_conditions_still_hold(self):
        with BOUND.override(1024):
            with mock.patch.object(
                mhc, "is_batch_invariant_mode_enabled", lambda: True
            ):
                self.assertFalse(self._gate(1))
            # Neither Blackwell nor SM80/SM90 (upstream #54279 runs the kernel on
            # SM80, 4b15ab83 on SM90 too).
            with mock.patch.object(
                mhc,
                "get_platform",
                lambda: SimpleNamespace(is_blackwell=False, device_sm=89),
            ):
                self.assertFalse(self._gate(1))


if __name__ == "__main__":
    unittest.main()
