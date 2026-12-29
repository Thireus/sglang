"""The repacks of the GGUF FP4 / FP8 bridge (layers/quantization/gguf_native_bridge.py) are exact.

The native bytes and scales made from GGUF rows, read with the meaning the native
kernels give them (E2M1 x 2^(e - 127) for MXFP4; block scale x E2M1 x row scale for
NVFP4; float8_e4m3fn x scale for FP8), equal the GGUF reference dequantiser (bit for
bit with ik_llama.cpp's CPU one) as values: the native E2M1 code 8 is -0 where ik's
table holds +0, and NVFP4_KS is one fp32 ulp apart at most (ik rounds the scale
product before the code, the native factors once). The block scales of an NVFP4_KS row
are moved by a power of two into the range Marlin's bf16 decode reads; rows that do
not fit, and rows the other native formats cannot hold, keep off the bridge. FP8
experts ask the Marlin MoE kernel for its fp32 reduce and for blocks of 32 routes at
most.
"""

import inspect
import unittest
from unittest import mock

import numpy as np
import torch

from sglang.srt.layers.moe import fused_moe_triton
from sglang.srt.layers.quantization import gguf_native_bridge as B
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kernels import ggml_quant_reference as ref

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

E2M1 = torch.tensor(
    [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
    dtype=torch.float32,
)


def fp4_values(w):
    v = torch.stack([E2M1[(w & 15).long()], E2M1[(w >> 4).long()]], -1)
    return v.reshape(w.shape[:-1] + (-1,))


def native_values(qtype, rows, k):
    r = torch.from_numpy(np.ascontiguousarray(rows))
    n = r.shape[0]
    if qtype == 39:
        w, e = B.mxfp4_to_native(r, k)
        s = torch.pow(2.0, e.double() - 127).float()
        return (fp4_values(w).reshape(n, -1, 32) * s[..., None]).reshape(n, k)
    if qtype == 168:
        w, s, rs = B.nvfp4_ks_to_native(r, k)
        v = fp4_values(w).reshape(n, -1, 16) * s[..., None]
        return (v * rs[:, None, None]).reshape(n, k)
    if qtype == 169:
        w, rs = B.f8_ks_to_native(r, k)
        return w.view(torch.float8_e4m3fn).float() * rs[:, None]
    w, s = B.f8_b128_to_native(r, k)
    v = w.view(torch.float8_e4m3fn).float().reshape(n, -1, 128) * s[..., None]
    return v.reshape(n, k)


def nvfp4_rows(scales, rng, row_scale=None):
    """NVFP4_KS rows of random codes with the UE4M3 scale bytes ``scales`` [n, 4 m]."""
    n, blocks = scales.shape[0], scales.shape[1] // 4
    if row_scale is None:
        row_scale = np.exp(rng.uniform(-9, 5, n)) * rng.choice([-1, 1], n)
    rows = np.zeros((n, 4 + 36 * blocks), np.uint8)
    rows[:, :4] = np.asarray(row_scale, "<f4").reshape(n, 1).view(np.uint8)
    b = rows[:, 4:].reshape(n, blocks, 36)
    b[:, :, :4] = scales.reshape(n, blocks, 4)
    b[:, :, 4:] = rng.integers(0, 256, (n, blocks, 32), dtype=np.uint8)
    return rows


def ue4m3(b):
    c = np.asarray(b).astype(np.int64) & 0x7F
    e, m = c >> 3, c & 7
    return np.where(e > 0, (1 + m / 8) * 2.0 ** (e - 7.0), m / 512)


def ulps(a, b):
    a, b = (np.ascontiguousarray(v, np.float32).view(np.int32) for v in (a, b))
    return np.abs(a.astype(np.int64) - b)


class TestNvfp4Scales(unittest.TestCase):
    """Marlin reads a nonzero NVFP4 block scale right from 2^-6 up (bf16 activations)."""

    def scales(self, sc, rs):
        s, moved, fits = B.nvfp4_row_scales(
            torch.from_numpy(sc), torch.from_numpy(np.asarray(rs, np.float32))
        )
        return s.numpy(), moved.numpy(), fits.numpy()

    def test_every_byte(self):
        # one byte a row: every row fits, whatever the byte
        sc = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 4, 1)
        rs = np.float32(0.3) * np.ones(256, np.float32)
        s, moved, fits = self.scales(sc, rs)
        self.assertTrue(fits.all())
        nz = (sc & 0x7F) != 0
        self.assertTrue(((s[nz] >= 256) & (s[nz] <= 480)).all())
        self.assertTrue((s[~nz] == 0).all())
        product = s.astype(np.float64) * moved[:, None]
        np.testing.assert_array_equal(product, ue4m3(sc) * rs[:, None].astype(float))

    def test_every_pair_of_smallest_and_largest(self):
        lo, hi = np.meshgrid(np.arange(1, 128), np.arange(1, 128), indexing="ij")
        keep = lo <= hi
        lo, hi = lo[keep], hi[keep]
        rng = np.random.default_rng(23)
        sc = rng.integers(lo[:, None], hi[:, None] + 1, (lo.size, 8)).astype(np.uint8)
        sc[:, 0], sc[:, 5], sc[:, 3] = lo, hi, 0
        rs = np.exp(rng.uniform(-9, 5, lo.size)).astype(np.float32)
        s, moved, fits = self.scales(sc, rs)
        span = np.floor(np.log2(ue4m3(hi))) - np.floor(np.log2(ue4m3(lo))) + 1
        np.testing.assert_array_equal(fits, span <= 15)
        self.assertGreater(int((~fits).sum()), 0)
        product = s.astype(np.float64) * moved[:, None]
        np.testing.assert_array_equal(product, ue4m3(sc) * rs[:, None].astype(float))
        used = s[fits]
        self.assertTrue((used[used > 0] >= 2.0**-6).all() and (used <= 480).all())

    def test_the_kernel_reads_them(self):
        # Marlin's bytes of the moved scales, read as its bf16 kernel reads them
        from sglang.srt.layers.quantization.marlin_utils_fp4 import (
            nvfp4_marlin_process_scales,
        )

        rng = np.random.default_rng(24)
        sc = rng.integers(0, 8, (64, 8), dtype=np.uint8)  # E4M3 subnormals and zero
        s, _, fits = self.scales(sc, np.ones(64, np.float32))
        self.assertTrue(fits.all())
        b = nvfp4_marlin_process_scales(torch.from_numpy(s)).view(torch.uint8).numpy()
        b = b.reshape(-1, 4)[:, [0, 2, 1, 3]].reshape(64, 8).astype(np.uint32)
        bf16 = (((b & 0x80) << 7) | ((b & 0x7F) << 4)) << 16
        np.testing.assert_array_equal(bf16.view(np.float32), s * 2.0**7)

    def test_rows_that_do_not_fit(self):
        rng = np.random.default_rng(25)
        k = 128
        sc = np.full((3, 8), 0x40, np.uint8)
        self.assertIsNone(B._why_not(168, torch.from_numpy(nvfp4_rows(sc, rng)), k))
        sc[1, 2], sc[1, 6] = 0x01, 0x78  # 2^-9 and 2^8: 18 powers of two
        why = B._why_not(168, torch.from_numpy(nvfp4_rows(sc, rng)), k)
        self.assertIn("1 of 3 rows", why)
        sc[1] = 0x40
        for v in (np.inf, -np.inf, np.nan):
            rows = nvfp4_rows(sc, rng, [1.0, v, 1.0])
            self.assertIn("1 of 3 rows", B._why_not(168, torch.from_numpy(rows), k))
        for v in (0.0, -0.0, 3e38):
            rows = nvfp4_rows(sc, rng, [1.0, v, 1.0])
            self.assertIsNone(B._why_not(168, torch.from_numpy(rows), k))


class TestBridgeRepacks(unittest.TestCase):
    def test_native_values_equal_the_reference(self):
        rng = np.random.default_rng(17)
        k = 1024
        for qtype in B.FP_TYPES:
            with self.subTest(qtype=qtype):
                rows = ref.random_rows(qtype, 16, k, rng)
                if qtype == 168:  # rows that fit: scales of 2^-6 .. 480, some below
                    sc = rng.integers(8, 256, (16, k // 16), dtype=np.uint8)
                    sc[8:] = rng.integers(0, 0x40, (8, k // 16), dtype=np.uint8)
                    sc[:8][(sc[:8] & 0x7F) < 8] = 0
                    rows = nvfp4_rows(sc, rng)
                elif qtype == 39:
                    b = rows.reshape(16, k // 32, 17)
                    b[..., 0] = np.clip(b[..., 0], B.MXFP4_MIN_EXPONENT, 254)
                want = ref.dequantize(qtype, rows, k)
                got = native_values(qtype, rows, k).numpy()
                if qtype == 168:
                    # ik rounds (row scale x block scale) and then x code; the native
                    # factors round once: at most one fp32 ulp apart
                    self.assertLessEqual(
                        int(ulps(got, want)[(got != 0) | (want != 0)].max()), 1
                    )
                else:
                    self.assertTrue(np.array_equal(got, want))
                self.assertIsNone(B._why_not(qtype, torch.from_numpy(rows), k))

    def test_rows_kept_off_the_bridge(self):
        rng = np.random.default_rng(18)
        k = 256
        m = ref.random_rows(39, 2, k, rng)
        m.reshape(2, k // 32, 17)[..., 0] = 120
        self.assertIsNone(B._why_not(39, torch.from_numpy(m), k))
        m[1, 17 * 3] = 255
        self.assertIn("255", B._why_not(39, torch.from_numpy(m), k))
        m[1, 17 * 3] = B.MXFP4_MIN_EXPONENT - 1
        m[1, 17 * 3 + 5] = 0x21
        self.assertIn("1 blocks", B._why_not(39, torch.from_numpy(m), k))
        # an all-zero block has exponent 0 and stays on the bridge
        m[1, 17 * 3 : 17 * 4] = 0
        self.assertIsNone(B._why_not(39, torch.from_numpy(m), k))
        for qtype, at in ((169, 0), (170, 132)):
            f = ref.random_rows(qtype, 2, k, rng)
            self.assertIsNone(B._why_not(qtype, torch.from_numpy(f), k))
            f[1, at : at + 4] = np.array([np.inf], "<f4").view(np.uint8)
            self.assertIn("not finite", B._why_not(qtype, torch.from_numpy(f), k))

    def test_switch(self):
        import os

        old = os.environ.get(B.SWITCH)
        layers = [("dense", t) for t in B.FP_TYPES] + [("moe", t) for t in B.FP_TYPES]
        auto = {("dense", 39), ("dense", 168), ("dense", 169), ("moe", 39)}
        more = {("dense", 170), ("moe", 169), ("moe", 170)}
        try:
            os.environ.pop(B.SWITCH, None)
            for value, want in (
                (None, auto),
                ("auto", auto),
                ("", auto),
                ("ALL", auto | more),
                ("none", set()),
                ("off", set()),
                ("0", set()),
            ):
                if value is not None:
                    os.environ[B.SWITCH] = value
                self.assertEqual({x for x in layers if B.serves(*x)}, want, value)
                self.assertEqual(B.enabled(), bool(want))
            os.environ[B.SWITCH] = "marlin"
            with self.assertRaisesRegex(ValueError, "one of none, auto, all"):
                B.serves("dense", 39)
        finally:
            if old is None:
                os.environ.pop(B.SWITCH, None)
            else:
                os.environ[B.SWITCH] = old


class Launched(Exception):
    """Ends a call of fused_marlin_moe at its first launch of the Marlin kernel."""


def launch(*args, moe_block_size, use_atomic_add, **kwargs):
    raise Launched(moe_block_size, use_atomic_add)


def align(topk_ids, block_size, *args, **kwargs):
    # stands in for the CUDA alignment: one block
    return tuple(torch.zeros(n, dtype=torch.int32) for n in (block_size, 1, 2))


class TestExpertReduce(unittest.TestCase):
    def test_fp8_experts_keep_the_fp32_reduce(self):
        # left out, use_atomic_add lets fused_marlin_moe pick the atomic-add reduce
        # for FP8 experts, which adds the K-split partial sums in bf16
        from sglang.srt.layers.moe.fused_moe_triton import fused_marlin_moe as marlin

        rng = np.random.default_rng(29)
        experts, hidden, inter = 2, 256, 256

        def packed(qtype, rows, k):
            r = ref.random_rows(qtype, experts * rows, k, rng)
            return torch.from_numpy(np.ascontiguousarray(r)).view(experts, rows, -1)

        def tiles(weight):
            # stands in for the CUDA repack: [E, n, k] -> [E, k / 16, 4 n]
            e, n, k = weight.shape
            return torch.zeros((e, k // 16, 4 * n), dtype=torch.int32)

        x = torch.zeros((3, hidden), dtype=torch.bfloat16)
        ids = torch.zeros((3, 1), dtype=torch.int32)
        for qtype in (169, 170):
            with (
                self.subTest(qtype=qtype),
                mock.patch(
                    "sglang.srt.layers.quantization.marlin_utils_fp8."
                    "_repack_moe_fp8_weight_for_marlin",
                    side_effect=tiles,
                ),
                mock.patch.object(
                    marlin, "fused_marlin_moe", autospec=True, return_value=x
                ) as kernel,
            ):
                w13, w2 = packed(qtype, 2 * inter, hidden), packed(qtype, hidden, inter)
                layer = B.NativeMoE(qtype, w13, w2, torch.bfloat16)
                layer.apply(x, torch.ones((3, 1)), ids)
                kernel.assert_called_once()
                self.assertIs(kernel.call_args.kwargs.get("use_atomic_add"), False)

            # the kernel's blocks of 64 routes write past its shared memory with FP8
            # weights: what the kernel is launched with at batches where
            # fused_marlin_moe picks each of its sizes on its own (8, 16, 32, 48, 64,
            # 64). The unwrapped function: the registered op has no CPU kernel.
            launches = []
            for tokens in (2, 16, 48, 80, 300, 2048):
                with (
                    mock.patch.object(
                        marlin,
                        "fused_marlin_moe",
                        inspect.unwrap(marlin.fused_marlin_moe),
                    ),
                    mock.patch.object(fused_moe_triton, "moe_align_block_size", align),
                    mock.patch.object(marlin, "_get_device_sm_count", return_value=1),
                    mock.patch.object(
                        marlin, "moe_wna16_marlin_gemm", launch, create=True
                    ),
                    self.assertRaises(Launched) as launched,
                ):
                    layer.apply(
                        x[:1].repeat(tokens, 1),
                        torch.ones((tokens, 1)),
                        ids[:1].repeat(tokens, 1),
                    )
                launches.append(launched.exception.args)
            self.assertEqual([m for m, _ in launches], [8, 16, 32, 32, 32, 32], qtype)
            self.assertEqual({atomic for _, atomic in launches}, {False}, qtype)


if __name__ == "__main__":
    unittest.main()
