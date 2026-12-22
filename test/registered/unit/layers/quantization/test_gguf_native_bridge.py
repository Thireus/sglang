"""The repacks of the GGUF FP4 / FP8 bridge (layers/quantization/gguf_native_bridge.py) are exact.

The native bytes and scales made from GGUF rows, read with the meaning the native
kernels give them (E2M1 x 2^(e - 127) for MXFP4; E4M3 block scale x E2M1 x row
scale for NVFP4; float8_e4m3fn x scale for FP8), equal the GGUF reference
dequantiser (bit for bit with ik_llama.cpp's CPU one) as values: the native E2M1
code 8 is -0 where ik's table holds +0, and NVFP4_KS is one fp32 ulp apart at most
(ik rounds the scale product before the code, the native factors once). Rows the native formats cannot hold
(E8M0 255, UE4M3 bytes with bit 7 set) are kept off the bridge.
"""

import unittest

import numpy as np
import torch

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
        v = (
            fp4_values(w).reshape(n, -1, 16)
            * s.view(torch.float8_e4m3fn).float()[..., None]
        )
        return (v * rs[:, None, None]).reshape(n, k)
    if qtype == 169:
        w, rs = B.f8_ks_to_native(r, k)
        return w.view(torch.float8_e4m3fn).float() * rs[:, None]
    w, s = B.f8_b128_to_native(r, k)
    v = w.view(torch.float8_e4m3fn).float().reshape(n, -1, 128) * s[..., None]
    return v.reshape(n, k)


class TestBridgeRepacks(unittest.TestCase):
    def test_native_values_equal_the_reference(self):
        rng = np.random.default_rng(17)
        k = 1024
        for qtype in B.FP_TYPES:
            with self.subTest(qtype=qtype):
                rows = ref.random_rows(qtype, 16, k, rng)
                if qtype == 168:  # the rows the bridge takes: E4M3-readable scales
                    b = rows[:, 4:].reshape(16, k // 64, 36).copy()
                    sc = b[..., :4]
                    sc &= 0x7F
                    sc[sc == 0x7F] = 0x7E
                    rows[:, 4:] = b.reshape(16, -1)
                want = ref.dequantize(qtype, rows, k)
                got = native_values(qtype, rows, k).numpy()
                if qtype == 168:
                    # ik rounds (row scale x block scale) and then x code; the native
                    # factors round once: at most one fp32 ulp apart
                    ulp = np.abs(
                        got.view(np.int32).astype(np.int64) - want.view(np.int32)
                    )
                    self.assertLessEqual(int(ulp[(got != 0) | (want != 0)].max()), 1)
                else:
                    self.assertTrue(np.array_equal(got, want))
                self.assertIsNone(B._why_not(qtype, torch.from_numpy(rows), k))

    def test_rows_kept_off_the_bridge(self):
        rng = np.random.default_rng(18)
        k = 256
        m = ref.random_rows(39, 2, k, rng)
        m[1, 17 * 3] = 255
        self.assertIn("255", B._why_not(39, torch.from_numpy(m), k))
        s = ref.random_rows(168, 2, k, rng)
        s[0, 4] = 0x85
        self.assertIn("bit 7", B._why_not(168, torch.from_numpy(s), k))

    def test_switch(self):
        import os

        old = os.environ.get(B.SWITCH)
        try:
            os.environ[B.SWITCH] = "none"
            self.assertFalse(B.enabled())
            os.environ[B.SWITCH] = "auto"
            self.assertTrue(B.enabled())
        finally:
            if old is None:
                os.environ.pop(B.SWITCH, None)
            else:
                os.environ[B.SWITCH] = old


if __name__ == "__main__":
    unittest.main()
