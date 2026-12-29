"""The prism.hadamard rotation on the GPU: the CUDA kernel path gives ik_llama.cpp's
transform bit for bit (the numpy port of its fast_ht), forward and inverse, for
every block size the kernel takes; the layer paths (GGUFLinearMethod.apply and
GGUFEmbeddingMethod.embedding) on a rotated Q8_0 weight and table."""

import unittest

import numpy as np
import torch
from torch import nn

from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization import gguf as gguf_layer
from sglang.srt.layers.quantization import gguf_hadamard as R
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels import ggml_quant_reference as ref
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="nightly", runner_config="1-gpu-small")

Q8_0 = 8


def q8_0_rows(x):
    """Q8_0 rows of fp32 values (ggml's quantize_row_q8_0_ref)."""
    x = np.asarray(x, np.float32).reshape(x.shape[0], -1, 32)
    amax = np.max(np.abs(x), axis=-1, keepdims=True)
    d = amax / 127.0
    q = np.where(d > 0, np.round(x / np.where(d > 0, d, 1)), 0).astype(np.int8)
    blocks = np.concatenate(
        [
            d.astype(np.float16).view(np.uint8).reshape(x.shape[0], -1, 2),
            q.view(np.uint8),
        ],
        axis=-1,
    )
    return blocks.reshape(x.shape[0], -1)


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA GPU")
class TestBlockHadamardKernel(CustomTestCase):
    def test_kernel_equals_ik_transform(self):
        rng = np.random.default_rng(3)
        b = R.KERNEL_MIN_BLOCK
        while b <= R.KERNEL_MAX_BLOCK:
            rows = max(1, (1 << 16) // b)
            x = (rng.standard_normal((rows, 2 * b)) * 5).astype(np.float32)
            got = R.block_hadamard(torch.from_numpy(x).cuda(), b).cpu().numpy()
            want = R.block_hadamard_reference(x, b)
            self.assertTrue(
                np.array_equal(got.view(np.uint32), want.view(np.uint32)), b
            )
            b <<= 1

    def test_empty_batch(self):
        rot = R.HadamardRotation(128, torch.ones(256, device="cuda"))
        self.assertEqual(
            rot.rotate_input(torch.empty(0, 256, device="cuda")).shape, (0, 256)
        )

    def test_rotation_on_the_gpu(self):
        rng = np.random.default_rng(4)
        for b in (2, 4, 128, 2048):
            w = 4096
            s = rng.choice([-1.0, 1.0], size=w).astype(np.float32)
            rot = R.HadamardRotation(b, torch.from_numpy(s).cuda())
            x = rng.standard_normal((9, w)).astype(np.float32)
            fwd = rot.rotate_input(torch.from_numpy(x).cuda()).cpu().numpy()
            self.assertTrue(
                np.array_equal(fwd, R.block_hadamard_reference(x * s, b)), b
            )
            inv = rot.unrotate_rows(torch.from_numpy(x).cuda()).cpu().numpy()
            self.assertTrue(
                np.array_equal(inv, R.block_hadamard_reference(x, b) * s), b
            )
            xb = torch.from_numpy(x).cuda().bfloat16()
            fb = rot.rotate_input(xb)
            want = torch.from_numpy(
                R.block_hadamard_reference(xb.float().cpu().numpy() * s, b)
            ).bfloat16()
            self.assertEqual(fb.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(fb.cpu(), want), b)

    @torch.inference_mode()
    def test_rotated_q8_0_layer_and_table(self):
        rng = np.random.default_rng(5)
        n, k, b = 64, 1024, 128
        s = rng.choice([-1.0, 1.0], size=k).astype(np.float32)
        w = rng.standard_normal((n, k)).astype(np.float32) * 0.05
        rows = q8_0_rows(R.block_hadamard_reference(w * s, b))
        w_file = ref.dequantize(Q8_0, rows, k).astype(np.float64)
        layer = ReplicatedLinear(
            k,
            n,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=gguf_layer.GGUFConfig(),
        ).cuda()
        layer.weight_loader(layer.qweight_type, torch.tensor(Q8_0))
        layer.weight_loader(layer.qweight, torch.from_numpy(rows))
        layer.quant_method.process_weights_after_loading(layer)
        x = rng.standard_normal((7, k)).astype(np.float32)
        xb = torch.from_numpy(x).cuda().bfloat16()
        plain, _ = layer(xb)
        layer.gguf_hadamard = R.HadamardRotation(b, torch.from_numpy(s).cuda())
        y, _ = layer(xb)
        # what the rotation hands the product, then the file's weights
        xr = R.block_hadamard_reference(xb.float().cpu().numpy() * s, b)
        xr = torch.from_numpy(xr).bfloat16().double().numpy()
        want = xr @ w_file.T
        err = np.max(np.abs(y.double().cpu().numpy() - want)) / np.max(np.abs(want))
        self.assertLess(err, 2e-2)
        bad = np.max(np.abs(plain.double().cpu().numpy() - want)) / np.max(np.abs(want))
        self.assertGreater(bad, 0.3)

        table = rng.standard_normal((40, k)).astype(np.float32)
        trows = q8_0_rows(R.block_hadamard_reference(table * s, b))
        emb = nn.Module()
        emb.qweight = nn.Parameter(torch.from_numpy(trows).cuda(), requires_grad=False)
        emb.qweight.tensor_shape = (40, k)
        emb.qweight_type = nn.Parameter(
            torch.zeros(1, dtype=torch.uint8), requires_grad=False
        )
        emb.qweight_type.weight_type = Q8_0
        emb.gguf_hadamard = R.HadamardRotation(b, torch.from_numpy(s).cuda())
        method = gguf_layer.GGUFEmbeddingMethod(gguf_layer.GGUFConfig())
        method.params_dtype = torch.float32
        ids = torch.tensor([1, 39, 1, 7], device="cuda")
        got = method.embedding(emb, ids).cpu().numpy()
        # the rotation of the rows the fork's own dequantiser gives
        own = R.lookup_rows_f32(ids, emb.qweight, Q8_0, k).cpu().numpy()
        want = R.block_hadamard_reference(own, b) * s
        self.assertTrue(np.array_equal(got, want))
        self.assertLess(np.max(np.abs(got - table[[1, 39, 1, 7]])), 0.05)


if __name__ == "__main__":
    unittest.main()
