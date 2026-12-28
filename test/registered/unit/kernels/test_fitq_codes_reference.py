# The test vectors are from FITQ by Morrowmake (https://github.com/Morrowmake/fitq, v2.0.3,
# check_spec_20.py), Apache-2.0, Copyright 2026 Morrowmake.
"""The torch reference of FITQ 2.0's codes (sglang/test/kernels/fitq_codes_reference.py),
which the kernels' tests expect the bits of: the values of FITQ's own reader for its test
vector of every code, and the packed layout read back."""

import hashlib
import unittest

import torch

from sglang.srt.model_loader.fitq_codes import FITQ_CODES
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kernels import fitq_codes_reference as ref
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# sha256 of the 15 x 256 values, one byte each, that reader2/fitq_codec.py gives
VALUES = "bc0d6161669bae39d064c25dec77a12dd857fa79594cb42fb7a8ee0f2cfacd47"


def vector(code):
    """FITQ's test vector of a whole tile of the code: its words."""
    names = [f"fitq20-golden:{code.name}:256:{i}" for i in range(code.words)]
    digests = [hashlib.sha256(name.encode()).digest() for name in names]
    return torch.tensor([int.from_bytes(d[:4], "little") for d in digests])


class TestFitqCodesReference(CustomTestCase):
    def test_values_of_fitq_reader(self):
        digest = hashlib.sha256()
        for code in FITQ_CODES.values():
            digest.update(ref.tile_values(vector(code), code).numpy().tobytes())
        self.assertEqual(digest.hexdigest(), VALUES)

    def test_packed_layout(self):
        """Word w of tile t of a step of 256 columns is where fitq_codes.cuh says."""
        gen = torch.Generator().manual_seed(1)
        for type_id, code in FITQ_CODES.items():
            m = ref.random_matrix(type_id, 128, 512, gen)
            packed = m.pack()
            self.assertEqual(packed.shape, (128, code.row_bytes(512)))
            words = packed.flatten()[: 128 * 512 * code.words // 64].view(torch.int32)
            words = words.view(8, 2, 16 * code.words).long() & 0xFFFFFFFF
            for w in range(code.words):
                stride = 4 if w < code.words // 4 * 4 else 2
                at = 64 * (w // 4) + w % 4 + stride * torch.arange(16)
                got = words[..., at].flatten(1)
                self.assertTrue(torch.equal(got, m.words[..., w]), (code.name, w))


if __name__ == "__main__":
    unittest.main()
