# The units are from FITQ by Morrowmake (https://github.com/Morrowmake/fitq, v2.0.3,
# FORMAT.md), Apache-2.0, Copyright 2026 Morrowmake.
"""The table of FITQ 2.0's codes, on CPU: fitq_codes_check.cpp compiles the kernels' header
(sgl_kernel/quantization/fitq/fitq_codes.cuh) with the host's compiler.

* The header and model_loader/fitq_codes.py state the same constants.
* The header's decoder gives the values of FITQ's own reader for its test vector of every
  code, from the packed layout and wherever the tile is in it.
* What the kernels build on (the program's own checks): the layout has no hole, two rows 8
  apart share their constants, the largest sums are exact.
"""

import os
import shutil
import struct
import subprocess
import tempfile
import unittest

import sglang
from sglang.srt.model_loader import fitq_codes as fc
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kernels.fitq_matrix_reference import DIGESTS, digest, vector
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

INCLUDE = os.path.join(os.path.dirname(sglang.__file__), "kernels", "jit", "include")
SOURCE = os.path.join(os.path.dirname(__file__), "fitq_codes_check.cpp")
COMPILER = shutil.which("g++") or shutil.which("clang++")

# The fp32 bits of the default unit (FITQ's FORMAT.md, section 2)
UNITS = {
    "fq0p5": "3F40BFF2",
    "fq0p75": "3FA43882",
    "fq1": "3E56958A",
    "fq1p25": "3E18AD25",
    "fq1p5": "3E19EED5",
    "fq1p75": "3E24ED9B",
    "fq2": "3E004030",
    "fq2p5": "3E05617A",
    "fq3": "3E18A01C",
    "fq3p5": "3E14F4B8",
    "fq4": "3DF62ACF",
    "fq4p5": "3DFCE181",
    "fq5": "3D073D59",
    "fq5p5": "3D1DDC2B",
    "fq6": "3D116618",
}


@unittest.skipIf(COMPILER is None, "no C++ compiler")
class TestFitqCodes(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.program = os.path.join(cls.folder.name, "fitq_codes_check")
        flags = ["-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror", "-I", INCLUDE]
        subprocess.run([COMPILER, *flags, SOURCE, "-o", cls.program], check=True)

    def run_program(self, *args):
        done = subprocess.run([self.program, *args], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        return done.stdout.splitlines()

    def test_the_two_tables_are_one(self):
        lines = self.run_program()
        self.assertEqual(
            [tuple(int(m, 16) for m in line.split()) for line in lines[:2]],
            list(fc.MULTIPLIERS),
        )
        for line, code in zip(lines[2:], fc.FITQ_CODES.values(), strict=True):
            want = [
                *code[:-1],
                code.coded_words,
                code.plain_words,
                code.row_bytes(5120),
            ]
            self.assertEqual(line.split(), [str(v) for v in want])

    def test_values_of_fitq_reader(self):
        self.assertEqual(list(UNITS), [c.name for c in fc.FITQ_CODES.values()])
        for type_id, code in fc.FITQ_CODES.items():
            with self.subTest(code=code.name):
                words = [f"{w:08X}" for w in vector(code)]
                (line,) = self.run_program(str(type_id), *words)
                values = bytes(int(v) for v in line.split())
                self.assertEqual(digest(values), DIGESTS[code.name][0])

    def test_ids_and_units(self):
        for type_id, code in fc.FITQ_CODES.items():
            self.assertEqual(type_id, fc.CODE_TYPE_BASE + 4 * code.bits_per_value)
            self.assertEqual(fc.FITQ_CODE_IDS[code.name], type_id)
            unit = struct.pack(">f", code.default_unit).hex().upper()
            self.assertEqual(unit, UNITS[code.name])


if __name__ == "__main__":
    unittest.main()
