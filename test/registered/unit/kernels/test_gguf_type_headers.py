"""The sources of the GGUF kernels whose types have headers of their own.

* A type takes its headers by one rule: it is a computed-value type (IQ5_K, IQ6_K,
  IQ5_KS), or it has a family, or it takes the kernel's source alone.
* An even-row type (IQ3_KS_R16) compiles the host entries of the vector kernels with
  ``max`` replaced. Every header such an entry includes must be read before that, or a
  ``max(a, b)`` in the header would be replaced too.
* mmq_r16.cuh gives IQ3_KS_R16 a staged tile of its own, whose sizes must stay the
  general ones of mmq_staged.cuh.

No GPU and no compiler: the sources are read as text.
"""

import re
import unittest

from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH
from sglang.kernels.ops.moe import gguf_type_headers as headers
from sglang.kernels.ops.moe.gguf_value_cubic import (
    GGUF_VALUE_CUBIC_TYPES,
    gguf_mmq_sources,
    gguf_vec_sources,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

CSRC = KERNEL_PATH / "csrc"
MMA = KERNEL_PATH / "include" / "sgl_kernel" / "quantization" / "gguf_mma"
INCLUDE = re.compile(r'^#include ([<"])([^>"]+)[>"]', re.M)
VEC, ROWS = "moe/gguf_moe_vec.cuh", "gemm/gguf_vec_rows.cuh"


def included(path, text=None):
    """Every header `text` (default: the file) reads, through the files of csrc."""
    names = set()
    for mark, name in INCLUDE.findall(path.read_text() if text is None else text):
        names.add(name)
        if mark == '"':
            names |= included(path.parent / name)
    return names


class TestGGUFTypeHeaders(CustomTestCase):
    def test_one_rule_a_type(self):
        families = headers.GGUF_TYPE_FAMILIES
        self.assertFalse(GGUF_VALUE_CUBIC_TYPES & set(families))
        self.assertLessEqual(headers.GGUF_EVEN_ROW_TYPES, set(families))
        for qtype in GGUF_VALUE_CUBIC_TYPES:
            for table, sources, source in (
                ("vec", gguf_vec_sources, VEC),
                ("vec_rows", gguf_vec_sources, ROWS),
                ("mmq", gguf_mmq_sources, "moe/gguf_moe_mmq.cuh"),
            ):
                self.assertEqual(
                    headers.gguf_kernel_sources(table, qtype, source),
                    sources(qtype, source),
                )
        self.assertEqual(headers.gguf_kernel_sources("vec", 8, VEC), [VEC])
        for qtype, family in families.items():
            for table in ("vec", "vec_rows", "mmq"):
                entry, header = headers.gguf_kernel_sources(table, qtype, VEC)
                even = qtype in headers.GGUF_EVEN_ROW_TYPES
                self.assertEqual(entry.endswith("_even.cuh"), even)
                self.assertIn(f"_{family}.cuh", header)
                for path in (entry, header):
                    self.assertTrue((CSRC / path).resolve().is_file(), path)

    def test_even_entries_read_no_header_under_the_macro(self):
        for source, wrapper in headers._EVEN_ROW_SOURCES.items():
            before, macro, after = (
                (CSRC / wrapper).read_text().partition("\n#define max(...)")
            )
            self.assertTrue(macro, wrapper)
            name = source.rsplit("/", 1)[1]
            self.assertEqual(INCLUDE.findall(after), [('"', name)])
            late = included(CSRC / source) - included(CSRC / wrapper, before)
            # headers of csrc hold host entries, which are what the macro is for
            self.assertEqual({h for h in late if not h.startswith("gguf_")}, set())

    def test_r16_stage_has_the_general_sizes(self):
        sizes = []
        for file, start in (
            ("mmq_staged.cuh", "template <int kType>\nstruct MmqStage {"),
            ("mmq_r16.cuh", "struct MmqStage<GGML_TYPE_IQ3_KS_R16_ID> {"),
        ):
            text = (MMA / file).read_text()
            self.assertEqual(text.count(start), 1, file)
            body = text.split(start)[1].split("\n};")[0].replace("kStVecBytes", "16")
            body = body.replace("kVecBytes", "16")
            found = dict(re.findall(r"static constexpr int (\w+) =([^;]*);", body))
            found.pop("16", None)
            found["stride"] = re.search(r"int stride\([^{]*\{([^}]*)\}", body).group(1)
            sizes.append({k: "".join(v.split()) for k, v in found.items()})
        general, r16 = sizes
        self.assertEqual(
            set(general),
            {"kMinStride", "kRowVecs", "kVecs", "kStageWords", "kHdrWords", "stride"},
        )
        self.assertEqual(general, r16)
        value = (MMA / "mmq_staged.cuh").read_text()
        self.assertEqual(re.findall(r"int kStVecBytes = (\d+);", value), ["16"])


if __name__ == "__main__":
    unittest.main()
