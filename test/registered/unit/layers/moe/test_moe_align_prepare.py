"""CPU check of ``moe_align_prepare``: the modules it loads before serving are the ones
``moe_align_block_size`` then asks for, by the same spelling of the call (``cache_once``
keys on the arguments as given), so the first forward loads nothing."""

import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

BUCKETS, BLOCK = 5, 4


def _own_copy():
    """The op's module with empty module caches; its entry stays a Python function here
    (the registered op runs on CUDA only)."""
    spec = importlib.util.find_spec("sglang.kernels.ops.moe.moe_align")
    module = importlib.util.module_from_spec(spec)
    with patch(
        "sglang.srt.utils.custom_op.register_custom_op",
        lambda **_: lambda fn: fn,
    ):
        spec.loader.exec_module(module)
    return module


def _outputs():
    return (
        torch.empty(32, dtype=torch.int32),
        torch.empty(8, dtype=torch.int32),
        torch.empty(1, dtype=torch.int32),
    )


class TestMoeAlignPrepare(CustomTestCase):
    def _loads(self, cta_threads):
        """The loads of a preparation, and those after an alignment by each kernel."""
        op, loads = _own_copy(), []

        def load_jit(name, *args, **kwargs):
            loads.append((name, args))
            return SimpleNamespace(moe_align_block_size=lambda *args: None)

        ids = torch.zeros((4, 2), dtype=torch.int32)
        with (
            patch.object(op, "load_jit", load_jit),
            patch.object(
                op, "select_single_cta_threads", lambda *args, **kwargs: cta_threads
            ),
        ):
            op.moe_align_prepare(torch.int32, BUCKETS, pad_expert_ids=True)
            prepared = list(loads)
            op.moe_align_block_size(
                ids, BUCKETS, BLOCK, *_outputs(), None, pad_expert_ids=True
            )
            if cta_threads is not None:
                op.moe_align_single_cta(
                    ids, BUCKETS, BLOCK, *_outputs(), False, pad_expert_ids=True
                )
        return prepared, loads

    def test_a_forward_after_prepare_loads_no_module(self):
        for cta_threads, modules in ((None, 1), (64, 2)):
            with self.subTest(cta_threads=cta_threads):
                prepared, loads = self._loads(cta_threads)
                self.assertEqual(len(prepared), modules)
                self.assertEqual(loads, prepared, "the forward loaded a module")


if __name__ == "__main__":
    unittest.main()
