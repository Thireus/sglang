"""A sampled round of the pipeline's last stage calls two FlashInfer modules that a
greedy or a plain round never loads: the top-k select of the accept's sparse rows and
the sampling module. FlashInfer loads a module at its first call and compiles it when
it has no prebuilt copy for the card, the top-k select for more than ten minutes. That
is longer than the scheduler's watchdog allows a round, so the first request that set
a top-k ended every stage.

The last stage loads both modules when it is built. Here: the build calls the loader
with the worker's device, the loader calls FlashInfer's own load functions (which must
exist under these names) and does nothing off the card, and the functions the accept
calls are served by the modules the loader names.
"""

import contextlib
import importlib
import inspect
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.speculative import dflash_utils
from sglang.srt.speculative.dspark_components import dspark_pp_round
from sglang.srt.speculative.dspark_components.dspark_pp_round import (
    SAMPLED_ROUND_KERNELS,
    DSparkPPLastStage,
    load_sampled_round_kernels,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

try:
    import flashinfer
    import flashinfer.sampling
    import flashinfer.topk

    HAS_FLASHINFER = True
except Exception:  # an install without FlashInfer keeps the tests that need none
    HAS_FLASHINFER = False


def _patched_loaders(stack):
    """Every load function of the table replaced by a recorder; patching one that
    FlashInfer does not have raises."""
    return [
        stack.enter_context(mock.patch(f"{module_name}.{loader}"))
        for module_name, loader in SAMPLED_ROUND_KERNELS
    ]


class TestLoadSampledRoundKernels(CustomTestCase):
    @unittest.skipUnless(HAS_FLASHINFER, "needs FlashInfer")
    def test_every_module_is_loaded_once_on_a_card(self):
        with (
            mock.patch.object(
                dspark_pp_round, "is_flashinfer_available", return_value=True
            ),
            self.assertLogs(dspark_pp_round.logger, level="INFO") as logs,
        ):
            with contextlib.ExitStack() as stack:
                loaders = _patched_loaders(stack)
                load_sampled_round_kernels(torch.device("cuda", 2))
        self.assertEqual(len(loaders), len(SAMPLED_ROUND_KERNELS))
        for loader in loaders:
            loader.assert_called_once_with()
        # A line before the first load, since FlashInfer's own "Building JIT module"
        # line does not reach the engine's log, then one per module with the time
        # it took: a compile shows in the log, while it runs and after.
        self.assertEqual(len(logs.output), 1 + len(SAMPLED_ROUND_KERNELS))
        self.assertIn("compiled first", logs.output[0])
        for (module_name, loader), line in zip(SAMPLED_ROUND_KERNELS, logs.output[1:]):
            self.assertIn(f"{module_name}.{loader}() took", line)

    @unittest.skipUnless(HAS_FLASHINFER, "needs FlashInfer")
    def test_nothing_is_loaded_off_the_card(self):
        with contextlib.ExitStack() as stack:
            loaders = _patched_loaders(stack)
            with mock.patch.object(
                dspark_pp_round, "is_flashinfer_available", return_value=True
            ):
                load_sampled_round_kernels(torch.device("cpu"))
                load_sampled_round_kernels("cpu")
            with mock.patch.object(
                dspark_pp_round, "is_flashinfer_available", return_value=False
            ):
                load_sampled_round_kernels(torch.device("cuda", 0))
        for loader in loaders:
            loader.assert_not_called()

    @unittest.skipUnless(HAS_FLASHINFER, "needs FlashInfer")
    def test_a_failed_load_stops_the_launch(self):
        # A module that cannot be built must not wait for the first request.
        module_name, loader = SAMPLED_ROUND_KERNELS[0]
        with (
            mock.patch.object(
                dspark_pp_round, "is_flashinfer_available", return_value=True
            ),
            mock.patch(
                f"{module_name}.{loader}", side_effect=RuntimeError("ninja failed")
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "ninja failed"):
                load_sampled_round_kernels(torch.device("cuda", 0))


class TestLastStageBuildLoadsThem(CustomTestCase):
    def test_build_loads_the_kernels_for_the_workers_device(self):
        device = torch.device("cpu")
        worker = SimpleNamespace(
            draft_model=SimpleNamespace(config=SimpleNamespace()),
            query_token_num=1,
            _mask_token_id=0,
            device=device,
            verify_num_draft_tokens=6,
            gamma=5,
        )
        graph = SimpleNamespace(
            cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(bs=[1, 2]))
        )
        order = []
        with (
            mock.patch.object(
                dspark_pp_round,
                "install_pp_draft_embedding",
                side_effect=lambda **kwargs: order.append("embedding"),
            ),
            mock.patch.object(
                dspark_pp_round, "get_exec", return_value=SimpleNamespace(graph=graph)
            ),
            mock.patch.object(
                dspark_pp_round,
                "get_schedule",
                return_value=SimpleNamespace(max_running_requests=4),
            ),
            mock.patch.object(
                dspark_pp_round,
                "load_sampled_round_kernels",
                side_effect=lambda device: order.append(("kernels", device)),
            ),
        ):
            stage = DSparkPPLastStage.build(worker, "folder")
        self.assertIsInstance(stage, DSparkPPLastStage)
        self.assertEqual(order, ["embedding", ("kernels", device)])


@unittest.skipUnless(HAS_FLASHINFER, "needs FlashInfer")
class TestTheTableCoversTheAccept(CustomTestCase):
    """What a sampled accept calls, and the module that serves each call."""

    def _loader_of(self, function):
        # FlashInfer's public functions reach their module through one cached
        # load function of their own file.
        module_name = function.__module__
        loaders = [
            loader
            for name, loader in SAMPLED_ROUND_KERNELS
            if name == module_name and f"{loader}()" in inspect.getsource(function)
        ]
        return module_name, loaders

    def test_the_accepts_top_k_is_flashinfers(self):
        from sglang.kernels.ops.sampling import topk

        # The accept's sparse rows go through radix_topk ...
        self.assertIs(dflash_utils.radix_topk, topk.radix_topk)
        self.assertIn(
            "radix_topk(",
            inspect.getsource(dflash_utils.build_speculative_verify_target_probs),
        )
        # ... which is FlashInfer's top_k on a card, whatever backend it picks.
        self.assertIn('LazyImport("flashinfer", "top_k")', inspect.getsource(topk))
        module_name, loaders = self._loader_of(flashinfer.top_k)
        self.assertEqual(
            (module_name, loaders), ("flashinfer.topk", ["get_topk_module"])
        )

    def test_the_renormalizations_are_the_sampling_modules(self):
        from sglang.kernels.ops.sampling import renorm

        source = inspect.getsource(renorm)
        for name in ("top_k_renorm_probs", "top_p_renorm_probs"):
            self.assertIn(f'LazyImport("flashinfer.sampling", "{name}")', source)
            function = getattr(importlib.import_module("flashinfer.sampling"), name)
            module_name, loaders = self._loader_of(function)
            self.assertEqual(
                (module_name, loaders), ("flashinfer.sampling", ["get_sampling_module"])
            )


if __name__ == "__main__":
    unittest.main()
