"""The relayed DSpark launch's init collectives.

Under SGLANG_ENABLE_PP_SPEC only the last stage builds a DSparkWorkerV2, whose
``__init__`` broadcasts the draft's weight-update restriction over the PP group.
Every other stage must take part before the KV pool sizing's all-reduce over the
world group. Three CPU processes on gloo play the three stages.
"""

import multiprocessing
import os
import tempfile
import unittest
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.distributed as dist

from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.environ import envs
from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.speculative.dspark_components import dspark_pp_launch as launch
from sglang.srt.speculative.dspark_components import dspark_worker_v2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

_STAGES = 3
_RESTRICTION = "the draft keeps a derived weight cache"


class _PPGroup:
    """The PP group coordinator: upstream's broadcast_object over a gloo group."""

    broadcast_object = GroupCoordinator.broadcast_object
    mq_broadcaster = None

    def __init__(self, cpu_group, rank: int) -> None:
        self.cpu_group = cpu_group
        self.ranks = list(range(_STAGES))
        self.world_size = _STAGES
        self.rank_in_group = rank
        self.is_last_rank = rank == _STAGES - 1


def _stage(rank: int, store: str, join: bool, timeout_s: int, out) -> None:
    """One stage, from the end of its target load to the first pool-sizing collective."""
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    timeout = timedelta(seconds=timeout_s)
    result = None
    try:
        dist.init_process_group(
            "gloo",
            init_method=f"file://{store}",
            rank=rank,
            world_size=_STAGES,
            timeout=timeout,
        )
        world = dist.new_group(list(range(_STAGES)), backend="gloo", timeout=timeout)
        pp = dist.new_group(list(range(_STAGES)), backend="gloo", timeout=timeout)
        parallel = SimpleNamespace(pp_group=_PPGroup(pp, rank), pp_size=_STAGES)
        target = SimpleNamespace(model_runner=SimpleNamespace(model=torch.nn.Module()))
        error = None
        with patch.object(dspark_worker_v2, "get_parallel", return_value=parallel):
            if rank == _STAGES - 1:
                draft = torch.nn.Module()
                draft.head = torch.nn.Module()
                draft.head._derived_weight_cache_error = _RESTRICTION
                worker = SimpleNamespace(
                    _hosts_draft=True,
                    draft_model=draft,
                    model_runner=target.model_runner,
                )
                # The end of the last stage's DSparkWorkerV2.__init__.
                dspark_worker_v2.DSparkWorkerV2._publish_draft_weight_update_restriction(
                    worker
                )
                error = worker._draft_weight_update_error
            elif join:
                error = launch.join_draft_weight_update_restriction(target)
        # KVCacheConfigurator._profile_available_bytes: free memory, MIN over the world.
        free = torch.tensor(float(10 + rank))
        dist.all_reduce(free, op=dist.ReduceOp.MIN, group=world)
        result = (
            rank,
            "ok",
            error,
            getattr(target.model_runner.model, "_derived_weight_cache_error", None),
            free.item(),
        )
    except Exception as exc:  # a gloo timeout: the stages waited on each other
        result = (rank, "timeout", type(exc).__name__, None, None)
    out.put(result)
    out.close()
    out.join_thread()
    os._exit(0)


def _run_stages(join: bool, timeout_s: int) -> dict:
    ctx = multiprocessing.get_context("spawn")
    out = ctx.Queue()
    with tempfile.TemporaryDirectory() as tmp:
        store = os.path.join(tmp, "store")
        procs = [
            ctx.Process(target=_stage, args=(rank, store, join, timeout_s, out))
            for rank in range(_STAGES)
        ]
        for proc in procs:
            proc.start()
        results = {}
        try:
            for _ in procs:
                rank, *rest = out.get(timeout=timeout_s + 240)
                results[rank] = tuple(rest)
        finally:
            for proc in procs:
                proc.join(timeout=30)
                if proc.is_alive():
                    proc.kill()
    return results


class TestStagesMeetBeforeThePools(CustomTestCase):
    def test_every_stage_enters_the_broadcast_then_sizes_the_pools(self):
        results = _run_stages(join=True, timeout_s=60)
        self.assertEqual(sorted(results), list(range(_STAGES)))
        for rank, (state, error, published, free) in results.items():
            with self.subTest(rank=rank):
                self.assertEqual(state, "ok")
                self.assertEqual(error, _RESTRICTION)
                self.assertEqual(published, _RESTRICTION)
                self.assertEqual(free, 10.0)

    def test_without_the_non_last_stages_every_stage_waits(self):
        # The order of the build 46f01700: the last stage alone in the broadcast,
        # the others in the pool sizing's all-reduce. Gloo gives up after 5 s here
        # (120 min in the engine).
        results = _run_stages(join=False, timeout_s=5)
        self.assertEqual(sorted(results), list(range(_STAGES)))
        for rank, (state, *_rest) in results.items():
            with self.subTest(rank=rank):
                self.assertEqual(state, "timeout")


class TestSchedulerBranch(CustomTestCase):
    def setUp(self):
        scope = envs.SGLANG_ENABLE_PP_SPEC.override(True)
        scope.__enter__()
        self.addCleanup(scope.__exit__, None, None, None)

    def _scheduler(self, *, dspark: bool):
        spec = MagicMock()
        spec.is_none.return_value = False
        spec.is_dspark.return_value = dspark
        spec.is_ngram.return_value = False
        spec.create_worker.return_value = lambda **kwargs: SimpleNamespace(**kwargs)
        return SimpleNamespace(
            spec_algorithm=spec,
            tp_worker=object(),
            server_args=None,
            nccl_port=0,
        )

    def _init(self, scheduler, pp_rank: int, join: MagicMock):
        parallel = SimpleNamespace(pp_size=_STAGES, pp_rank=pp_rank)
        with (
            patch.object(scheduler_module, "get_parallel", return_value=parallel),
            patch.object(
                scheduler_module, "get_device", return_value=SimpleNamespace(gpu_id=0)
            ),
            patch.object(launch, "join_draft_weight_update_restriction", join),
        ):
            Scheduler.maybe_init_draft_worker(scheduler)

    def test_a_non_last_stage_joins_and_builds_no_worker(self):
        for pp_rank in range(_STAGES - 1):
            with self.subTest(pp_rank=pp_rank):
                scheduler, join = self._scheduler(dspark=True), MagicMock()
                self._init(scheduler, pp_rank, join)
                join.assert_called_once_with(scheduler.tp_worker)
                self.assertIsNone(scheduler.draft_worker)

    def test_the_last_stage_builds_the_worker_itself(self):
        scheduler, join = self._scheduler(dspark=True), MagicMock()
        self._init(scheduler, _STAGES - 1, join)
        join.assert_not_called()
        self.assertIs(scheduler.draft_worker.target_worker, scheduler.tp_worker)

    def test_other_algorithms_keep_their_branch(self):
        scheduler, join = self._scheduler(dspark=False), MagicMock()
        self._init(scheduler, 0, join)
        join.assert_not_called()
        self.assertIsNone(scheduler.draft_worker)


if __name__ == "__main__":
    unittest.main()
