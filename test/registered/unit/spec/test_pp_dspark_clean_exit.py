"""The pipeline loop's clean exit (a shutdown request) between DSpark's verify rounds, on
the toy ring of pp_dspark_toy_ring.py, with the hand-off switches off and on: every stage
leaves its loop, no message stays unread and no send unwaited."""

import itertools
import unittest
from types import SimpleNamespace
from unittest import mock

from pp_dspark_toy_ring import PP, ToyRing, ToyStage
from test_pp_dspark_split_round import _requests
from test_pp_host_accept import _module_facts
from test_pp_send_behind_launch import run_ring

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=45, suite="base-a-test-cpu")


class TestCleanExit(CustomTestCase):
    def _exit_at(self, iteration, *, behind, host, num, lags=None):
        """Every stage reads the shutdown request in the same round. Returns the ring
        and, per stage, whether it left the loop by itself."""
        real_ingest = ToyStage.ingest_requests
        real_loop = ToyStage.event_loop_pp
        left = [False] * PP

        def ingest(stage, stop_at_pause=False):
            if stage.iterations >= iteration:
                stage.gracefully_exit = True
            return real_ingest(stage, stop_at_pause)

        def loop(stage):
            stage.grammar_manager = SimpleNamespace(pp_sync_send_window=None)
            stage.tree_cache = None
            stage.world_group = SimpleNamespace(cpu_group=None)
            stage.device_module.synchronize = lambda: None
            stage.dp_attn_adapter = SimpleNamespace(shutdown_vote_pending=lambda: False)
            real_loop(stage)
            left[stage.rank] = True

        with (
            envs.SGLANG_PP_DSPARK_HOST_ACCEPT.override(host),
            _module_facts(),
            mock.patch.object(ToyStage, "event_loop_pp", loop),
            mock.patch.object(ToyStage, "ingest_requests", ingest),
            # The requests do not end: the exit does.
            mock.patch.object(ToyRing, "note_finished", lambda ring, rank: None),
        ):
            ring = run_ring(
                _requests(num, arrival_gap=2, max_new=400, seed=num),
                behind=behind,
                lags=lags,
                timeout=20.0,
                accuracy=0.8,
                seed=num,
                max_micro_batch=1,
            )
        return ring, left

    def test_every_stage_leaves_with_nothing_on_its_way(self):
        lags = ((0, 0, 0), (1, 0, 2))
        rounds = 0
        for behind, host in itertools.product((False, True), repeat=2):
            for num, iteration, late in itertools.product((1, 2, 9), range(41, 45), lags):
                with self.subTest(
                    behind=behind, host=host, num=num, at=iteration, lags=late
                ):
                    ring, left = self._exit_at(
                        iteration, behind=behind, host=host, num=num, lags=[late] * PP
                    )
                    self.assertEqual(left, [True] * PP)
                    for channel in ring.channels:
                        self.assertTrue(channel._q.empty())
                    for stage in ring.stages:
                        self.assertIsNone(stage._pp_dspark_pending_round)
                        if stage._pp_send_behind is not None:
                            waiting = stage._pp_send_behind._sends._outstanding
                            self.assertFalse(any(waiting))
                    rounds += sum(len(stage.round_log) for stage in ring.stages)
        self.assertGreater(rounds, 500)


if __name__ == "__main__":
    unittest.main()
