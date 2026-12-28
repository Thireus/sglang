"""A verify round's accept as host values (SGLANG_PP_DSPARK_HOST_ACCEPT), on the toy ring
of pp_dspark_toy_ring.py: the real pipeline loop on three stage threads.

The switch changes when the first stage's host knows a round's tokens, not what a stage
runs: with it on, every stage must run the same rounds on the same rows, draft the same
chains and give every request the same output as with it off, and the first stage must
pass the same output on.
"""

import itertools
import random
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import torch
from pp_dspark_toy_ring import PP, ToyStage, plain_output
from test_pp_dspark_split_round import _facts, _requests
from test_pp_send_behind_launch import RingCase, run_ring, set_internal_state

from sglang.srt.environ import envs
from sglang.srt.managers import scheduler_pp_dspark
from sglang.srt.managers.scheduler_components import pp_host_accept
from sglang.srt.managers.scheduler_components.pp_host_accept import (
    FirstStageHostAccept,
    LastStageHostAccept,
    host_accept_refusal,
    set_host_accept,
)
from sglang.srt.managers.scheduler_pp_mixin import PPBatchMetadata, SchedulerPPMixin
from sglang.srt.speculative.dspark_components.dspark_pp_relay import DSparkPPRelayInput
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

WIDTH = 6


def _module_facts(disaggregation="null", routed_experts=False):
    """What the switch's own module reads of the launch."""
    features = SimpleNamespace(enable_return_routed_experts=routed_experts)
    return mock.patch.multiple(
        pp_host_accept,
        get_disagg=lambda: SimpleNamespace(disaggregation_mode=disaggregation),
        get_exec=lambda: SimpleNamespace(features=features),
        get_spec=lambda: SimpleNamespace(speculative_num_draft_tokens=WIDTH),
    )


class _HostAcceptCase(RingCase):
    def ring(self, requests, *, on, behind=True, **kwargs):
        with envs.SGLANG_PP_DSPARK_HOST_ACCEPT.override(on), _module_facts():
            return run_ring(requests, behind=behind, **kwargs)

    def assert_same_work(self, off, on):
        """Everything but the last stage's messages, which are what changes."""
        want, got = _facts(off), _facts(on)
        for facts in (want, got):
            facts["sent"] = [
                [keys for keys in messages if keys] for messages in facts["sent"][:-1]
            ]
        for key in want:
            self.assertEqual(got[key], want[key], key)

    def compare(self, requests, *, aborted=(), lags=None, **kwargs):
        off = self.ring(requests, on=False, **kwargs)
        on = self.ring(requests, on=True, lags=lags, **kwargs)
        self.assert_right(off, requests, aborted)
        self.assert_right(on, requests, aborted)
        self.assert_same_work(off, on)
        first, between, last = (stage._pp_host_accept for stage in on.stages)
        self.assertIsNone(off.stages[0]._pp_host_accept)
        self.assertIsNone(between)
        self.assertEqual(
            (first.num_ahead, first.num_attached), (last.num_ahead, last.num_attached)
        )
        return on, last.num_ahead, last.num_attached


class TestTheSameWorkWithTheSwitchOn(_HostAcceptCase):
    def test_one_to_nine_streams(self):
        ahead = attached = 0
        for num, behind in itertools.product(range(1, 10), (False, True)):
            with self.subTest(streams=num, send_behind_launch=behind):
                _, first, second = self.compare(
                    _requests(num, seed=num, arrival_gap=4, max_new=50),
                    behind=behind,
                    accuracy=0.8,
                    seed=num,
                    max_micro_batch=3,
                )
                ahead += first
                attached += second
                if num < 3:
                    # A slot is free: every accept goes ahead of its draft.
                    self.assertEqual(second, 0)
        self.assertGreater(ahead, 100)
        self.assertGreater(attached, 100)

    def test_prompts_in_chunks_aborts_and_stops(self):
        requests = _requests(6, arrival_gap=7, max_new=40, prompt_len=30)
        for r in requests[::2]:
            r["stop"] = plain_output(r["prompt"], r["max_new"])[9]
        self.compare(
            requests,
            aborted=("r1", "r3"),
            aborts={"r1": 40, "r3": 55},
            chunk=5,
            accuracy=0.7,
            seed=2,
            max_micro_batch=2,
        )

    def test_the_other_launch_order(self):
        """A verify round that exchanges the outputs before its launch."""
        self.compare(
            _requests(5, arrival_gap=3, max_new=40, seed=4),
            behind=False,
            launch_first=False,
            accuracy=0.8,
            seed=4,
            max_micro_batch=2,
        )

    def test_a_draft_that_goes_off_and_on(self):
        """A round whose request will not be drafted for, and plain rounds between."""
        self.compare(
            _requests(4, arrival_gap=3, max_new=120, seed=8),
            accuracy=0.25,
            seed=5,
            mode="auto",
            breakeven=[(1, 2.0), (2, 2.65), (9, 2.76), (25, 3.59)],
        )

    def test_late_peers(self):
        requests = _requests(4, arrival_gap=1, max_new=16, seed=3)
        for lags in itertools.product((0, 1, 2), repeat=2):
            with self.subTest(lags=lags):
                self.compare(
                    requests,
                    lags=[lags] * PP,
                    accuracy=0.8,
                    seed=3,
                    max_micro_batch=2,
                )

    def test_a_scheduled_verify_length(self):
        """The chain then carries the verify lengths behind its rows."""
        from sglang.srt.speculative.dspark_components import dspark_pp_verify_schedule

        with envs.SGLANG_PP_DSPARK_VERIFY_SURVIVAL.override(0.5):
            dspark_pp_verify_schedule.forget_threshold()
            self.addCleanup(dspark_pp_verify_schedule.forget_threshold)
            self.compare(
                _requests(5, arrival_gap=3, max_new=40),
                accuracy=0.8,
                seed=5,
                max_micro_batch=2,
            )

    def test_flipped_in_a_running_pipeline(self):
        """Together, as /set_internal_state does it, and in different rounds: the
        first stage reads what a message is."""
        requests = _requests(5, arrival_gap=5, max_new=70, seed=6)
        kwargs = dict(accuracy=0.8, seed=6, max_micro_batch=2)
        off = self.ring(requests, on=False, **kwargs)
        rng = random.Random(1)
        for together, _ in itertools.product((True, False), range(4)):
            rounds = sorted(rng.sample(range(3, 90), 4))
            flips = [
                {
                    at + (0 if together else rng.randrange(6)): {
                        "pp_host_accept": int(i % 2 == 0)
                    }
                    for i, at in enumerate(rounds)
                }
                for _ in range(PP)
            ]
            with self.subTest(flips=flips):
                on = self.ring(requests, on=False, flips=flips, **kwargs)
                self.assert_right(on, requests)
                self.assert_same_work(off, on)

    def test_random_runs(self):
        for seed in range(25):
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                requests = _requests(
                    rng.randint(1, 9),
                    seed=seed,
                    arrival_gap=rng.randint(0, 9),
                    max_new=rng.randint(5, 40),
                    prompt_len=rng.randint(3, 25),
                )
                aborts = {
                    r["rid"]: r["arrival"] + rng.randint(1, 60)
                    for r in requests
                    if rng.random() < 0.2
                }
                self.compare(
                    requests,
                    behind=rng.random() < 0.5,
                    aborted=tuple(aborts),
                    aborts=aborts,
                    lags=[[rng.randint(0, 2) for _ in range(5)] for _ in range(PP)],
                    accuracy=rng.choice((0.4, 0.8, 1.0)),
                    chunk=rng.choice((4, 9, 1 << 30)),
                    max_micro_batch=rng.randint(1, 4),
                    seed=seed,
                )


class TestTheControls(_HostAcceptCase):
    """What the checks above must catch."""

    REQUESTS = staticmethod(lambda: _requests(3, arrival_gap=1, max_new=30, seed=3))
    RUN = dict(accuracy=0.8, seed=3, max_micro_batch=1, timeout=5.0)

    def test_a_wrong_value(self):
        real_send = LastStageHostAccept.send

        def send(self, pending):
            tokens = pending.host_accept["next_token_ids"].clone()
            tokens[0] = (tokens[0] + 1) % 90 + 3
            pending.host_accept["next_token_ids"] = tokens
            real_send(self, pending)

        with (
            mock.patch.object(LastStageHostAccept, "send", send),
            self.assertRaises(Exception),
        ):
            self.compare(self.REQUESTS(), **self.RUN)

    def test_a_chain_that_is_not_taken(self):
        """The answers stay right, the drafts are wasted: the rounds differ."""
        with (
            mock.patch.object(FirstStageHostAccept, "_adopt_chain", lambda *args: None),
            self.assertRaises(Exception),
        ):
            self.compare(self.REQUESTS(), **self.RUN)


class TestTheHostStaysOneLaunchAhead(_HostAcceptCase):
    def test_a_launch_waits_for_the_forward_two_launches_back(self):
        """Where the first stage took an output from host values, the event of the
        forward launched two rounds before has been waited for."""
        log, real_run = [], ToyStage.run_batch
        real_take = FirstStageHostAccept.take_output

        def event(stage):
            made_at = stage.iterations
            return SimpleNamespace(
                record=lambda stream=None: None,
                synchronize=lambda: log.append(("wait", made_at)),
                query=lambda: False,
            )

        def run_batch(self, batch, pp_proxy_tensors):
            if self.rank == 0:
                log.append(("launch", self.iterations))
            return real_run(self, batch, pp_proxy_tensors)

        def take_output(self, mb_id):
            stage = self._scheduler
            stage.device_module.Event = lambda: event(stage)
            log.append(("take", stage.iterations))
            real_take(self, mb_id)

        with mock.patch.multiple(ToyStage, run_batch=run_batch):
            with mock.patch.object(FirstStageHostAccept, "take_output", take_output):
                self.ring(
                    _requests(5, arrival_gap=2, max_new=40, seed=2),
                    on=True,
                    accuracy=0.8,
                    seed=2,
                    max_micro_batch=2,
                )
        # The first take puts the events in place: only later forwards have one.
        first = next(at for what, at in log if what == "take")
        launches = {at for what, at in log if what == "launch" and at >= first}
        checked = 0
        for what, at in log:
            if what != "take" or not {at - 2, at} <= launches:
                continue
            self.assertIn(("wait", at - 2), log[: log.index(("launch", at)) + 1])
            checked += 1
        self.assertGreater(checked, 20)


class _Card:
    """A device whose events say who waited for them."""

    def __init__(self):
        self.log = []
        self.stream = SimpleNamespace(
            wait_event=lambda event: self.log.append(("stream waits", event))
        )

    def current_stream(self):
        return self.stream


class TestTheFirstStage(CustomTestCase):
    """One round through the first stage's part, without a ring."""

    def setUp(self):
        facts = _module_facts()
        facts.start()
        self.addCleanup(facts.stop)
        spec = mock.patch.object(
            scheduler_pp_dspark,
            "get_spec",
            lambda: SimpleNamespace(speculative_num_draft_tokens=WIDTH),
        )
        spec.start()
        self.addCleanup(spec.stop)
        self.card, self.messages = _Card(), []
        self.commits = []
        manager = SimpleNamespace(
            update_after_verify=lambda **kw: self.commits.append(
                kw["accept_lens"].tolist()
            )
        )
        self.s = SimpleNamespace(
            pp_comm_stream_ctx=nullcontext(),
            pp_group=SimpleNamespace(
                recv_tensor_dict=lambda all_gather_group=None: self.messages.pop(0),
                is_last_rank=False,
            ),
            attn_tp_group=None,
            _pp_record_comm_event=lambda: "received",
            _pp_round_trace=None,
            _pp_tensor_dict_inbox={"output": []},
            device_module=self.card,
            tp_worker=SimpleNamespace(
                model_runner=SimpleNamespace(ngram_embedding_manager=manager)
            ),
            pp_outputs=None,
            mb_metadata=[self._launched(name) for name in ("first", "second", "third")],
        )
        self.s._pp_recv_dict_from_prev_stage = lambda: (
            self.messages.pop(0),
            "output received",
        )
        self.s._pp_spec_set_relay = lambda batch, rows: (
            SchedulerPPMixin._pp_spec_set_relay(self.s, batch, rows)
        )
        reqs = [SimpleNamespace(rid=f"r{i}") for i in range(2)]
        self.batch = SimpleNamespace(
            reqs=reqs,
            seq_lens=torch.tensor([10, 20]),
            seq_lens_cpu=torch.tensor([10, 20]),
            seq_lens_sum=30,
            spec_info=DSparkPPRelayInput(["r0", "r1"], torch.zeros((2, WIDTH)).long()),
        )
        self.fwd = SimpleNamespace(
            reqs=list(reqs), req_pool_indices=torch.tensor([3, 5])
        )
        self.metadata = PPBatchMetadata(
            can_run_cuda_graph=True,
            fwd_batch=self.fwd,
            spec_verify_ids=torch.zeros((2, WIDTH)).long(),
            forward_done="own forward",
        )
        self.values = {
            "next_token_ids": (torch.int64, list(range(100, 112))),
            "accept_lens": (torch.int32, [2, 6]),
            "new_seq_lens": (torch.int64, [12, 26]),
        }
        self.chain = torch.arange(2 * WIDTH)
        self.stage = FirstStageHostAccept(self.s)

    def _launched(self, name):
        done = SimpleNamespace(
            synchronize=lambda: self.card.log.append(("host waits", name))
        )
        return PPBatchMetadata(can_run_cuda_graph=True, forward_done=done)

    def _output(self, **more):
        return {
            "__msg_type__": "output",
            "spec_next_chain": self.chain,
            "spec_accept_lens": torch.tensor([2, 6]),
            **more,
        }

    def test_the_result_comes_from_host_values_alone(self):
        self.messages = [{"__msg_type__": "accept", "spec_host_accept": self.values}]
        result, event = self.stage.take(self.batch, self.metadata)
        self.assertEqual(event, "own forward")
        self.assertEqual(result.next_token_ids.tolist(), list(range(100, 112)))
        self.assertEqual(result.accept_lens.tolist(), [2, 6])
        self.assertEqual(result.accept_lens.dtype, torch.int32)
        self.assertEqual(result.speculative_output_stride, WIDTH)
        self.assertTrue(result.can_run_cuda_graph)
        self.assertEqual(self.batch.seq_lens.tolist(), [12, 26])
        self.assertEqual(self.batch.seq_lens_cpu.tolist(), [12, 26])
        self.assertEqual(self.batch.seq_lens_sum, 38)
        self.assertEqual(self.commits, [[2, 6]])
        self.assertEqual(self.card.log, [])
        # The chain is still to come.
        self.assertTrue(self.stage.output_due)
        self.assertFalse(any(self.batch.spec_info.has_chain))

    def test_the_output_is_taken_by_the_stream_and_passed_on(self):
        self.messages = [
            {"__msg_type__": "accept", "spec_host_accept": self.values},
            self._output(),
        ]
        self.stage.take(self.batch, self.metadata)
        self.stage.take_output(0)
        self.assertFalse(self.stage.output_due)
        # Micro-batch 1 was launched two launches before micro-batch 0's next one.
        self.assertEqual(
            self.card.log,
            [("host waits", "second"), ("stream waits", "output received")],
        )
        self.assertEqual(
            self.batch.spec_info.tokens.tolist(), self.chain.view(2, WIDTH).tolist()
        )
        self.assertEqual(self.batch.spec_info.has_chain, [True, True])
        self.assertEqual(set(self.s.pp_outputs.tensors), set(self._output()))

    def test_values_inside_the_output_do_not_travel_on(self):
        self.messages = [self._output(spec_host_accept=self.values)]
        self.stage.take(self.batch, self.metadata)
        self.stage.take_output(1)
        self.assertEqual(
            self.card.log, [("host waits", "third"), ("stream waits", "received")]
        )
        self.assertEqual(set(self.s.pp_outputs.tensors), set(self._output()))
        self.assertEqual(self.batch.spec_info.has_chain, [True, True])

    def test_an_output_without_values_is_left_to_the_loop(self):
        output = self._output()
        self.messages = [output]
        self.assertIsNone(self.stage.take(self.batch, self.metadata))
        self.assertFalse(self.stage.output_due)
        self.assertEqual(self.s._pp_tensor_dict_inbox["output"], [(output, "received")])

    def test_a_batch_that_changed_while_the_draft_ran(self):
        """The rows follow the requests, not the places."""
        self.messages = [
            {"__msg_type__": "accept", "spec_host_accept": self.values},
            self._output(),
        ]
        self.stage.take(self.batch, self.metadata)
        self.batch.reqs = self.batch.reqs[1:]
        self.batch.spec_info.filter_batch(torch.tensor([1]), [1])
        self.stage.take_output(0)
        self.assertEqual(self.batch.spec_info.rids, ["r1"])
        self.assertEqual(
            self.batch.spec_info.tokens.tolist(), [self.chain[WIDTH:].tolist()]
        )

    def test_switching_off_takes_the_output_that_is_due(self):
        self.messages = [
            {"__msg_type__": "accept", "spec_host_accept": self.values},
            self._output(),
        ]
        self.stage.take(self.batch, self.metadata)
        self.stage.close()
        self.assertEqual(self.messages, [])
        self.assertEqual(self.batch.spec_info.has_chain, [True, True])


class TestTheSwitch(CustomTestCase):
    def setUp(self):
        self.s = SimpleNamespace(
            _pp_host_accept=None,
            _pp_dspark_relay=True,
            pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=False),
        )
        self.split = envs.SGLANG_PP_DSPARK_SPLIT_ROUND.override(True)
        self.split.__enter__()
        self.addCleanup(self.split.__exit__, None, None, None)

    def test_off_by_default(self):
        self.assertFalse(envs.SGLANG_PP_DSPARK_HOST_ACCEPT.get())
        self.assertIsNone(SchedulerPPMixin._pp_host_accept)

    def test_which_stage_gets_which_part(self):
        for first, last, part in (
            (True, False, FirstStageHostAccept),
            (False, False, type(None)),
            (False, True, LastStageHostAccept),
        ):
            with self.subTest(first=first, last=last), _module_facts():
                self.s.pp_group = SimpleNamespace(
                    is_first_rank=first, is_last_rank=last
                )
                self.assertTrue(set_internal_state(self.s, pp_host_accept=1))
                self.assertIsInstance(self.s._pp_host_accept, part)
                self.assertTrue(set_internal_state(self.s, pp_host_accept=0))
                self.assertIsNone(self.s._pp_host_accept)
        with _module_facts():
            self.assertFalse(set_internal_state(self.s, pp_host_accept=2))

    def test_a_launch_it_does_not_serve(self):
        with _module_facts():
            self.assertIsNone(host_accept_refusal(self.s))
        whole_round = envs.SGLANG_PP_DSPARK_SPLIT_ROUND.override(False)
        for name, scope, facts in (
            ("no relay", mock.patch.object(self.s, "_pp_dspark_relay", False), {}),
            ("whole rounds", whole_round, {}),
            ("disaggregated", nullcontext(), dict(disaggregation="decode")),
            ("routed experts", nullcontext(), dict(routed_experts=True)),
        ):
            with self.subTest(name), scope, _module_facts(**facts):
                self.assertIsInstance(host_accept_refusal(self.s), str)
                self.assertFalse(set_internal_state(self.s, pp_host_accept=1))
                with self.assertLogs(pp_host_accept.logger, "WARNING"):
                    set_host_accept(self.s, True)
                self.assertIsNone(self.s._pp_host_accept)


if __name__ == "__main__":
    unittest.main()
