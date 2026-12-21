"""The last stage's verify round in two halves (SGLANG_PP_DSPARK_SPLIT_ROUND), on the
toy ring of pp_dspark_toy_ring.py.

The switch moves host work, not device work. With it on, every stage must run the same
rounds on the same rows in the same order as with it off, the last stage must draft in
the same places, and every request must get the same output. A toy card on the last
stage says in which order its forward stream got the work and when the host read a
round's values.
"""

import random
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import pp_dspark_toy_ring as toy_ring
import torch
from pp_dspark_toy_ring import PP, VOCAB, ToyBatch, ToyReq, ToyRing, plain_output

from sglang.srt.environ import envs
from sglang.srt.managers import scheduler_pp_dspark, scheduler_pp_mixin
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.dspark_components import (
    dspark_pp_round,
    dspark_pp_verify_schedule,
)
from sglang.srt.speculative.dspark_components.dspark_pp_relay import DSparkPPRelayInput
from sglang.srt.speculative.dspark_components.dspark_pp_round import DSparkPPLastStage
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=90, suite="base-a-test-cpu")


def _requests(num, *, seed=0, arrival_gap=0, max_new=40, prompt_len=8, **extra):
    rng = random.Random(seed)
    return [
        {
            "rid": f"r{i}",
            "prompt": [rng.randrange(3, VOCAB) for _ in range(prompt_len + i)],
            "max_new": max_new + 3 * i,
            "arrival": i * arrival_gap,
            **extra,
        }
        for i in range(num)
    ]


def _with_stops(requests, first):
    for i, r in enumerate(requests):
        r["stop"] = plain_output(r["prompt"], r["max_new"])[first + i]
    return requests


def _bursts():
    rng = random.Random(9)
    return [
        {
            "rid": f"b{i}",
            "prompt": [rng.randrange(3, VOCAB) for _ in range(5 + i % 7)],
            "max_new": 10 + rng.randrange(60),
            "arrival": rng.randrange(400),
        }
        for i in range(40)
    ]


class ToyCard:
    """The last stage's card in a run with the split.

    Its events know whether the host waited for them (or found them complete),
    ``log`` is the order its forward stream got the rounds and the drafts in, and the
    hooks check the host against it: a round's values are read only behind the event
    recorded after its verify, a draft directly follows its own round, and between the
    halves the scheduler holds its batch as it scheduled it.
    """

    def __init__(self, ring: ToyRing, done_early: str = "never", seed: int = 0):
        assert done_early in ("never", "always", "mixed")
        self.ring = ring
        self.stage = ring.stages[-1]
        self.done_early = done_early
        self.rng = random.Random(seed)
        self.log = []
        self.complete = set()
        self.events = 0
        # The newest verify: its rids until its event is recorded, then the event.
        self.unrecorded = None
        self.round_event = None
        self.reads = 0
        self.pending_at_intake = []
        self.aborts_between_halves = 0
        self.finished_between_halves = 0
        self.stage.device_module = SimpleNamespace(
            Event=self._event,
            current_stream=lambda: SimpleNamespace(wait_event=lambda event: None),
            stream=lambda s: nullcontext(),
        )
        self._forward = self.stage.toy_forward
        self.stage.toy_forward = self._on_forward
        self._propose = ring.proposer.propose
        ring.proposer.propose = self._on_propose
        self._note_verify = ring.switch.note_verify
        ring.switch.note_verify = self._on_note_verify
        self._intake = self.stage.ingest_requests
        self.stage.ingest_requests = self._on_intake
        self._finished = ring.last_stage.note_request_finished
        ring.last_stage.note_request_finished = self._on_finished

    # ---- the device --------------------------------------------------------------

    def _event(self):
        self.events += 1
        card, ident = self, self.events

        def record(stream=None):
            if card.unrecorded is not None:
                card.unrecorded, card.round_event = None, ident

        def query():
            done = {"never": False, "always": True}.get(card.done_early)
            if done is None:
                done = card.rng.random() < 0.5
            if done:
                card.complete.add(ident)
            return done

        def synchronize():
            card.complete.add(ident)

        return SimpleNamespace(record=record, query=query, synchronize=synchronize)

    def _on_forward(self, forward_batch, pp_proxy_tensors):
        rids = tuple(r.rid for r in forward_batch.reqs)
        if forward_batch.forward_mode.is_target_verify():
            self.log.append(("verify", rids))
            self.unrecorded = rids
        else:
            self.log.append(("plain", rids))
        return self._forward(forward_batch, pp_proxy_tensors)

    def _on_propose(self, *, batch, **kwargs):
        rids = tuple(r.rid for r in batch.reqs)
        # verify n - 1, draft n - 1, verify n: the draft directly follows its round.
        assert self.log[-1][0] in ("verify", "plain"), self.log[-3:]
        assert self.log[-1][1] == rids, (self.log[-1], rids)
        if self.log[-1][0] == "verify":
            self._assert_round_readable("the draft")
        self.log.append(("draft", rids))
        return self._propose(batch=batch, **kwargs)

    # ---- the host ----------------------------------------------------------------

    def _assert_round_readable(self, what):
        assert self.unrecorded is None, f"{what} came before the round's event"
        assert self.round_event in self.complete, f"{what} did not wait for the card"

    def _on_note_verify(self, rids, commit_lens):
        self._assert_round_readable("the accept's read")
        self.reads += 1
        return self._note_verify(rids, commit_lens)

    def _on_intake(self, stop_at_pause=False):
        pending = self.stage._pp_dspark_pending_round
        self.pending_at_intake.append(pending is not None)
        if pending is not None:
            # The scheduler's batch, not the round's: the first half gave it back.
            batch = pending.batch
            assert batch.forward_mode == ForwardMode.DECODE, batch.forward_mode
            assert batch.input_ids is None
            assert batch.spec_info is pending.round.relay
            due = self.ring.per_stage_aborts[PP - 1]
            if any(
                at <= self.stage.iterations and rid in pending.round.rids
                for rid, at in due.items()
            ):
                self.aborts_between_halves += 1
        return self._intake(stop_at_pause=stop_at_pause)

    def _on_finished(self, rid):
        if self.ring.last_stage._held_finished is not None:
            self.finished_between_halves += 1
        return self._finished(rid)


def _facts(ring: ToyRing) -> dict:
    """What a run did, as far as a request or a card can tell."""
    return dict(
        outputs=[dict(stage.finished_rids) for stage in ring.stages],
        commits=[dict(stage.finished_commits) for stage in ring.stages],
        rounds=[list(stage.round_log) for stage in ring.stages],
        masks=[list(stage.mask_log) for stage in ring.stages],
        verifies=[dict(stage.spec_verify_cts) for stage in ring.stages],
        engram=[dict(stage.engram.committed) for stage in ring.stages],
        draft_window=dict(ring.injector.rows),
        proposals=ring.proposer.num_proposals,
        switch=(
            ring.switch.num_drafted,
            ring.switch.num_skipped,
            ring.switch.num_probes,
        ),
        stash=(
            ring.last_stage.stash.num_spilled_rows,
            ring.last_stage.stash.num_missed_rows,
            len(ring.last_stage.stash),
        ),
        # Every stage's messages, in the order it sent them.
        sent=[[keys for rank, keys in ring.sent if rank == r] for r in range(PP)],
    )


class _SplitCase(CustomTestCase):
    def setUp(self):
        scope = envs.SGLANG_ENABLE_PP_SPEC.override(True)
        scope.__enter__()
        self.addCleanup(scope.__exit__, None, None, None)

    def _run(
        self, requests, *, split, done_early="never", launch_first=True, **ring_kwargs
    ):
        with (
            envs.SGLANG_PP_DSPARK_SPLIT_ROUND.override(split),
            envs.SGLANG_PP_DSPARK_LAUNCH_FIRST.override(launch_first),
        ):
            ring = ToyRing(requests, **ring_kwargs)
            card = ToyCard(ring, done_early) if split else None
            ring.run(timeout=240)
        self.assertEqual(ring.stages[-1]._pp_dspark_split_round, split)
        self.assertFalse(any(s._pp_dspark_split_round for s in ring.stages[:-1]))
        self.assertIsNone(ring.stages[-1]._pp_dspark_pending_round)
        self.assertIsNone(ring.last_stage._held_finished)
        return ring, card

    def _assert_plain_greedy(self, ring, requests, aborted=()):
        for rank, stage in enumerate(ring.stages):
            for r in requests:
                want = plain_output(r["prompt"], r["max_new"], r.get("stop"))
                got = stage.finished_rids.get(r["rid"])
                if r["rid"] in aborted:
                    self.assertLess(len(got), len(want), f"stage {rank}, {r['rid']}")
                    want = want[: len(got)]
                self.assertEqual(got, want, f"stage {rank}, {r['rid']}")

    def _assert_same_run(self, off, on, label):
        want, got = _facts(off), _facts(on)
        for key in want:
            self.assertEqual(got[key], want[key], f"{label}: {key}")


class TestSplitRoundChangesNoOutput(_SplitCase):
    SCENARIOS = {
        "five requests": (lambda: _requests(5, arrival_gap=4), dict(accuracy=0.8)),
        "one stream, a right draft": (
            lambda: _requests(1, max_new=120),
            dict(accuracy=1.0, seed=4),
        ),
        "a useless draft, auto": (
            lambda: _requests(1, max_new=150),
            dict(accuracy=0.0, mode="auto", seed=5),
        ),
        "stops and finishes, three a micro-batch": (
            lambda: _with_stops(_requests(8, arrival_gap=2, max_new=20), 5),
            dict(accuracy=0.7, seed=3, max_micro_batch=3),
        ),
        "a stop inside a block": (
            lambda: _with_stops(_requests(4, max_new=50), 11),
            dict(accuracy=1.0),
        ),
        "chunked prefill": (
            lambda: _requests(3, arrival_gap=6, max_new=30, prompt_len=20),
            dict(accuracy=0.9, chunk=4, seed=5, max_micro_batch=3),
        ),
        "bursts, auto": (
            _bursts,
            dict(
                accuracy=0.55,
                mode="auto",
                seed=4,
                chunk=3,
                breakeven=[(1, 2.0), (2, 2.65), (9, 2.76), (25, 3.59)],
            ),
        ),
        "the switch off": (lambda: _requests(3, max_new=20), dict(mode="off")),
        "a health check": (
            lambda: [{"rid": "health", "prompt": [5, 6], "max_new": 1, "arrival": 0}],
            dict(mode="on"),
        ),
    }

    def test_every_request_and_every_round_as_with_the_switch_off(self):
        """Plain greedy on every stage, rendezvous sends, bursts, chunked prefill, a
        stop inside a block: the run with the split is the run without it, round for
        round on every stage and draft for draft on the last."""
        verify_rounds = 0
        for label, (make, ring_kwargs) in self.SCENARIOS.items():
            with self.subTest(scenario=label):
                requests = make()
                off, _ = self._run(requests, split=False, **ring_kwargs)
                on, card = self._run(requests, split=True, **ring_kwargs)
                self._assert_plain_greedy(off, requests)
                self._assert_plain_greedy(on, requests)
                self._assert_same_run(off, on, label)
                verifies = sum(kind == "verify" for kind, _ in card.log)
                # Each verify round's accept was read once, behind its event.
                self.assertEqual(card.reads, verifies)
                verify_rounds += verifies
        self.assertGreater(verify_rounds, 100)

    def test_both_launch_orders(self):
        """The split is the last stage's own: the other stages may exchange before a
        verify (SGLANG_PP_DSPARK_LAUNCH_FIRST off) or after."""
        for launch_first in (False, True):
            for num, gap, chunk in ((1, 0, 1 << 30), (2, 1, 3), (3, 0, 2), (6, 2, 4)):
                with self.subTest(launch_first=launch_first, num=num):
                    requests = _requests(num, arrival_gap=gap, max_new=25)
                    kwargs = dict(chunk=chunk, seed=num, launch_first=launch_first)
                    off, _ = self._run(requests, split=False, **kwargs)
                    on, _ = self._run(requests, split=True, **kwargs)
                    self._assert_plain_greedy(on, requests)
                    self._assert_same_run(off, on, f"{launch_first}, {num}")

    def test_block_size_three(self):
        requests = _requests(5, arrival_gap=3)
        with (
            mock.patch.object(toy_ring, "WIDTH", 4),
            mock.patch.object(toy_ring, "GAMMA", 3),
        ):
            off, _ = self._run(requests, split=False, accuracy=0.8, seed=11)
            on, _ = self._run(requests, split=True, accuracy=0.8, seed=11)
        self._assert_plain_greedy(on, requests)
        self._assert_same_run(off, on, "block 3")

    def test_scheduled_verify(self):
        """SGLANG_PP_DSPARK_VERIFY_SURVIVAL: the lengths ride the same chain."""
        requests = _requests(6, arrival_gap=2, max_new=40)
        # The threshold is read once per process: forget it under the override and
        # after it, or the ring keeps the value an earlier test read.
        self.addCleanup(dspark_pp_verify_schedule.forget_threshold)
        with envs.SGLANG_PP_DSPARK_VERIFY_SURVIVAL.override(0.5):
            dspark_pp_verify_schedule.forget_threshold()
            off, _ = self._run(requests, split=False, accuracy=0.8, seed=7)
            on, _ = self._run(requests, split=True, accuracy=0.8, seed=7)
        self.assertGreater(off.masked_rows, 0)
        self.assertEqual(on.masked_rows, off.masked_rows)
        self._assert_plain_greedy(on, requests)
        self._assert_same_run(off, on, "scheduled verify")


class TestSplitRoundOnTheCard(_SplitCase):
    def test_the_second_half_runs_wherever_the_card_allows(self):
        """A card that is done before the next iteration starts gets its draft at
        once (one stream), a busy one after that iteration's schedule; the two
        places, and any mix of them, give the same run."""
        for label, requests, ring_kwargs in (
            ("one stream", _requests(1, max_new=120), dict(accuracy=1.0, seed=4)),
            ("five", _requests(5, arrival_gap=4, max_new=50), dict(accuracy=0.8)),
            (
                "stops",
                _with_stops(_requests(8, arrival_gap=2, max_new=20), 5),
                dict(accuracy=0.7, seed=3, max_micro_batch=3),
            ),
        ):
            off, _ = self._run(requests, split=False, **ring_kwargs)
            for done_early in ("never", "always", "mixed"):
                with self.subTest(scenario=label, done_early=done_early):
                    on, card = self._run(
                        requests, split=True, done_early=done_early, **ring_kwargs
                    )
                    self._assert_plain_greedy(on, requests)
                    self._assert_same_run(off, on, f"{label}, {done_early}")
                    # Intakes that ran with a verify on the card.
                    waited = sum(card.pending_at_intake)
                    verifies = sum(kind == "verify" for kind, _ in card.log)
                    self.assertGreater(verifies, 15)
                    if done_early == "never":
                        self.assertEqual(waited, verifies)
                    elif done_early == "always":
                        self.assertEqual(waited, 0)
                    else:
                        self.assertTrue(0 < waited < verifies, (waited, verifies))

    def test_the_forward_stream_keeps_its_order(self):
        """verify n - 1, draft n - 1, verify n, and no value of a round before its
        event: the card's own checks, counted here."""
        requests = _requests(6, arrival_gap=2, max_new=60)
        on, card = self._run(requests, split=True, accuracy=0.8, seed=2)
        kinds = [kind for kind, _ in card.log]
        self.assertGreater(kinds.count("verify"), 30)
        self.assertGreater(kinds.count("draft"), 30)
        self.assertEqual(card.reads, kinds.count("verify"))
        for i, (kind, rids) in enumerate(card.log):
            if kind == "draft":
                self.assertEqual(card.log[i - 1][1], rids)
                self.assertNotEqual(card.log[i - 1][0], "draft")
        # The last stage's forwards are the rounds every stage ran, in their order.
        self.assertEqual(
            [entry for entry in card.log if entry[0] != "draft"],
            [(kind, rids) for kind, rids, *_ in on.stages[0].round_log],
        )

    def test_a_request_aborted_between_the_halves(self):
        """A client's abort that arrives while its request's verify is on the card
        marks the request; the round's second half still drafts for the rows the
        first half launched, and what the last stage hears of finished requests waits
        for it. Every other request keeps its output, and the aborted one the tokens
        it had, as without the split."""
        requests = _requests(4, max_new=90)
        between = finished_between = 0
        for abort_at in (40, 41, 42, 43, 44, 45):
            with self.subTest(abort_at=abort_at):
                kwargs = dict(accuracy=0.8, seed=6, aborts={"r1": abort_at})
                off, _ = self._run(requests, split=False, **kwargs)
                on, card = self._run(requests, split=True, **kwargs)
                self._assert_plain_greedy(off, requests, aborted={"r1"})
                self._assert_plain_greedy(on, requests, aborted={"r1"})
                self._assert_same_run(off, on, f"abort at {abort_at}")
                between += card.aborts_between_halves
                finished_between += card.finished_between_halves
        self.assertGreater(between, 0)
        self.assertGreater(finished_between, 0)


class TestTheTwoHalves(CustomTestCase):
    def _stage(self):
        calls = []
        stage = object.__new__(DSparkPPLastStage)
        stage.width = 6
        stage.verify_stats = None
        stage.stash = SimpleNamespace(drop=lambda rid: calls.append(("drop", rid)))
        stage.switch = SimpleNamespace(
            note_verify=lambda rids, lens: calls.append(("accept", tuple(lens))),
            should_draft=lambda **kw: calls.append(("decide", kw["mb_id"])) or True,
            forget=lambda rid: calls.append(("forget", rid)),
        )
        outcome = dspark_pp_round._RoundOutcome(
            logits_output=None,
            next_token_ids=torch.arange(6),
            commit_lens=torch.tensor([3], dtype=torch.int32),
            new_seq_lens=torch.tensor([12]),
            bonus=torch.tensor([7]),
            can_run_graph=True,
            stride=6,
        )
        stage._run_verify = lambda batch, relay, proxies, rids: (
            calls.append(("verify", tuple(rids))) or outcome
        )
        stage._tail_draft = lambda batch, outcome, rids, sampling_info: (
            calls.append(("draft", tuple(rids))) or torch.zeros(7, dtype=torch.int64)
        )
        return stage, calls

    def test_the_first_half_reads_nothing_and_the_second_is_the_rest(self):
        stage, calls = self._stage()
        batch = ToyBatch(reqs=[ToyReq("a", [1], 9)])
        relay = DSparkPPRelayInput(
            ["a"], torch.zeros((1, 6), dtype=torch.int64), has_chain=[True]
        )
        pending = stage.begin_round(
            batch, relay, pp_proxy_tensors=None, mb_id=2, decoding_requests=1
        )
        # Launched, and nothing of the switch, the stash or the draft yet.
        self.assertEqual(calls, [("verify", ("a",))])
        # A request of another micro-batch finishes meanwhile.
        stage.note_request_finished("z")
        self.assertEqual(calls, [("verify", ("a",))])
        result, new_seq_lens_cpu = stage.finish_round(batch, pending)
        self.assertEqual(
            calls[1:],
            [
                ("accept", (3,)),
                ("decide", 2),
                ("draft", ("a",)),
                # After the round's draft, as when the round ran whole.
                ("drop", "z"),
                ("forget", "z"),
            ],
        )
        self.assertEqual(new_seq_lens_cpu.tolist(), [12])
        self.assertEqual(result.accept_lens.tolist(), [3])
        self.assertEqual(result.next_verify_chain.numel(), 7)
        self.assertIs(result.new_seq_lens, pending.outcome.new_seq_lens)
        # No round between its halves: told at once.
        stage.note_request_finished("y")
        self.assertEqual(calls[-2:], [("drop", "y"), ("forget", "y")])

    def test_only_a_verify_round_splits(self):
        reqs = [ToyReq("a", [1], 9)]
        chain = DSparkPPRelayInput(
            ["a"], torch.zeros((1, 6), dtype=torch.int64), has_chain=[True]
        )
        plain = DSparkPPRelayInput.degenerate(["a"], torch.tensor([3]), 6)
        splits = scheduler_pp_dspark.pp_dspark_round_splits
        self.assertTrue(splits(ToyBatch(reqs=reqs, spec_info=chain)))
        self.assertFalse(splits(ToyBatch(reqs=reqs, spec_info=plain)))
        self.assertFalse(
            splits(ToyBatch(reqs=reqs, spec_info=chain, return_logprob=True))
        )
        self.assertFalse(
            splits(
                ToyBatch(reqs=reqs, spec_info=chain, forward_mode=ForwardMode.EXTEND)
            )
        )
        # Rows labelled in another order, or no relayed rows: the whole round's.
        swapped = DSparkPPRelayInput(
            ["b", "a"], torch.zeros((2, 6), dtype=torch.int64), has_chain=[True, True]
        )
        both = reqs + [ToyReq("b", [1], 9)]
        self.assertFalse(splits(ToyBatch(reqs=both, spec_info=swapped)))
        self.assertEqual(swapped.rids, ["b", "a"])
        self.assertFalse(splits(ToyBatch(reqs=reqs, spec_info=None)))
        with envs.SGLANG_PP_DSPARK_VERIFY_MAX_BS.override(1):
            two = DSparkPPRelayInput(
                ["a", "b"],
                torch.zeros((2, 6), dtype=torch.int64),
                has_chain=[True, True],
            )
            batch = ToyBatch(reqs=reqs + [ToyReq("b", [1], 9)], spec_info=two)
            self.assertFalse(splits(batch))

    def test_off_by_default_and_only_on_the_last_stage_of_the_relay(self):
        self.assertFalse(envs.SGLANG_PP_DSPARK_SPLIT_ROUND.get())
        stage = SchedulerPPMixin()
        self.assertFalse(stage._pp_dspark_split_round)
        self.assertIsNone(stage._pp_dspark_pending_round)
        self.assertFalse(stage._pp_dspark_splits(None))

        def split(pp_size, rank, *, depth=0, switch=True, relay=True):
            stage = SchedulerPPMixin()
            stage.spec_algorithm = SpeculativeAlgorithm.DSPARK
            stage.pp_group = SimpleNamespace(is_last_rank=rank == pp_size - 1)
            stage.device = "cpu"
            stage.token_to_kv_pool_allocator = None
            parallel = SimpleNamespace(
                pp_size=pp_size, pp_rank=rank, pp_async_batch_depth=depth
            )
            disagg = SimpleNamespace(disaggregation_mode="null")
            with (
                mock.patch.object(scheduler_pp_mixin, "get_parallel", lambda: parallel),
                mock.patch.object(scheduler_pp_mixin, "get_disagg", lambda: disagg),
                envs.SGLANG_ENABLE_PP_SPEC.override(relay),
                envs.SGLANG_PP_DSPARK_SPLIT_ROUND.override(switch),
            ):
                stage.init_pp_loop_state()
            self.assertIsNone(stage._pp_dspark_pending_round)
            return stage._pp_dspark_split_round

        self.assertTrue(split(3, 2))
        self.assertTrue(split(5, 4))
        self.assertFalse(split(3, 2, switch=False))
        self.assertFalse(split(3, 2, relay=False))
        self.assertFalse(split(3, 0))
        self.assertFalse(split(3, 1))
        # An odd last rank receives before it sends; a depth queues outputs.
        self.assertFalse(split(2, 1))
        self.assertFalse(split(4, 3))
        self.assertFalse(split(3, 2, depth=1))


class TestRunBatchInTwoHalves(CustomTestCase):
    """The toy ring stands in for run_batch; the scheduler's own two halves of it
    must do what run_batch does around a relayed verify round, in its order."""

    def _scheduler(self, calls):
        s = Scheduler.__new__(Scheduler)
        s.scheduler_stage_metrics = None
        s.forward_sleep_time = None
        s.is_generation = True
        s.enable_overlap = False
        s._pp_dspark_relay = True
        # disaggregation_mode is a read-only property upstream (NULL by default)
        s.uocr_runtime = None
        s.enable_unified_memory = False
        s.enable_unified_cache_external_linker = False
        s._on_step_launch = lambda batch: calls.append("step launch") or "the launch"
        # upstream #54024 / #54404: run_batch sets a launch's sampling state in one call
        s._set_sampling_launch_state = lambda batch: calls.append("launch state")
        s._maybe_report_active_ranks = lambda: calls.append("report")
        return s

    def _batch(self, calls):
        return SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            is_extend_in_batch=False,
            reqs=[object(), object()],
            req_pool_indices=torch.arange(2),
            req_pool_indices_cpu=torch.arange(2),
            sampling_info=SimpleNamespace(),
            return_logprob=False,
            return_hidden_states=False,
        )

    def setUp(self):
        # run_batch reads the PD role from the published config (upstream #49863)
        # and launches before its result only with the overlap scheduler, which a
        # pipeline does not run
        self._config = get_context().override_server_args(disable_overlap_schedule=True)
        self._config.install()
        self.addCleanup(self._config.restore)

    def test_the_same_statements_around_the_round(self):
        whole, halves = [], []
        with mock.patch.object(
            scheduler_pp_dspark,
            "run_pp_dspark_decode_round",
            lambda s, batch, proxies: whole.append("round") or GenerationBatchResult(),
        ):
            s = self._scheduler(whole)
            want = s.run_batch(self._batch(whole), None)
        with (
            mock.patch.object(
                scheduler_pp_dspark,
                "begin_last_stage_round",
                lambda s, batch, proxies: (
                    halves.append("round")
                    or scheduler_pp_dspark.PendingLastStageRound(
                        batch=batch, round=None, batch_state={}
                    )
                ),
            ),
            mock.patch.object(
                scheduler_pp_dspark,
                "finish_last_stage_round",
                lambda s, pending: (
                    halves.append("rest of the round") or GenerationBatchResult()
                ),
            ),
        ):
            s = self._scheduler(halves)
            pending = s._pp_dspark_run_batch_begin(self._batch(halves), None)
            self.assertEqual(pending.launch, "the launch")
            begun = list(halves)
            got = s._pp_dspark_run_batch_finish(pending)
        self.assertEqual(
            whole,
            ["step launch", "launch state", "round", "report"],
        )
        self.assertEqual(begun, whole[:3])
        self.assertEqual(halves, whole[:3] + ["rest of the round", "report"])
        for name in (
            "forward_launch",
            "extend_input_len_per_req",
            "extend_logprob_start_len_per_req",
            "unified_forward_done",
        ):
            self.assertEqual(getattr(got, name), getattr(want, name), name)
        self.assertEqual(got.forward_launch, "the launch")


if __name__ == "__main__":
    unittest.main()
