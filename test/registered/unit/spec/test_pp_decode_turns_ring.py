"""Decode turns (SGLANG_PREFILL_DECODE_TURN_TOKENS) on the pipeline loop, on the
toy ring of pp_dspark_toy_ring.py.

The ring runs the real ``event_loop_pp`` on three stage threads with the real
relay, DSpark round, split round, accept first and output skip. Its toy
scheduler is given what the engine's has around a turn: a chunk at every
micro-batch's round, so that three are in flight, and the turn asked where the
prefill pass would start, through the real ``Scheduler._decode_turn_due`` and
``Scheduler._decode_turn_slot`` with one ``PrefillDecodeTurns`` a stage.

Every stage decides its turns alone. So a run is right when the three stages
took the same decisions round by round and logged the same counts, when every
request got the output plain greedy decoding gives it, and when a decode round
did run between two middle chunks of a prompt.
"""

import logging
import random
import re
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

from pp_dspark_toy_ring import (
    PP,
    VOCAB,
    ToyBatch,
    ToyRing,
    ToyStage,
    plain_output,
)
from test_pp_dspark_split_round import ToyCard

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import SetInternalStateReq
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.decode_turns import PrefillDecodeTurns
from sglang.srt.managers.scheduler_components.internal_state import (
    SchedulerInternalStateController,
)
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

CHUNK = 4
TURNS_LOGGER = "sglang.srt.managers.scheduler_components.decode_turns"
COUNT_LINE = re.compile(
    r"Decode turns: (\d+) turns in (\d+) rounds, (\d+) prefill tokens launched "
    r"\((the prefill ended|the prefill goes on)\); (\d+) turns since the launch"
)


def _streams(num, *, max_new, seed=0):
    rng = random.Random(seed)
    return [
        {
            "rid": f"s{i}",
            "prompt": [rng.randrange(3, VOCAB) for _ in range(5 + i % 3)],
            "max_new": max_new + 7 * i,
            "arrival": i,
        }
        for i in range(num)
    ]


def _long(rid, *, prompt_len, arrival, seed=1):
    rng = random.Random(seed)
    return {
        "rid": rid,
        "prompt": [rng.randrange(3, VOCAB) for _ in range(prompt_len)],
        "max_new": 12,
        "arrival": arrival,
    }


class _StageLines(logging.Handler):
    """The lines each stage's thread logged of its turns."""

    def __init__(self):
        super().__init__(level=logging.INFO)
        self.by_thread = {}

    def emit(self, record):
        self.by_thread.setdefault(record.thread, []).append(record.getMessage())


def _run(
    requests,
    *,
    budget,
    split=True,
    launch_first=True,
    accept_first=True,
    max_slots=1,
    skip=True,
    done_early="mixed",
    flips=(),
    late_stage=None,
    timeout=60.0,
    **ring_kwargs,
):
    """One ring run. ``flips``: (round, budget) pairs, taken by every stage
    through /set_internal_state's handler before that round is scheduled;
    ``late_stage`` takes them one round late. Returns the ring, each stage's decisions (iteration,
    micro-batch, kind, rids), each stage's logged lines and the skipped outputs.

    Kinds: "P" a middle chunk, "L" a last chunk, "D" a decode round, "T" a decode
    round that is a turn, "-" nothing to run.
    """
    real_init = ToyStage.init_pp_loop_state
    real_run_batch = ToyStage.run_batch
    real_next_prefill = ToyStage._next_prefill
    real_get_next = ToyStage.get_next_batch_to_run
    real_ingest = ToyStage.ingest_requests
    real_skip = SchedulerPPMixin._pp_make_skip_output_result
    skips = []

    def init(self):
        real_init(self)
        self.decode_turns = PrefillDecodeTurns(budget) if budget else None
        self.processed_tokens_counter = 0
        self.chunked_req = None
        # What a budget given to a running engine is checked against.
        self.require_mlp_sync = self.is_mixed_chunk = False
        self.disaggregation_mode = DisaggregationMode.NULL
        self.prefill_decode_interval = 0
        self.flips = [(at + (self.rank == late_stage), n) for at, n in flips]
        self.turn = False
        self.decisions = []
        self.thread_ident = threading.get_ident()
        # A skipped output's done event waits on a side stream of its own.
        self.device_module.Stream = lambda: SimpleNamespace(
            wait_event=lambda event: None
        )

    def ingest(self, stop_at_pause=False):
        while self.flips and self.iterations >= self.flips[0][0]:
            _, tokens = self.flips.pop(0)
            controller = SchedulerInternalStateController(self, False)
            request = SetInternalStateReq(
                server_args={"prefill_decode_turn_tokens": tokens}
            )
            assert controller.set_internal_state(request).updated
        return real_ingest(self, stop_at_pause)

    def next_prefill(self, running_batch):
        # Where the engine's prefill pass would start: first the turn.
        self.turn = Scheduler._decode_turn_due(self, running_batch)
        if self.turn:
            return None
        if not self.waiting or running_batch.batch_size() >= self.ring.max_micro_batch:
            return None
        # The engine cuts the next chunk at every micro-batch's round; the
        # stock toy waits for the result of the one in flight.
        self.ring.chunk_in_flight[(self.rank, self.waiting[0].rid)] = False
        return real_next_prefill(self, running_batch)

    def get_next(self, running_batch, last_batch):
        slot = Scheduler._decode_turn_slot(self)
        plan = real_get_next(self, running_batch, last_batch)
        batch = plan.batch_to_run
        if batch is None:
            kind = "-"
        elif batch.forward_mode.is_extend():
            kind = "L" if batch.contains_last_prefill_chunk else "P"
        else:
            kind = "T" if self.turn else "D"
            if self.decode_turns is not None:
                self.decode_turns.note_decode(slot, self.processed_tokens_counter)
        rids = tuple(r.rid for r in batch.reqs) if batch is not None else ()
        self.decisions.append((self.iterations, slot, kind, rids))
        return plan

    def run_batch(self, batch, pp_proxy_tensors):
        if batch.forward_mode.is_extend():
            # Scheduler._on_step_launch: the prefill tokens launched.
            self.processed_tokens_counter += len(batch.extend_tokens)
        return real_run_batch(self, batch, pp_proxy_tensors)

    def skip_result(self, batch, meta):
        skips.append((self.rank, batch.reqs[0].rid))
        return real_skip(self, batch, meta)

    lines = _StageLines()
    turns_logger = logging.getLogger(TURNS_LOGGER)
    level = turns_logger.level
    turns_logger.addHandler(lines)
    turns_logger.setLevel(logging.INFO)
    try:
        with (
            envs.SGLANG_ENABLE_PP_SPEC.override(True),
            envs.SGLANG_PP_DSPARK_SPLIT_ROUND.override(split),
            envs.SGLANG_PP_DSPARK_LAUNCH_FIRST.override(launch_first),
            envs.SGLANG_PP_DSPARK_ACCEPT_FIRST.override(accept_first),
            envs.SGLANG_PP_DSPARK_ACCEPT_FIRST_MAX_SLOTS.override(max_slots),
            envs.SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM.override(skip),
            mock.patch.object(ToyStage, "init_pp_loop_state", init),
            mock.patch.object(ToyStage, "run_batch", run_batch),
            mock.patch.object(ToyStage, "ingest_requests", ingest),
            mock.patch.object(ToyStage, "_next_prefill", next_prefill),
            mock.patch.object(ToyStage, "get_next_batch_to_run", get_next),
            # What the turn reads of a scheduler and its running batch.
            mock.patch.object(
                ToyStage, "waiting_queue", property(lambda s: s.waiting), create=True
            ),
            mock.patch.object(ToyBatch, "is_prefill_only", False, create=True),
            mock.patch.object(
                ToyStage, "_decode_turn_slot", Scheduler._decode_turn_slot, create=True
            ),
            mock.patch.object(
                SchedulerPPMixin, "_pp_make_skip_output_result", skip_result
            ),
        ):
            ring = ToyRing(
                requests, chunk=CHUNK, launch_first=launch_first, **ring_kwargs
            )
            if split:
                ToyCard(ring, done_early)
            ring.run(timeout=timeout)
    finally:
        turns_logger.removeHandler(lines)
        turns_logger.setLevel(level)
    decisions = [list(stage.decisions) for stage in ring.stages]
    logged = [lines.by_thread.get(stage.thread_ident, []) for stage in ring.stages]
    return ring, decisions, logged, skips


def _ran(decisions):
    return [d for d in decisions if d[2] != "-"]


def _prefill_span(ran, first_rid, last_rid=None):
    """From the first chunk of ``first_rid`` to the last chunk of ``last_rid``."""
    last_rid = last_rid or first_rid
    first = next(i for i, d in enumerate(ran) if d[3] == (first_rid,) and d[2] in "PL")
    last = max(i for i, d in enumerate(ran) if d[3] == (last_rid,) and d[2] == "L")
    return first, last


class _RingCase(CustomTestCase):
    def _assert_plain_greedy(self, ring, requests, aborted=()):
        for rank, stage in enumerate(ring.stages):
            for r in requests:
                want = plain_output(r["prompt"], r["max_new"])
                got = stage.finished_rids.get(r["rid"])
                if r["rid"] in aborted:
                    want = want[: len(got)]
                self.assertEqual(got, want, f"stage {rank}, {r['rid']}")

    def _assert_stages_agree(self, decisions):
        ran = _ran(decisions[0])
        for rank in range(1, PP):
            self.assertEqual(_ran(decisions[rank]), ran, f"stage {rank} against 0")
        return ran

    def _check(self, requests, *, budget, aborted=(), **kwargs):
        """A run with the switch on: plain greedy everywhere, the same decisions
        and the same logged counts on the three stages. Returns the decisions
        that ran, their kinds as one string, and the skipped outputs."""
        ring, decisions, logged, skips = _run(requests, budget=budget, **kwargs)
        self._assert_plain_greedy(ring, requests, aborted=aborted)
        ran = self._assert_stages_agree(decisions)
        kinds = "".join(d[2] for d in ran)
        turns = kinds.count("T")
        self.assertGreater(turns, 0)
        for rank, stage in enumerate(ring.stages):
            self.assertEqual(stage.decode_turns.num_turns, turns, f"stage {rank}")
            # The stage's own lines: every prefill ended, so they hold every
            # turn, and they are the first stage's lines to the letter.
            self.assertEqual(logged[rank], logged[0], f"stage {rank} against 0")
            counts = [COUNT_LINE.search(line) for line in logged[rank]]
            self.assertTrue(counts and all(counts), logged[rank])
            self.assertEqual(int(counts[-1].group(5)), turns)
            self.assertEqual(
                sum(int(m.group(1)) for m in counts if "ended" in m.group(4)), turns
            )
        return ran, kinds, skips


class TestRingWithoutTheSwitch(_RingCase):
    def test_no_stream_decodes_between_the_chunks(self):
        """The ring's scheduler with the switch off is the engine's prefill
        first: chunk after chunk at every round, and nothing logged."""
        requests = _streams(6, max_new=120) + [
            _long("long", prompt_len=240, arrival=40)
        ]
        ring, decisions, logged, skips = _run(requests, budget=0, max_micro_batch=4)

        self._assert_plain_greedy(ring, requests)
        ran = self._assert_stages_agree(decisions)
        kinds = "".join(d[2] for d in ran)
        first, last = _prefill_span(ran, "long")
        self.assertEqual(set(kinds[first:last]), {"P"}, kinds)
        self.assertEqual(last - first + 1, 240 // CHUNK)
        self.assertNotIn("T", kinds)
        self.assertEqual(logged, [[], [], []])
        self.assertTrue(skips)


class TestTurnsOnTheRing(_RingCase):
    def test_the_production_switches_at_every_budget(self):
        """Split round, launch first, accept first with one slot, the output skip
        of middle chunks; budgets from one token to sixteen chunks."""
        for budget in (1, 2 * CHUNK, 5 * CHUNK, 16 * CHUNK):
            with self.subTest(budget=budget):
                requests = _streams(6, max_new=150) + [
                    _long("long", prompt_len=400, arrival=40)
                ]
                ran, kinds, skips = self._check(
                    requests, budget=budget, max_micro_batch=4, accuracy=0.8, seed=3
                )
                first, last = _prefill_span(ran, "long")
                inside = kinds[first:last]
                self.assertGreaterEqual(inside.count("T"), 3, inside)
                # A decode round with a middle chunk before and after it.
                self.assertIn("PTP", inside)
                # Never two turns among the three batches in flight.
                self.assertNotIn("TT", inside)
                self.assertNotIn("TPT", inside)
                self.assertNotIn("TPPT", inside)
                # Every micro-batch took turns, and no chunk was lost to them.
                took = {d[1] for d in ran[first:last] if d[2] == "T"}
                self.assertEqual(took, {0, 1, 2})
                self.assertEqual(inside.count("P") + 1, 400 // CHUNK)
                self.assertTrue(skips)

    def test_the_other_switch_settings(self):
        settings = [
            dict(max_slots=0),
            dict(launch_first=False, max_slots=0),
            dict(accept_first=False),
            dict(split=False, accept_first=False),
            dict(split=False, launch_first=False, accept_first=False, skip=False),
            dict(done_early="always"),
            dict(done_early="never"),
        ]
        for setting in settings:
            for budget in (1, 3 * CHUNK):
                with self.subTest(budget=budget, **setting):
                    requests = _streams(5, max_new=110, seed=4) + [
                        _long("long", prompt_len=200, arrival=30, seed=6)
                    ]
                    ran, kinds, _ = self._check(
                        requests,
                        budget=budget,
                        max_micro_batch=4,
                        accuracy=0.7,
                        seed=5,
                        **setting,
                    )
                    first, last = _prefill_span(ran, "long")
                    self.assertIn("PTP", kinds[first:last])

    def test_two_prompts_back_to_back_and_one_stream(self):
        """One decoding stream, alone in its micro-batch, while two prompts are
        prefilled one after the other."""
        requests = _streams(1, max_new=260) + [
            _long("long", prompt_len=300, arrival=30),
            _long("long2", prompt_len=200, arrival=32, seed=2),
        ]
        ran, kinds, _ = self._check(
            requests, budget=2 * CHUNK, max_micro_batch=4, accuracy=0.9, seed=7
        )
        first, last = _prefill_span(ran, "long", "long2")
        self.assertGreaterEqual(kinds[first:last].count("T"), 10)
        # Turns of the stream alone: a batch of one between two chunks.
        self.assertIn(("s0",), {d[3] for d in ran[first:last] if d[2] == "T"})

    def test_a_stream_aborted_and_streams_finishing_during_the_turns(self):
        requests = _streams(6, max_new=60, seed=8) + [
            _long("long", prompt_len=400, arrival=30, seed=9)
        ]
        self._check(
            requests,
            budget=CHUNK,
            max_micro_batch=4,
            accuracy=0.8,
            seed=2,
            aborts={"s1": 120, "s4": 150},
            aborted=("s1", "s4"),
        )

    def test_the_draft_switch_in_auto_with_a_poor_draft(self):
        """Plain rounds and verify rounds among the turns."""
        requests = _streams(6, max_new=120, seed=11) + [
            _long("long", prompt_len=300, arrival=35, seed=12)
        ]
        self._check(
            requests,
            budget=2 * CHUNK,
            max_micro_batch=4,
            accuracy=0.3,
            seed=4,
            mode="auto",
            breakeven=[(1, 2.0), (2, 2.65), (9, 2.76), (25, 3.59)],
        )

    def test_full_micro_batches_park_the_last_chunk(self):
        """Micro-batches at their cap: the last chunk waits for a free slot while
        turns are taken, and the prefill still ends."""
        requests = _streams(9, max_new=90, seed=13) + [
            _long("long", prompt_len=120, arrival=45, seed=14)
        ]
        self._check(requests, budget=CHUNK, max_micro_batch=3, accuracy=0.8, seed=6)


class TestBudgetChangedInARunningPipeline(_RingCase):
    def _requests(self):
        return _streams(6, max_new=150) + [_long("long", prompt_len=400, arrival=40)]

    def _run(self, **kwargs):
        requests = self._requests()
        ring, decisions, logged, _ = _run(
            requests, max_micro_batch=4, accuracy=0.8, seed=3, **kwargs
        )
        self._assert_plain_greedy(ring, requests)
        for lines in logged:
            self.assertEqual(lines, logged[0])
        return self._assert_stages_agree(decisions), logged[0]

    def test_off_is_the_launch_without_the_switch(self):
        without, _ = self._run(budget=0)
        off, logged = self._run(budget=2 * CHUNK, flips=((0, 0),))
        self.assertEqual(off, without)
        self.assertTrue(logged[-1].endswith("Decode turns: off"))

    def test_on_is_the_launch_with_the_switch(self):
        launched, _ = self._run(budget=2 * CHUNK)
        on, _ = self._run(budget=0, flips=((0, 2 * CHUNK),))
        self.assertEqual(on, launched)

    def test_changed_between_the_chunks_of_a_prompt(self):
        for at in range(50, 62):
            with self.subTest(round=at):
                ran, logged = self._run(
                    budget=2 * CHUNK, flips=((at, 0), (at + 40, 3 * CHUNK))
                )
                off = [d[2] for d in ran if at <= d[0] < at + 40]
                self.assertNotIn("T", off)
                self.assertIn("T", [d[2] for d in ran if d[0] < at])
                self.assertIn("T", [d[2] for d in ran if d[0] >= at + 40])
                self.assertTrue(any("(the turns were changed)" in x for x in logged))

    def test_a_stage_that_changes_a_round_late_is_caught(self):
        for rank in range(PP):
            with self.subTest(stage=rank), self.assertRaises(Exception):
                self._run(budget=CHUNK, flips=((55, 0),), late_stage=rank, timeout=5.0)


if __name__ == "__main__":
    unittest.main()
