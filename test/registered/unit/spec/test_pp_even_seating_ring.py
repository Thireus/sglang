"""Even seating (SGLANG_PP_EVEN_SEATING) on the pipeline loop, on the toy ring of
pp_dspark_toy_ring.py.

The ring runs the real ``event_loop_pp`` on three stage threads with the real
relay, DSpark round, split round, accept first and output skip. Its toy scheduler
admits one request a round, first come first served, and cuts a long prompt into
chunks at every micro-batch's round. The rule is asked where the engine's prefill
pass asks it, through the real ``EvenSeating.seat_round``, one object a stage.

Every stage decides alone. So a run is right when the three stages took the same
decisions round by round, with the same digest, and when every request got the
output plain greedy decoding gives it. The control gives one stage a count that
is one too high, and must fail.
"""

import random
import unittest
from types import SimpleNamespace
from unittest import mock

from pp_dspark_toy_ring import (
    PP,
    VOCAB,
    ToyReq,
    ToyRing,
    ToyStage,
    plain_output,
)
from test_pp_dspark_split_round import ToyCard

from sglang.srt.environ import envs
from sglang.srt.managers.min_free_slots_delayer import MinFreeSlotsDelayer
from sglang.srt.managers.scheduler_components.even_seating import EvenSeating
from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

CHUNK = 8
CAP = 9
HOLD = 4


def streams(num, *, max_new, every=PP, seed=0):
    """``num`` short prompts, one every ``every`` rounds: every PP rounds the
    round that takes them in serves the same micro-batch each time."""
    rng = random.Random(seed)
    return [
        {
            "rid": f"s{i}",
            "prompt": [rng.randrange(3, VOCAB) for _ in range(4 + i % 4)],
            "max_new": max_new + 5 * i,
            "arrival": 1 + i * every,
        }
        for i in range(num)
    ]


def long_prompt(rid, *, prompt_len, arrival, max_new=60, seed=1):
    rng = random.Random(seed)
    return {
        "rid": rid,
        "prompt": [rng.randrange(3, VOCAB) for _ in range(prompt_len)],
        "max_new": max_new,
        "arrival": arrival,
    }


class RecordedSeating(EvenSeating):
    """The rule, its decisions kept; ``miscount`` more requests in micro-batch 0."""

    def __init__(self, miscount=0):
        super().__init__()
        self.miscount = miscount
        self.decisions = []

    def decide(self, *, counts, **round_):
        if counts:
            counts = [counts[0] + self.miscount, *counts[1:]]
        seating = super().decide(counts=counts, **round_)
        if counts:
            self.decisions.append((self._round, tuple(counts), seating, round_))
        return seating


def _owner_list(req):
    """The list that would hold the engine's request."""
    if req.finished():
        return None
    waits = req.prompt_done < len(req.prompt)
    return SimpleNamespace(kind=ListKind.WAITING if waits else ListKind.DECODING)


def _chunked_req(stage):
    head = stage.waiting[0] if stage.waiting else None
    return head if head is not None and head.prompt_done else None


def run_ring(
    requests,
    *,
    seating=True,
    miscounting_stage=None,
    seated_from=0,
    turn_due=None,
    accept_first_slots=1,
    timeout=60.0,
    **ring_kwargs,
):
    """One ring run with production's switches. Returns the ring and each stage's
    batches (iteration, micro-batch, kind, rids).

    Kinds: "P" a middle chunk, "L" a last chunk, "D" a decode round.
    ``seated_from``: the round that switches the seating on. ``turn_due(stage,
    running_batch)`` is asked first in every round: true skips the prefill pass.
    """
    real_init = ToyStage.init_pp_loop_state
    real_next_prefill = ToyStage._next_prefill
    real_get_next = ToyStage.get_next_batch_to_run
    real_ingest = ToyStage.ingest_requests

    def init(self):
        real_init(self)
        self.even_seating = None
        self.min_free_slots_delayer = MinFreeSlotsDelayer(HOLD, None)
        self.batches = []
        # A skipped output's done event waits on a side stream of its own.
        self.device_module.Stream = lambda: SimpleNamespace(
            wait_event=lambda event: None
        )

    def ingest(self, stop_at_pause=False):
        # Where /set_internal_state is handled, before the round's schedule.
        if seating and self.even_seating is None and self.iterations >= seated_from:
            self.even_seating = RecordedSeating(int(self.rank == miscounting_stage))
        return real_ingest(self, stop_at_pause)

    def next_prefill(self, running_batch):
        if turn_due is not None and turn_due(self, running_batch):
            return None
        chunked = self.chunked_req
        seated = None
        if self.even_seating is not None:
            seated = self.even_seating.seat_round(self, running_batch)
            if chunked is None and seated.waiting == 0:
                return None
        if not self.waiting:
            return None
        size = running_batch.batch_size()
        if chunked is None:
            if self.min_free_slots_delayer.should_delay(
                running_bs=size,
                num_allocatable_reqs=CAP - size,
                num_waiting_reqs=len(self.waiting),
            ):
                return None
        elif len(chunked.prompt) - chunked.prompt_done <= CHUNK:
            if size >= CAP or (seated is not None and not seated.last_chunk):
                return None
        # The engine cuts the next chunk at every micro-batch's round; the stock
        # toy waits for the result of the one in flight.
        self.ring.chunk_in_flight[(self.rank, self.waiting[0].rid)] = False
        batch = real_next_prefill(self, running_batch)
        if batch is not None and self.even_seating is not None:
            self.even_seating.note_prefill()
        return batch

    def get_next(self, running_batch, last_batch):
        slot = next(
            i for i, batch in enumerate(self.running_mbs) if batch is self.running_batch
        )
        plan = real_get_next(self, running_batch, last_batch)
        batch = plan.batch_to_run
        if batch is not None:
            kind = "D"
            if batch.forward_mode.is_extend():
                kind = "L" if batch.contains_last_prefill_chunk else "P"
            rids = tuple(r.rid for r in batch.reqs)
            self.batches.append((self.iterations, slot, kind, rids))
        return plan

    # What the rule reads of a scheduler and of a request.
    read = dict(
        waiting_queue=property(lambda s: s.waiting),
        chunked_req=property(_chunked_req),
        get_admission_cap=lambda s: CAP,
    )
    with (
        envs.SGLANG_ENABLE_PP_SPEC.override(True),
        envs.SGLANG_PP_DSPARK_SPLIT_ROUND.override(True),
        envs.SGLANG_PP_DSPARK_LAUNCH_FIRST.override(True),
        envs.SGLANG_PP_DSPARK_ACCEPT_FIRST.override(True),
        envs.SGLANG_PP_DSPARK_ACCEPT_FIRST_MAX_SLOTS.override(accept_first_slots),
        envs.SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM.override(True),
        mock.patch.multiple(
            ToyStage,
            init_pp_loop_state=init,
            _next_prefill=next_prefill,
            get_next_batch_to_run=get_next,
            ingest_requests=ingest,
        ),
        mock.patch.multiple(ToyStage, create=True, **read),
        mock.patch.object(ToyReq, "owner_list", property(_owner_list), create=True),
    ):
        ring = ToyRing(
            requests, chunk=CHUNK, max_micro_batch=CAP, launch_first=True, **ring_kwargs
        )
        ToyCard(ring, "mixed")
        ring.run(timeout=timeout)
    return ring, [stage.batches for stage in ring.stages]


class RingCase(CustomTestCase):
    def check(self, requests, *, aborted=(), **kwargs):
        """A run: the same batches and decisions on the three stages, and plain
        greedy for every request on each of them."""
        ring, batches = run_ring(requests, **kwargs)
        first = ring.stages[0]
        for rank, stage in enumerate(ring.stages):
            self.assertEqual(batches[rank], batches[0], f"stage {rank} against 0")
            if stage.even_seating is not None:
                self.assertEqual(
                    stage.even_seating.decisions, first.even_seating.decisions
                )
                self.assertEqual(stage.even_seating.digest, first.even_seating.digest)
            for r in requests:
                got = stage.finished_rids.get(r["rid"])
                want = plain_output(r["prompt"], r["max_new"])
                if r["rid"] in aborted:
                    want = want[: len(got)]
                self.assertEqual(got, want, f"stage {rank}, {r['rid']}")
        return ring, batches[0]

    @staticmethod
    def seats_taken(batches):
        """The micro-batch each request joined."""
        return {rids[-1]: slot for _, slot, kind, rids in batches if kind == "L"}

    @classmethod
    def sizes(cls, batches):
        slots = list(cls.seats_taken(batches).values())
        return sorted((slots.count(i) for i in range(PP)), reverse=True)


class TestRingWithoutTheSwitch(RingCase):
    def test_streams_pile_into_the_micro_batch_being_served(self):
        # The hold closes a micro-batch at six: only then the next one fills.
        for num, sizes in ((2, [2, 0, 0]), (4, [4, 0, 0]), (8, [6, 2, 0])):
            with self.subTest(streams=num):
                requests = streams(num, max_new=80, seed=num)
                ring, batches = self.check(
                    requests, seating=False, accuracy=0.8, seed=num
                )
                self.assertIsNone(ring.stages[0].even_seating)
                self.assertEqual(self.sizes(batches), sizes)


class TestEvenSeatingOnTheRing(RingCase):
    def _assert_even(self, ring, batches, num):
        want = [num // PP + (i < num % PP) for i in range(PP)]
        self.assertEqual(self.sizes(batches), want)
        # Nobody waited for the patience.
        self.assertEqual(ring.stages[0].even_seating.num_past_patience, 0)

    def test_one_to_nine_streams_with_staggered_starts(self):
        for num in range(1, 10):
            with self.subTest(streams=num):
                requests = streams(num, max_new=80, seed=num)
                ring, batches = self.check(requests, accuracy=0.8, seed=num)
                self._assert_even(ring, batches, num)
                if num > 1:
                    self.assertGreater(ring.stages[0].even_seating.num_refused, 0)

    def test_streams_that_arrive_at_random_rounds(self):
        for seed in range(8):
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                requests = streams(8, max_new=120, seed=seed)
                for r in requests:
                    r["arrival"] = rng.randrange(1, 25)
                ring, batches = self.check(requests, accuracy=0.8, seed=seed)
                self._assert_even(ring, batches, 8)

    def test_the_switch_flipped_in_a_running_pipeline(self):
        """Every stage flips in the round that brings the request to: the ones
        that sit stay, the next ones fill the other micro-batches."""
        requests = streams(9, max_new=120, seed=3)
        ring, batches = self.check(requests, accuracy=0.8, seed=3, seated_from=11)
        self.assertEqual(self.sizes(batches), [4, 3, 2])
        self.assertGreater(len(ring.stages[0].even_seating.decisions), 0)

    def test_two_long_prompts_among_the_streams(self):
        """The micro-batch that runs a prompt's last chunk keeps the request: it
        is one that held the fewest."""
        # The second prompt follows the first one's last chunk by 17 to 19 rounds:
        # after 18 its own comes up in the micro-batch the first one joined.
        parked = []
        for slots, chunks in ((1, 17), (1, 18), (1, 19), (0, 18)):
            with self.subTest(accept_first_slots=slots, chunks=chunks):
                requests = streams(6, max_new=150) + [
                    long_prompt("long", prompt_len=200, arrival=30),
                    long_prompt("long2", prompt_len=chunks * CHUNK, arrival=32, seed=2),
                ]
                ring, batches = self.check(
                    requests, accuracy=0.8, seed=3, accept_first_slots=slots
                )
                self._assert_even(ring, batches, 8)
                self.assertIn("P", {kind for _, _, kind, _ in batches})
                # The round after its last middle chunk decoded instead.
                last = batches.index(next(b for b in batches[::-1] if b[2] == "L"))
                parked.append(batches[last - 1][2] == "D")
        self.assertEqual(parked, [False, True, False, True])

    def test_aborts_and_finishes_leave_places_that_the_next_ones_take(self):
        requests = streams(9, max_new=40, seed=5) + [
            long_prompt("long", prompt_len=160, arrival=60),
            *(
                {**r, "rid": f"late{i}", "arrival": 90 + 7 * i}
                for i, r in enumerate(streams(6, max_new=50, seed=6))
            ),
        ]
        ring, _ = self.check(
            requests,
            accuracy=0.7,
            seed=4,
            aborts={"s1": 45, "s4": 50, "s7": 95},
            aborted=("s1", "s4", "s7"),
        )
        for _, counts, seating, round_ in ring.stages[0].even_seating.decisions:
            # Whoever was seated sat down in a micro-batch that held the fewest.
            if seating.waiting and not round_["chunk_pending"]:
                self.assertEqual(counts[round_["slot"]], min(counts))

    def test_more_streams_than_places(self):
        """Past the hold the rule is the one without the switch, and all finish."""
        requests = streams(30, max_new=60, every=1, seed=7)
        self.check(requests, accuracy=0.8, seed=8)

    def test_the_draft_switch_in_auto_with_a_poor_draft(self):
        requests = streams(8, max_new=90, seed=11) + [
            long_prompt("long", prompt_len=120, arrival=35, seed=12)
        ]
        self.check(
            requests,
            accuracy=0.3,
            seed=4,
            mode="auto",
            breakeven=[(1, 2.0), (2, 2.65), (9, 2.76), (25, 3.59)],
        )

    def test_a_stage_that_counts_one_request_too_many_is_caught(self):
        """The control: with one stage a request off, the stages part ways (a
        batch on another batch's rows, a wait for a message that never comes, or
        different batches), and the checks above fail."""
        run = dict(accuracy=0.8, seed=9, timeout=5.0)
        self.check(streams(5, max_new=60), **run)
        for rank in range(PP):
            with self.subTest(stage=rank), self.assertRaises(Exception):
                self.check(streams(5, max_new=60), miscounting_stage=rank, **run)


if __name__ == "__main__":
    unittest.main()
