"""Even seating over the pipeline's micro-batches (SGLANG_PP_EVEN_SEATING).

A waiting request joins the micro-batch that holds the fewest requests instead of
the one being served. These tests cover the rule alone, who counts as seated, and
the real prefill pass on the CPU: which micro-batch admits, that a refusal does
not mark it full, and that the last chunk of a long prompt chooses too.
"""

import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

# The stub scheduler over the real prefill pass, and its requests.
import test_scheduler_pp_chunked_cap as chunked_cap

from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import SetInternalStateReq
from sglang.srt.managers.min_free_slots_delayer import MinFreeSlotsDelayer
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components import even_seating
from sglang.srt.managers.scheduler_components.even_seating import (
    EVEN_SEATING_ENV,
    LOG_EVERY_DECISIONS,
    PATIENCE_PASSES,
    EvenSeating,
    even_seating_refusal,
    seated_counts,
    seats,
    set_even_seating,
)
from sglang.srt.managers.scheduler_components.internal_state import (
    SchedulerInternalStateController,
)
from sglang.srt.managers.scheduler_components.request_list import move
from sglang.srt.model_executor.forward_mode import ForwardMode

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

CAP = chunked_cap.CAP
CHUNK = chunked_cap.CHUNK
HOLD = 4
SEATING_LOGGER = even_seating.__name__


class TestSeats(unittest.TestCase):
    """The rule alone."""

    def test_fixed_cases(self):
        for counts, slot, waiting, want in (
            # An empty pipeline: the served micro-batch wins the ties.
            ((0, 0, 0), 0, 1, 1),
            ((0, 0, 0), 2, 2, 1),
            ((0, 0, 0), 0, 8, 3),
            ((3, 0, 0), 1, 5, 3),
            ((3, 3, 0), 2, 2, 2),
            # One stream decodes: the next one goes beside it, not on top.
            ((1, 0, 0), 0, 1, 0),
            ((1, 0, 0), 0, 3, 1),
            ((1, 0, 0), 2, 1, 1),
            ((2, 1, 1), 0, 2, 0),
            ((2, 1, 1), 1, 2, 1),
            # A departure left a hole: only it is filled.
            ((3, 1, 3), 0, 1, 0),
            ((3, 1, 3), 1, 3, 3),
            # Under the hold a micro-batch is closed, however few the others hold.
            ((6, 5, 8), 0, 2, 0),
            ((6, 5, 8), 1, 4, 4),
            ((6, 7, 8), 0, 3, 3),  # nobody is open: the caller's hold refuses
            # Two are open: they share, up to the cap.
            ((5, 5, 9), 0, 3, 2),
            ((5, 5, 9), 0, 50, 4),
            ((0, 0, 0), 0, 0, 0),
        ):
            with self.subTest(counts=counts, slot=slot, waiting=waiting):
                self.assertEqual(seats(counts, slot, waiting, CAP, HOLD), want)

    def test_random_cases(self):
        rng = random.Random(0)
        for case in range(1000):
            num_slots = rng.randint(1, 5)
            cap = rng.randint(1, 12)
            hold = rng.randint(1, cap)
            counts = [rng.randint(0, cap) for _ in range(num_slots)]
            waiting = rng.randint(1, 40)
            with self.subTest(case=case, counts=counts, cap=cap, hold=hold):
                admits = [n == 0 or cap - n >= hold for n in counts]
                for slot in range(num_slots):
                    got = seats(counts, slot, waiting, cap, hold)
                    if sum(admits) - admits[slot] == 0:
                        # No other micro-batch admits: the rule without the switch.
                        self.assertEqual(got, waiting)
                        continue
                    self.assertTrue(0 <= got <= waiting)
                    self.assertLessEqual(counts[slot] + got, cap)
                    if not admits[slot]:
                        self.assertEqual(got, 0)
                    elif counts[slot] == min(counts) < cap:
                        self.assertGreater(got, 0, "the emptiest one was refused")

    def test_one_pass_seats_everybody_evenly(self):
        rng = random.Random(1)
        for case in range(1000):
            counts = [rng.randint(0, CAP) for _ in range(3)]
            left = waiting = rng.randint(1, 12)
            held = list(counts)
            with self.subTest(case=case, counts=counts, waiting=waiting):
                for slot in range(3):
                    if held[slot] and CAP - held[slot] < HOLD:
                        continue
                    took = min(seats(held, slot, left, CAP, HOLD), CAP - held[slot])
                    held[slot] += took
                    left -= took
                admitting = [n for n in held if n == 0 or CAP - n >= HOLD]
                if admitting:
                    self.assertEqual(left, 0)
                    for before, after in zip(counts, held):
                        if after > before:
                            self.assertLessEqual(after - min(admitting), 1)


def _req(rid, owner=None):
    req = chunked_cap._Req(rid)
    if owner is not None:
        move([req], owner)
    return req


class TestWhoIsSeated(CustomTestCase):
    def setUp(self):
        chunked_cap.TestScheduler.setUp(self)
        self.s = chunked_cap.TestScheduler._scheduler(self, None)

    def _batch(self, *reqs, mode=ForwardMode.DECODE, chunked_req=None):
        batch = ScheduleBatch(reqs=list(reqs), chunked_req=chunked_req)
        batch.forward_mode = mode
        return batch

    def test_requests_are_counted_once_where_they_sit(self):
        running, launched = self.s.running_reqs, self.s.prefill_launched_reqs
        a, b, c, d = (_req(rid, running) for rid in "abcd")
        first = _req("first", launched)
        last = _req("last", launched)
        chunked = _req("chunked", self.s.chunked_reqs)
        ended = _req("ended")
        retracted = _req("retracted", self.s.waiting_queue)
        extend = ForwardMode.EXTEND

        # 0 is served: its last prefill is merged, its own entries are stale.
        merged = self._batch(a, b, ended)
        # 1: a prefill in flight, its first requests and a middle chunk.
        in_flight = self._batch(first, chunked, mode=extend, chunked_req=chunked)
        # 2: a last chunk processed and not merged; the batch once ran its middle
        # chunk, so it still names the request, which sits in it all the same.
        slot2 = self._batch(d, last, chunked_req=last)
        counts = seated_counts(
            0,
            merged,
            [self._batch(a), self._batch(c, ended, retracted), slot2],
            (
                [self._batch(a, first), in_flight, slot2],
                [self._batch(b, mode=extend), None, self._batch(last, mode=extend)],
            ),
        )
        self.assertEqual(counts, [2, 2, 2])

    def test_a_middle_chunk_of_a_seated_request_is_not_a_second_seat(self):
        # Its last chunk runs in 1; 0 and 2 still hold the batches of its middle
        # chunks.
        req = _req("long", self.s.prefill_launched_reqs)
        middle = [
            self._batch(req, mode=ForwardMode.EXTEND, chunked_req=req) for _ in range(2)
        ]
        last = self._batch(req, mode=ForwardMode.EXTEND)
        empty = [ScheduleBatch(reqs=[]) for _ in range(3)]
        counts = seated_counts(
            0, empty[0], empty, ([middle[0], last, middle[1]], [None, None, None])
        )
        self.assertEqual(counts, [0, 1, 0])


class TestDecide(unittest.TestCase):
    def _decide(self, seating, slot, counts=(2, 0, 0), waiting=1, chunk=False):
        return seating.decide(
            slot=slot,
            counts=counts,
            waiting=waiting,
            chunk_pending=chunk,
            cap=CAP,
            hold=HOLD,
        )

    def test_nobody_is_refused_past_the_patience(self):
        # The emptiest micro-batch never takes them (no memory, say).
        seating = EvenSeating()
        patience = PATIENCE_PASSES * 3
        refused = 0
        for rnd in range(3 * patience):
            slot = rnd % 3
            got = self._decide(seating, slot, counts=(2, 0, 2))
            if slot != 1 and not got.waiting:
                refused += 1
                self.assertEqual(seating.num_past_patience, 0)
        self.assertEqual(refused, patience)
        self.assertEqual(seating.num_refused, patience)
        # From there on every round admits as without the switch ...
        self.assertEqual(self._decide(seating, 0, waiting=7).waiting, 7)
        # ... until a prefill is launched, or nobody waits.
        seating.note_prefill()
        self.assertEqual(self._decide(seating, 0).waiting, 0)

        for rnd in range(patience):
            self._decide(seating, 0)
        self.assertEqual(self._decide(seating, 0).waiting, 1)
        self._decide(seating, 0, waiting=0)
        self.assertEqual(self._decide(seating, 0).waiting, 0)

    def test_the_request_between_two_chunks_is_handed_its_seat_first(self):
        seating = EvenSeating()
        got = self._decide(seating, 1, counts=(1, 0, 0), waiting=2, chunk=True)
        self.assertEqual((got.last_chunk, got.waiting), (True, 1))
        got = self._decide(seating, 1, counts=(0, 1, 1), waiting=2, chunk=True)
        self.assertEqual((got.last_chunk, got.waiting), (False, 1))
        # With one micro-batch open, all of them may come.
        got = self._decide(seating, 1, counts=(6, 5, 7), waiting=2, chunk=True)
        self.assertEqual((got.last_chunk, got.waiting), (True, 2))

    def test_equal_decisions_have_equal_digests(self):
        def run(counts, rounds=LOG_EVERY_DECISIONS):
            seating = EvenSeating()
            with self.assertLogs(SEATING_LOGGER, level="INFO") as logs:
                for rnd in range(rounds):
                    self._decide(seating, rnd % 3, counts=counts)
                    seating.note_prefill()
            self.assertEqual(len(logs.output), 1)
            return seating.digest, logs.output[0]

        self.assertEqual(run((2, 0, 0)), run((2, 0, 0)))
        self.assertNotEqual(run((2, 0, 0)), run((2, 1, 0)))


class _PassCase(CustomTestCase):
    """The real ``_get_new_batch_prefill_raw``, one pass a micro-batch in turn."""

    def setUp(self):
        chunked_cap.TestScheduler.setUp(self)

    def _pipeline(self, sizes, *, waiting=0, chunked=None, on=True, hold=HOLD):
        s = chunked_cap.TestScheduler._scheduler(
            self,
            chunked,
            waiting=[
                chunked_cap._WaitingReq(f"w{i}", holds_row=False)
                for i in range(waiting)
            ],
        )
        if chunked is None:
            s._create_prefill_adder = lambda **kwargs: chunked_cap._AdmitAdder()
        s.enable_unified_cache_external_linker = False
        s.req_to_token_pool = SimpleNamespace(available_size=lambda: 64)
        s.min_free_slots_delayer = MinFreeSlotsDelayer(hold) if hold else None
        s.running_mbs = [
            ScheduleBatch(reqs=[_req(f"r{i}-{j}", s.running_reqs) for j in range(size)])
            for i, size in enumerate(sizes)
        ]
        s.mbs = [None] * len(sizes)
        s.last_mbs = [None] * len(sizes)
        s.even_seating = EvenSeating() if on else None
        return s

    def _round(self, s, slot):
        """One pass; what it launches joins the micro-batch at once."""
        s.running_batch = s.running_mbs[slot]
        built = chunked_cap.TestScheduler._pass(self, s, s.running_batch) or []
        joined = [req for req in built if req is not s.chunked_req]
        s.running_batch.reqs.extend(joined)
        return len(joined)

    @staticmethod
    def _sizes(s):
        return [len(batch.reqs) for batch in s.running_mbs]


class TestAdmission(_PassCase):
    def test_eight_prompts_at_once(self):
        off = self._pipeline([0, 0, 0], waiting=8, on=False)
        self.assertEqual([self._round(off, slot) for slot in range(3)], [8, 0, 0])

        on = self._pipeline([0, 0, 0], waiting=8)
        self.assertEqual([self._round(on, slot) for slot in range(3)], [3, 3, 2])

    def test_a_refusal_does_not_mark_the_micro_batch_full(self):
        s = self._pipeline([2, 0, 1], waiting=1)
        self.assertEqual(self._round(s, 0), 0)
        self.assertFalse(s.running_mbs[0].batch_is_full)
        self.assertEqual(self._round(s, 1), 1)
        self.assertEqual(self._sizes(s), [2, 1, 1])
        self.assertFalse(any(batch.batch_is_full for batch in s.running_mbs))
        # The next one finds the first micro-batch served and equal to the others.
        s.running_mbs[0].reqs.pop()
        move([chunked_cap._WaitingReq("next", holds_row=False)], s.waiting_queue)
        self.assertEqual(self._round(s, 0), 1)

    def test_with_one_micro_batch_open_the_pass_is_the_one_without_the_switch(self):
        for sizes in ([6, 5, 9], [9, 8, 4], [6, 6, 0], [6, 7, 8], [9, 9, 9]):
            for waiting in (1, 3, 12):
                with self.subTest(sizes=sizes, waiting=waiting):
                    runs = []
                    for on in (False, True):
                        s = self._pipeline(sizes, waiting=waiting, on=on)
                        took = [self._round(s, slot) for slot in range(3)]
                        full = [batch.batch_is_full for batch in s.running_mbs]
                        runs.append((took, full, len(s.waiting_queue)))
                    self.assertEqual(runs[0], runs[1])

    def test_no_hold(self):
        s = self._pipeline([8, 8, 7], waiting=9, hold=None)
        self.assertEqual([self._round(s, slot) for slot in range(3)], [1, 1, 2])
        self.assertEqual(self._sizes(s), [CAP] * 3)

    def test_the_patience_ends_a_wait_for_a_micro_batch_that_admits_nobody(self):
        s = self._pipeline([2, 1, 2], waiting=1)
        s.running_mbs[1].batch_is_full = True  # a prompt found no memory in it
        took = [self._round(s, rnd % 3) for rnd in range(12)]
        self.assertEqual(sum(took), 1)
        # Two refusals a pass: the seventh would have been in round 9.
        self.assertEqual(took.index(1), 9)


class TestLastChunk(_PassCase):
    def _chunked(self, remaining=260):
        return chunked_cap._chunked(remaining=remaining)

    def test_it_waits_for_the_micro_batch_that_holds_the_fewest(self):
        for on, want in ((False, [3, 1, 2]), (True, [2, 2, 2])):
            with self.subTest(on=on):
                req = self._chunked()
                s = self._pipeline([2, 1, 2], chunked=req, on=on)
                for slot in range(2):
                    self._round(s, slot)
                self.assertIsNone(s.chunked_req)
                self.assertEqual(self._sizes(s), want)
                self.assertFalse(any(batch.batch_is_full for batch in s.running_mbs))
                if on:
                    self.assertEqual(s.even_seating.num_refused, 1)

    def test_a_middle_chunk_runs_in_any_micro_batch(self):
        req = self._chunked(remaining=3 * CHUNK)
        s = self._pipeline([3, 0, 0], chunked=req)
        s.running_batch = s.running_mbs[0]
        built = chunked_cap.TestScheduler._pass(self, s, s.running_batch)
        self.assertEqual(built, [req])
        self.assertIs(s.chunked_req, req)
        self.assertEqual(s.even_seating.num_refused, 0)

    def test_at_the_cap_the_micro_batch_is_marked_full_as_without_the_switch(self):
        req = self._chunked()
        s = self._pipeline([CAP, 1, 2], chunked=req)
        self.assertEqual(self._round(s, 0), 0)
        self.assertTrue(s.running_mbs[0].batch_is_full)
        self.assertEqual(self._round(s, 1), 1)

    def test_where_every_micro_batch_is_under_the_hold_it_takes_the_first_place(self):
        s = self._pipeline([8, 6, 7], chunked=self._chunked())
        self.assertEqual(self._round(s, 0), 1)


class TestSwitch(CustomTestCase):
    def setUp(self):
        self.s = SimpleNamespace(
            even_seating=None,
            require_mlp_sync=False,
            is_mixed_chunk=False,
            disaggregation_mode=even_seating.DisaggregationMode.NULL,
            enable_priority_preemption=False,
        )
        parallel = patch.object(
            even_seating, "get_parallel", lambda: SimpleNamespace(pp_size=self.pp_size)
        )
        self.pp_size = 3
        parallel.start()
        self.addCleanup(parallel.stop)

    def _update(self, value):
        controller = SchedulerInternalStateController(self.s, record_step_time=False)
        return controller.set_internal_state(
            SetInternalStateReq(server_args={"pp_even_seating": value})
        ).updated

    def test_off_unless_asked_for(self):
        self.assertFalse(envs.SGLANG_PP_EVEN_SEATING.get())
        self.assertEqual(envs.SGLANG_PP_EVEN_SEATING.name, EVEN_SEATING_ENV)
        self.assertIsNone(Scheduler.even_seating)

    def test_launches_that_cannot_seat_evenly_say_why(self):
        self.assertIsNone(even_seating_refusal(self.s))
        for name, value in (
            ("require_mlp_sync", True),
            ("is_mixed_chunk", True),
            ("disaggregation_mode", even_seating.DisaggregationMode.PREFILL),
            ("enable_priority_preemption", True),
        ):
            with self.subTest(launch=name), patch.object(self.s, name, value):
                self.assertIsInstance(even_seating_refusal(self.s), str)
        self.pp_size = 1
        with self.assertLogs(SEATING_LOGGER, level="WARNING") as logs:
            set_even_seating(self.s, True)
        self.assertIsNone(self.s.even_seating)
        self.assertIn(EVEN_SEATING_ENV, logs.output[0])

    def test_a_running_engine_flips_it(self):
        self.assertTrue(self._update(1))
        first = self.s.even_seating
        self.assertIsInstance(first, EvenSeating)
        with self.assertLogs(SEATING_LOGGER, level="INFO") as logs:
            self.assertTrue(self._update(0))
        self.assertIsNone(self.s.even_seating)
        self.assertIn("digest 00000000", logs.output[0])
        self.assertTrue(logs.output[1].endswith("Even seating: off"))

    def test_a_running_engine_refuses_what_it_cannot_do(self):
        for value in (2, -1, 0.5, None):
            with self.subTest(value=value):
                self.assertFalse(self._update(value))
        self.pp_size = 1
        self.assertFalse(self._update(1))
        self.assertTrue(self._update(0))
        self.assertIsNone(self.s.even_seating)


if __name__ == "__main__":
    unittest.main()
