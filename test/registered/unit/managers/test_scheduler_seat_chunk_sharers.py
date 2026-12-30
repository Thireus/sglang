"""Seats beside a chunk (SGLANG_PP_SEAT_CHUNK_SHARERS).

With --prefill-chunk-share-min-tokens short prompts may join the chunks of a long
one. The even seating hands the first seat of a round to the request between two
chunks, whatever chunk comes next, so a short prompt that waits alone gets none until
the long one is read. With the switch a chunk that cannot be the last one reserves no
seat. These tests run the real prefill pass, chunk planner and PrefillAdder on the
CPU, and hold the switch off to the decisions of the even seating alone.
"""

import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import test_scheduler_even_seating as even
import test_scheduler_pp_chunked_cap as chunked_cap

from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import SetInternalStateReq
from sglang.srt.managers.schedule_policies.planner import SchedulePlanner
from sglang.srt.managers.scheduler_components import even_seating
from sglang.srt.managers.scheduler_components.even_seating import (
    SEAT_CHUNK_SHARERS_ENV,
    EvenSeating,
    next_chunk_may_be_last,
    set_even_seating,
    set_seat_chunk_sharers,
)
from sglang.srt.managers.scheduler_components.internal_state import (
    SchedulerInternalStateController,
)
from sglang.srt.managers.scheduler_components.request_list import move

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

CAP, CHUNK, HOLD, PAGE = even.CAP, even.CHUNK, even.HOLD, chunked_cap.PAGE
FLOOR = 256
LOOP = chunked_cap.NUM_MICRO_BATCHES


class _Short(chunked_cap._PriorityReq):
    """A waiting prompt, nothing of it cached."""

    def __init__(self, rid, prompt_len=400):
        super().__init__(rid, prompt_len=prompt_len, holds_row=False)
        self.origin_input_ids = self.full_untruncated_fill_ids
        self.num_matched_prefix_tokens = 0
        self.window_host_hit_lengths = {}

    def init_next_round_input(self, tree_cache=None, **kwargs):
        self.next_round_inputs += 1


class TestDecide(unittest.TestCase):
    def _decide(self, seating, slot, counts, waiting, *, chunk=True, needs=False):
        return seating.decide(
            slot=slot,
            counts=counts,
            waiting=waiting,
            chunk_pending=chunk,
            cap=CAP,
            hold=HOLD,
            chunk_needs_seat=needs,
        )

    def test_a_chunk_that_needs_no_seat_leaves_the_waiting_ones_theirs(self):
        rng = random.Random(0)
        for case in range(2000):
            counts = [rng.randint(0, CAP) for _ in range(LOOP)]
            waiting = rng.randint(1, 12)
            for slot in range(LOOP):
                with self.subTest(case=case, counts=counts, slot=slot):
                    got = self._decide(EvenSeating(), slot, counts, waiting)
                    if counts[slot] and CAP - counts[slot] < HOLD:
                        # The hold: nobody, also where every other one is closed.
                        self.assertEqual(got.waiting, 0)
                        continue
                    alone = self._decide(
                        EvenSeating(), slot, counts, waiting, chunk=False
                    )
                    self.assertEqual(got.waiting, alone.waiting)

    def test_past_the_patience_the_hold_stays(self):
        seating = EvenSeating()
        for rnd in range(40):  # no chunk is launched: no memory, say
            got = self._decide(seating, 0, (6, 0, 0), 2)
            self.assertEqual(got.waiting, 0)
        self.assertGreater(seating.num_past_patience, 0)

    def test_without_the_switch_the_decisions_are_the_even_seating_s(self):
        """The digest of 6000 rounds, taken before the switch existed."""
        rng = random.Random(142147)
        seating = EvenSeating()
        for _ in range(6000):
            counts = [rng.randint(0, CAP) for _ in range(LOOP)]
            seating.decide(
                slot=rng.randrange(LOOP),
                counts=counts,
                waiting=rng.choice((0, 1, 1, 2, 4, 8, 20)),
                chunk_pending=rng.random() < 0.6,
                cap=CAP,
                hold=rng.choice((1, HOLD)),
            )
            if rng.random() < 0.3:
                seating.note_prefill()
        self.assertEqual(
            (seating.num_decisions, seating.num_refused, seating.num_past_patience),
            (5640, 2109, 84),
        )
        self.assertEqual(f"{seating.digest:08x}", "2c61602b")


class _ShareCase(even._PassCase):
    """The prefill pass with chunk sharing: the planner, the floor, the expansion."""

    def _reading(self, sizes, waiting, *, on, chunks=100.0, share=FLOOR, even_on=True):
        """A long prompt between two chunks and ``waiting`` short ones."""
        req = chunked_cap._chunked(remaining=int(chunks * CHUNK))
        s = self._pipeline(sizes, chunked=req, on=even_on)
        s.tree_cache.staged_storage_prefix_end.return_value = 0
        s.schedule_planner = SchedulePlanner(
            "fcfs",
            s.tree_cache,
            False,
            False,
            False,
            prefill_chunk_share_min_tokens=share,
        )
        # Nothing is cached, and the queue is in order.
        s.schedule_planner._match_for_ranking = lambda r, token_ids=None: None
        s.schedule_planner.calc_priority = lambda queue, *a, **k: list(queue)
        if even_on:
            s.even_seating.seat_chunk_sharers = on
        move(waiting, s.waiting_queue)
        return s, req

    def _drive(self, s, req, rounds):
        """Requests seated a round, and the long prompt's tokens a round."""
        seated, read = [], []
        for rnd in range(rounds):
            before = req.prefix_len
            seated.append(self._round(s, rnd % LOOP))
            read.append(req.extend_end - before)
            req.prefix_len = req.extend_end  # the stash before the next round
        return seated, read


class TestSharingAPass(_ShareCase):
    SIZES = ([0, 0, 0], [1, 0, 0], [3, 3, 3], [5, 5, 5])

    def test_one_short_prompt_during_a_long_read(self):
        for sizes in self.SIZES:
            for on in (False, True):
                with self.subTest(sizes=sizes, on=on):
                    s, req = self._reading(list(sizes), [_Short("w")], on=on)
                    seated, read = self._drive(s, req, 4 * LOOP)
                    if not on:
                        self.assertEqual(sum(seated), 0)
                        self.assertEqual(read, [CHUNK] * len(read))
                        continue
                    self.assertEqual(sum(seated), 1)
                    rnd = seated.index(1)
                    self.assertLess(rnd, LOOP)
                    self.assertEqual(sizes[rnd], min(sizes))
                    # It takes whole pages of the chunk, the long prompt the rest.
                    paid = [CHUNK] * len(read)
                    paid[rnd] = CHUNK - 2 * PAGE
                    self.assertEqual(read, paid)

    def test_four_and_eight_short_prompts(self):
        for waiting, off_total in ((4, 3), (8, 6)):
            for on, want in ((False, off_total), (True, waiting)):
                with self.subTest(waiting=waiting, on=on):
                    reqs = [_Short(f"w{i}") for i in range(waiting)]
                    s, req = self._reading([0, 0, 0], reqs, on=on)
                    seated, _ = self._drive(s, req, 4 * LOOP)
                    self.assertEqual(sum(seated), want)
                    sizes = self._sizes(s)
                    self.assertLessEqual(max(sizes) - min(sizes), 1)

    def test_a_prompt_longer_than_the_room_still_waits(self):
        room = CHUNK - FLOOR
        for length, want in ((room, 1), (room + 1, 0)):
            with self.subTest(length=length):
                s, req = self._reading([0, 0, 0], [_Short("w", length)], on=True)
                seated, read = self._drive(s, req, LOOP)
                self.assertEqual(sum(seated), want)
                self.assertEqual(read[0], FLOOR if want else CHUNK)

    def test_the_hold_keeps_its_micro_batches_closed(self):
        # Every one of them under the hold: without the switch the pass, which asks
        # no hold while a chunk is pending, lets the short prompt in.
        for on, want in ((False, 1), (True, 0)):
            with self.subTest(on=on):
                s, req = self._reading([7, 7, 7], [_Short("w")], on=on)
                seated, read = self._drive(s, req, 2 * LOOP)
                self.assertEqual(sum(seated), want)
        # One is open: that one takes it.
        s, req = self._reading([8, 5, 8], [_Short("w")], on=True)
        self.assertEqual(self._drive(s, req, LOOP)[0], [0, 1, 0])

    def test_the_last_chunk_keeps_its_seat_and_the_read_ends(self):
        # Two chunks and a bit: the short prompt sits, then the long one joins the
        # micro-batch that holds the fewest.
        s, req = self._reading([1, 0, 0], [_Short("w")], on=True, chunks=2.5)
        self._drive(s, req, 3 * LOOP)
        self.assertIsNone(s.chunked_req)
        self.assertEqual(self._sizes(s), [1, 1, 1])

    def test_a_chunk_that_may_be_the_last_reserves_as_without_the_switch(self):
        for remaining in (1, PAGE, CHUNK):
            with self.subTest(remaining=remaining):
                s, req = self._reading([0, 0, 0], [], on=True, chunks=remaining / CHUNK)
                self.assertTrue(next_chunk_may_be_last(s))
        s, req = self._reading([0, 0, 0], [], on=True, chunks=(CHUNK + 1) / CHUNK)
        self.assertFalse(next_chunk_may_be_last(s))
        for name, value in (("dynamic_chunk_sizer", object()),):
            with patch.object(s, name, value):
                self.assertTrue(next_chunk_may_be_last(s))
        req.pp_linker_verdict_pending = True
        self.assertTrue(next_chunk_may_be_last(s))

    def test_with_the_switch_off_what_is_left_of_the_prompt_is_not_read(self):
        s, req = self._reading([0, 0, 0], [_Short("w")], on=False)
        with patch.object(
            even_seating, "next_chunk_may_be_last", side_effect=AssertionError
        ):
            self._drive(s, req, LOOP)

    def test_without_sharing_the_switch_changes_no_batch(self):
        for sizes in self.SIZES:
            for waiting in (1, 4, 8):
                runs = []
                for on in (False, True):
                    reqs = [_Short(f"w{i}") for i in range(waiting)]
                    s, req = self._reading(
                        list(sizes), reqs, on=on, chunks=7.5, share=0
                    )
                    runs.append((self._drive(s, req, 6 * LOOP), self._sizes(s)))
                with self.subTest(sizes=sizes, waiting=waiting):
                    self.assertEqual(runs[0], runs[1])


class TestSwitch(CustomTestCase):
    def setUp(self):
        even.TestSwitch.setUp(self)
        self.s.schedule_planner = SimpleNamespace(shares_chunks=True)

    def _update(self, **server_args):
        controller = SchedulerInternalStateController(self.s, record_step_time=False)
        return controller.set_internal_state(
            SetInternalStateReq(server_args=server_args)
        ).updated

    def _launch(self):
        with self.assertLogs(even_seating.__name__, level="INFO") as logs:
            set_even_seating(self.s, True)
        return logs.output[-1]

    def test_off_unless_asked_for(self):
        self.assertFalse(envs.SGLANG_PP_SEAT_CHUNK_SHARERS.get())
        self.assertEqual(envs.SGLANG_PP_SEAT_CHUNK_SHARERS.name, SEAT_CHUNK_SHARERS_ENV)
        self.assertFalse(EvenSeating().seat_chunk_sharers)
        self.assertIn("Seats beside a chunk: off", self._launch())
        self.assertFalse(self.s.even_seating.seat_chunk_sharers)

    def test_the_launch_says_on(self):
        with envs.SGLANG_PP_SEAT_CHUNK_SHARERS.override(True):
            self.assertIn("Seats beside a chunk: on", self._launch())
        self.assertTrue(self.s.even_seating.seat_chunk_sharers)

    def test_a_launch_where_it_does_nothing_says_why(self):
        with self.assertLogs(even_seating.__name__, level="WARNING") as logs:
            set_seat_chunk_sharers(self.s, True)
        self.assertIn("SGLANG_PP_EVEN_SEATING, which is off", logs.output[0])
        self.s.schedule_planner.shares_chunks = False
        with envs.SGLANG_PP_SEAT_CHUNK_SHARERS.override(True):
            line = self._launch()
        self.assertIn(f"off, {SEAT_CHUNK_SHARERS_ENV} ignored", line)
        self.assertIn("--prefill-chunk-share-min-tokens", line)
        self.assertFalse(self.s.even_seating.seat_chunk_sharers)

    def test_a_running_engine_flips_it(self):
        self.assertFalse(self._update(pp_seat_chunk_sharers=1))
        self._launch()
        seating = self.s.even_seating
        for value in (1, 0, 1):
            self.assertTrue(self._update(pp_seat_chunk_sharers=value))
            # The rounds and the digest go on: only the rule changed.
            self.assertIs(self.s.even_seating, seating)
            self.assertEqual(seating.seat_chunk_sharers, bool(value))
        for value in (2, -1, 0.5, None):
            self.assertFalse(self._update(pp_seat_chunk_sharers=value))
        self.assertTrue(seating.seat_chunk_sharers)
        self.s.schedule_planner.shares_chunks = False
        self.assertFalse(self._update(pp_seat_chunk_sharers=1))

    def test_the_planner_says_whether_chunks_are_shared(self):
        cache = chunked_cap._tree_cache()
        for policy, tokens, want in (
            ("fcfs", 0, False),
            ("fcfs", FLOOR, True),
            ("shortest-prefill-first", 0, True),
        ):
            planner = SchedulePlanner(
                policy,
                cache,
                False,
                False,
                False,
                prefill_chunk_share_min_tokens=tokens,
            )
            self.assertEqual(planner.shares_chunks, want)


if __name__ == "__main__":
    unittest.main()
