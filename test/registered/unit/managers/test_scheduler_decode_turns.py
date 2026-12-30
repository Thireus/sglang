"""Decode turns between prefill batches (SGLANG_PREFILL_DECODE_TURN_TOKENS).

The scheduler runs prefill first: while a long prompt is prefilled chunk by
chunk no running request decodes. With a budget of N prefill tokens a running
batch takes one scheduling round to decode once N prefill tokens were launched
since its last decode round. These tests drive the real scheduling function over
the real prefill pass on the CPU: the rounds that turn to decode, how long a
running batch waits, and that the chunks of the prompt are the ones the
scheduler cuts without the switch.
"""

import unittest
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

# The stub scheduler over the real prefill pass, and its requests.
import test_scheduler_pp_chunked_cap as chunked_cap

from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import SetInternalStateReq
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.decode_turns import (
    DECODE_TURN_TOKENS_ENV,
    LOG_EVERY_TURNS,
    PrefillDecodeTurns,
    build_decode_turns,
    decode_turns_refusal,
    read_decode_turn_tokens,
)
from sglang.srt.managers.scheduler_components.internal_state import (
    SchedulerInternalStateController,
)
from sglang.srt.managers.scheduler_components.request_list import move

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

CHUNK = chunked_cap.CHUNK
TURNS_LOGGER = "sglang.srt.managers.scheduler_components.decode_turns"
# A launch that takes turns, as the refusal reads it.
PLAIN_LAUNCH = dict(
    require_mlp_sync=False,
    is_mixed_chunk=False,
    disaggregated=False,
    prefill_decode_interval=False,
)


class TestReadDecodeTurnTokens(unittest.TestCase):
    def _read(self, raw):
        with envs.SGLANG_PREFILL_DECODE_TURN_TOKENS.override(raw):
            return read_decode_turn_tokens()

    def test_the_settings_object_declares_the_variable(self):
        self.assertEqual(
            envs.SGLANG_PREFILL_DECODE_TURN_TOKENS.name, DECODE_TURN_TOKENS_ENV
        )

    def test_unset_or_zero_is_off(self):
        with patch.dict("os.environ"):
            envs.SGLANG_PREFILL_DECODE_TURN_TOKENS.clear()
            self.assertEqual(read_decode_turn_tokens(), 0)
        self.assertEqual(self._read(""), 0)
        self.assertEqual(self._read("0"), 0)

    def test_a_whole_number_is_the_budget(self):
        self.assertEqual(self._read("32768"), 32768)
        self.assertEqual(self._read(" 1 "), 1)
        self.assertEqual(self._read(4096), 4096)

    def test_anything_else_stops_the_launch(self):
        for raw in ("on", "-1", "1.5", "32k", "1e4", "0x10"):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError) as refused:
                    self._read(raw)
                self.assertIn(DECODE_TURN_TOKENS_ENV, str(refused.exception))


class TestDecodeTurnsRefusal(unittest.TestCase):
    def test_plain_tp_and_pipeline_launches_take_turns(self):
        self.assertIsNone(decode_turns_refusal(**PLAIN_LAUNCH))

    def test_launches_that_cannot_take_turns_say_why(self):
        for name in PLAIN_LAUNCH:
            with self.subTest(launch=name):
                refusal = decode_turns_refusal(**{**PLAIN_LAUNCH, name: True})
                self.assertIsInstance(refusal, str)

    def test_upstreams_interval_is_named_in_its_refusal(self):
        refusal = decode_turns_refusal(
            **{**PLAIN_LAUNCH, "prefill_decode_interval": True}
        )
        self.assertIn("--prefill-decode-interval", refusal)


class TestPrefillDecodeTurns(unittest.TestCase):
    """The rule alone: rounds in, turns out."""

    def _due(self, turns, tokens, slot=0, decodes=True, pending=True, num_slots=1):
        return turns.due(
            slot,
            decodes=decodes,
            prefill_pending=pending,
            prefill_tokens=tokens,
            num_slots=num_slots,
        )

    def test_a_budget_below_one_token_is_refused(self):
        for budget in (0, -1):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                PrefillDecodeTurns(budget)

    def test_no_turn_before_the_budget_and_one_at_it(self):
        turns = PrefillDecodeTurns(8192)
        self.assertFalse(self._due(turns, 0))
        self.assertFalse(self._due(turns, 2048))
        self.assertFalse(self._due(turns, 8191))
        self.assertTrue(self._due(turns, 8192))
        self.assertEqual(turns.num_turns, 1)
        # The turn spent what was owed: the next one is a budget later.
        self.assertFalse(self._due(turns, 8192))
        self.assertFalse(self._due(turns, 16383))
        self.assertTrue(self._due(turns, 16384))
        self.assertEqual(turns.num_turns, 2)

    def test_a_batch_that_holds_nothing_to_decode_never_turns(self):
        turns = PrefillDecodeTurns(4096)
        for tokens in range(0, 100_000, 2048):
            self.assertFalse(self._due(turns, tokens, decodes=False))
        self.assertEqual(turns.num_turns, 0)
        # Requests that join it have waited from the last round it was empty.
        self.assertEqual(turns.owed(0, 100_000), 100_000 - 98_304)
        self.assertFalse(self._due(turns, 100_000))
        self.assertTrue(self._due(turns, 98_304 + 4096))

    def test_no_turn_without_a_prefill_to_hold_back(self):
        turns = PrefillDecodeTurns(4096)
        self.assertFalse(self._due(turns, 0))
        self.assertFalse(self._due(turns, 50_000, pending=False))
        self.assertEqual(turns.num_turns, 0)

    def test_a_decode_round_of_its_own_resets_the_wait(self):
        turns = PrefillDecodeTurns(4096)
        self.assertFalse(self._due(turns, 0))
        turns.note_decode(0, 4000)
        self.assertEqual(turns.owed(0, 6000), 2000)
        self.assertFalse(self._due(turns, 6000))
        self.assertTrue(self._due(turns, 8096))

    def test_pipeline_slots_that_owe_together_turn_on_separate_passes(self):
        # Three micro-batches decode, then a long prompt arrives: they all owe a
        # turn at the same round. One turn among the batches in flight: the
        # others take theirs on later passes, never two within three rounds.
        turns = PrefillDecodeTurns(4096)
        tokens = 0
        for slot in range(3):
            self.assertFalse(self._due(turns, tokens, slot=slot, num_slots=3))
        took = []
        for rnd in range(3, 40):
            slot = rnd % 3
            if self._due(turns, tokens, slot=slot, num_slots=3):
                took.append((rnd, slot))
            else:
                tokens += CHUNK  # the round prefills a chunk
            if len(took) == 3:
                break
        self.assertEqual([slot for _, slot in took], [2, 0, 1])
        rounds = [rnd for rnd, _ in took]
        self.assertEqual([b - a for a, b in zip(rounds, rounds[1:])], [4, 4])

    def test_a_budget_below_one_pass_of_chunks_still_serves_every_slot(self):
        # Every slot owes a turn at each of its rounds: the turns still go
        # round the slots, one every four rounds.
        turns = PrefillDecodeTurns(1)
        tokens = 0
        for slot in range(3):
            self.assertFalse(self._due(turns, tokens, slot=slot, num_slots=3))
        took = []
        for rnd in range(3, 63):
            slot = rnd % 3
            if self._due(turns, tokens, slot=slot, num_slots=3):
                took.append((rnd, slot))
            else:
                tokens += CHUNK
        slots = [slot for _, slot in took]
        self.assertEqual(slots[:6], [1, 2, 0, 1, 2, 0])
        self.assertEqual({slots.count(slot) for slot in range(3)}, {5})
        rounds = [rnd for rnd, _ in took]
        self.assertEqual({b - a for a, b in zip(rounds, rounds[1:])}, {4})


class TestTurnCountInTheLog(unittest.TestCase):
    """The count a rank or a stage logs of the turns it took. Their lines are
    held against one another (test_pp_decode_turns_ring.py does it on the
    pipeline loop); the rule reads none of it."""

    def _prefill(self, turns, *, chunks, tokens=0, num_slots=3):
        """The rounds of a prefill of ``chunks`` chunks over decoding slots,
        then one round with nothing pending; returns the token count."""
        rnd = 0
        while chunks:
            took = turns.due(
                rnd % num_slots,
                decodes=True,
                prefill_pending=True,
                prefill_tokens=tokens,
                num_slots=num_slots,
            )
            if not took:
                tokens += CHUNK
                chunks -= 1
            rnd += 1
        turns.due(
            rnd % num_slots,
            decodes=True,
            prefill_pending=False,
            prefill_tokens=tokens,
            num_slots=num_slots,
        )
        return tokens

    def test_a_prefill_that_took_turns_logs_its_count_when_it_ends(self):
        turns = PrefillDecodeTurns(4 * CHUNK)
        with self.assertLogs(TURNS_LOGGER, level="INFO") as logs:
            tokens = self._prefill(turns, chunks=40)

        took = turns.num_turns
        self.assertGreater(took, 0)
        self.assertEqual(len(logs.output), 1)
        self.assertIn(
            f"Decode turns: {took} turns in {40 + took} rounds, "
            f"{tokens} prefill tokens launched (the prefill ended); "
            f"{took} turns since the launch",
            logs.output[0],
        )

    def test_the_next_prefill_counts_from_its_own_start(self):
        turns = PrefillDecodeTurns(4 * CHUNK)
        with self.assertLogs(TURNS_LOGGER, level="INFO"):
            tokens = self._prefill(turns, chunks=40)
        first = turns.num_turns
        with self.assertLogs(TURNS_LOGGER, level="INFO") as logs:
            self._prefill(turns, chunks=20, tokens=tokens)

        second = turns.num_turns - first
        self.assertGreater(second, 0)
        self.assertEqual(len(logs.output), 1)
        self.assertIn(
            f"Decode turns: {second} turns in {20 + second} rounds, "
            f"{20 * CHUNK} prefill tokens launched (the prefill ended); "
            f"{first + second} turns since the launch",
            logs.output[0],
        )

    def test_a_prefill_that_took_no_turn_logs_nothing(self):
        turns = PrefillDecodeTurns(64 * CHUNK)
        with self.assertNoLogs(TURNS_LOGGER, level="INFO"):
            self._prefill(turns, chunks=40)
        self.assertEqual(turns.num_turns, 0)

    def test_a_prefill_that_goes_on_logs_every_so_many_turns(self):
        # Prompts that keep waiting never end the count: a line now and then.
        turns = PrefillDecodeTurns(1)
        with self.assertLogs(TURNS_LOGGER, level="INFO") as logs:
            self._prefill(turns, chunks=3 * (2 * LOG_EVERY_TURNS + 10))

        going = [line for line in logs.output if "(the prefill goes on)" in line]
        self.assertEqual(len(going), 2)
        self.assertEqual(turns.num_turns // LOG_EVERY_TURNS, 2)
        self.assertIn(f"Decode turns: {LOG_EVERY_TURNS} turns in ", going[0])
        self.assertIn(f"Decode turns: {2 * LOG_EVERY_TURNS} turns in ", going[1])
        self.assertEqual(sum("(the prefill ended)" in line for line in logs.output), 1)


class _Req(chunked_cap._Req):
    """A request as the whole scheduling round reads it: the stash of a chunk
    asks whether it finished and may enter the prefix cache."""

    skip_radix_cache_insert = False

    def init_next_round_input(self, tree_cache=None, **kwargs):
        pass

    def finished(self):
        return False


def _running(n):
    return ScheduleBatch(reqs=[_Req(f"running-{i}", prompt_len=1) for i in range(n)])


def _filter_reqs(batch, keep_indices=None, **kwargs):
    # Stub requests carry no tensors and none finishes: nothing to filter.
    pass


class _Rounds(CustomTestCase):
    """Scheduling rounds on the real ``get_next_batch_to_run`` and the real
    prefill pass, as the loops call them: one round a running batch, in turn."""

    def setUp(self):
        chunked_cap.TestScheduler.setUp(self)

    def _scheduler(self, slots, *, budget, chunked=None, waiting=(), pipeline=True):
        s = chunked_cap.TestScheduler._scheduler(self, chunked, waiting=waiting)
        # What the rest of the round reads beside the prefill pass.
        s.scheduler_stage_metrics = None
        s._pending_chunked_abort_req = None
        s._process_hicache_events = Mock()
        s.enable_hisparse = False
        s.prefill_decode_interval = 0
        s._prefill_decode_interval_remaining = 0
        s.prefill_decode_interval_min_bs = 0
        s.prefill_delayer = None
        s.require_mlp_sync = False
        s.dp_attn_adapter = Mock()
        s.dp_attn_adapter.maybe_prepare_mlp_sync_batch.side_effect = (
            lambda batch, need_sync=None: batch
        )
        s.dp_attn_adapter.maybe_convert_decode_to_extend.side_effect = lambda b: b
        s.ngram_embedding_manager = Mock()
        s.ngram_embedding_manager.prepare_for_forward.side_effect = lambda b, **_: b
        s.update_running_batch = Mock(side_effect=lambda batch: batch)
        if pipeline:
            s.running_mbs = slots
            s.pp_loop_size = len(slots)
        s.running_batch = slots[0]
        if budget:
            s.decode_turns = PrefillDecodeTurns(budget)
        return s

    def _round(self, s, slots, slot):
        """One scheduling round of one running batch: ("P", prefix, end) for the
        chunk it prefills, ("D",) for a decode round, ("-",) for nothing."""

        def capture(can_run_list, *args, **kwargs):
            raise chunked_cap._BatchBuilt(list(can_run_list))

        s.running_batch = slots[slot]
        with (
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch.object(ScheduleBatch, "filter_batch", _filter_reqs),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            try:
                plan = s.get_next_batch_to_run(slots[slot], None)
            except chunked_cap._BatchBuilt as built:
                (req,) = built.args[0]
                # What the launch of the chunk does to the scheduler's count.
                s.processed_tokens_counter += req.extend_end - req.prefix_len
                if s.chunked_req is None:
                    # Its last chunk: the request joins this running batch.
                    slots[slot].reqs.append(req)
                return ("P", req.prefix_len, req.extend_end)
        return ("D",) if plan.batch_to_run is not None else ("-",)

    def _prefill(self, slots, *, budget, prompt_len, pipeline=True, max_rounds=4000):
        """Rounds until the prompt's last chunk is scheduled: one record a round."""
        s = self._scheduler(slots, budget=budget, pipeline=pipeline)
        # The running batches decode before the prompt arrives.
        for slot in range(len(slots)):
            self.assertIn(self._round(s, slots, slot), (("D",), ("-",)))
        s.update_running_batch.reset_mock()
        req = _Req("prompt", prompt_len=prompt_len, holds_row=True)
        move([req], s.chunked_reqs)
        records = []
        for rnd in range(max_rounds):
            slot = rnd % len(slots)
            records.append((slot, *self._round(s, slots, slot)))
            if s.chunked_req is None:
                return s, records
        self.fail("the prompt never finished its prefill")

    @staticmethod
    def _chunks(records):
        return [rec[2:] for rec in records if rec[1] == "P"]

    @staticmethod
    def _longest_wait(records, slot):
        """The most prefill tokens scheduled between two decode rounds of a slot
        (from the start of the prefill, and up to its end)."""
        longest = waited = 0
        for rec in records:
            if rec[1] == "P":
                waited += rec[3] - rec[2]
                longest = max(longest, waited)
            elif rec[1] == "D" and rec[0] == slot:
                waited = 0
        return longest


class TestSwitchOff(_Rounds):
    def test_without_the_switch_no_batch_decodes_during_the_prefill(self):
        slots = [_running(3), _running(3), _running(2)]
        s, records = self._prefill(slots, budget=0, prompt_len=100_000)

        self.assertIsNone(s.decode_turns)
        self.assertEqual({rec[1] for rec in records}, {"P"})
        self.assertEqual(len(records), -(-100_000 // CHUNK))
        s.update_running_batch.assert_not_called()

    def test_a_scheduler_reads_the_switch_as_off_until_its_init_builds_it(self):
        self.assertIsNone(Scheduler.decode_turns)


class TestPipelineTurns(_Rounds):
    BUDGET = 8192
    PROMPT = 100_000

    def test_every_micro_batch_decodes_within_the_budget_and_the_stagger(self):
        slots = [_running(3), _running(3), _running(2)]
        s, records = self._prefill(slots, budget=self.BUDGET, prompt_len=self.PROMPT)

        # A slot waits for the budget, then at most for the other two slots'
        # turns, four rounds apart.
        bound = self.BUDGET + 8 * CHUNK
        for slot in range(3):
            with self.subTest(slot=slot):
                self.assertLessEqual(self._longest_wait(records, slot), bound)
                decoded = [rec for rec in records if rec[:2] == (slot, "D")]
                self.assertGreaterEqual(len(decoded), 4)
        self.assertEqual(
            s.decode_turns.num_turns, sum(rec[1] == "D" for rec in records)
        )

    def test_turns_are_never_closer_than_one_pass_of_the_pipeline(self):
        slots = [_running(3), _running(3), _running(2)]
        _, records = self._prefill(slots, budget=self.BUDGET, prompt_len=self.PROMPT)

        turn_rounds = [rnd for rnd, rec in enumerate(records) if rec[1] == "D"]
        self.assertGreater(len(turn_rounds), 10)
        gaps = [b - a for a, b in zip(turn_rounds, turn_rounds[1:])]
        self.assertGreaterEqual(min(gaps), 4)
        # Between two turns the pipeline's three batches in flight are chunks.
        kinds = "".join(rec[1] for rec in records)
        self.assertNotIn("DPD", kinds)
        self.assertNotIn("DPPD", kinds)

    def test_the_chunks_are_the_ones_cut_without_the_switch(self):
        off = self._prefill(
            [_running(3), _running(3), _running(2)], budget=0, prompt_len=self.PROMPT
        )[1]
        on = self._prefill(
            [_running(3), _running(3), _running(2)],
            budget=self.BUDGET,
            prompt_len=self.PROMPT,
        )[1]

        self.assertEqual(self._chunks(on), self._chunks(off))
        self.assertEqual(self._chunks(on)[0], (0, CHUNK))
        self.assertEqual(self._chunks(on)[-1][1], self.PROMPT)

    def test_a_turn_round_leaves_the_prompt_and_the_prefill_pass_alone(self):
        slots = [_running(3), _running(3), _running(2)]
        req = _Req("prompt", prompt_len=self.PROMPT)
        s = self._scheduler(slots, budget=CHUNK, chunked=req)
        for slot in range(3):
            # As if each had decoded just before the prompt arrived.
            s.decode_turns.note_decode(slot, 0)
        self.assertEqual(self._round(s, slots, 0), ("P", 0, CHUNK))

        with patch.object(
            Scheduler, "_get_new_batch_prefill_raw", autospec=True
        ) as prefill_pass:
            record = self._round(s, slots, 1)

        self.assertEqual(record, ("D",))
        prefill_pass.assert_not_called()
        s.update_running_batch.assert_called_once_with(slots[1])
        self.assertIs(s.chunked_req, req)
        # The stash of the chunk that ran, and nothing else.
        self.assertEqual((req.prefix_len, req.extend_end), (CHUNK, CHUNK))
        self.assertEqual(s.processed_tokens_counter, CHUNK)
        self.assertEqual(self._round(s, slots, 2), ("P", CHUNK, 2 * CHUNK))

    def test_an_empty_micro_batch_keeps_prefilling(self):
        slots = [_running(3), _running(0), _running(0)]
        s, records = self._prefill(slots, budget=self.BUDGET, prompt_len=self.PROMPT)

        self.assertEqual({rec[0] for rec in records if rec[1] == "D"}, {0})
        self.assertLessEqual(self._longest_wait(records, 0), self.BUDGET + 2 * CHUNK)
        # Only the rounds turned to decode are added to the prefill's rounds.
        self.assertEqual(
            len(records), -(-self.PROMPT // CHUNK) + s.decode_turns.num_turns
        )

    def test_nothing_decoding_costs_the_prefill_nothing(self):
        slots = [_running(0), _running(0), _running(0)]
        s, records = self._prefill(slots, budget=self.BUDGET, prompt_len=self.PROMPT)

        self.assertEqual({rec[1] for rec in records}, {"P"})
        self.assertEqual(s.decode_turns.num_turns, 0)

    def test_a_prompt_within_the_budget_is_not_held_back(self):
        slots = [_running(3), _running(3), _running(2)]
        s, records = self._prefill(slots, budget=32768, prompt_len=32000)

        self.assertEqual({rec[1] for rec in records}, {"P"})
        self.assertEqual(s.decode_turns.num_turns, 0)


class TestSingleBatchTurns(_Rounds):
    """One running batch: tensor parallelism, or one GPU."""

    def test_the_batch_decodes_once_a_budget_of_prefill(self):
        slots = [_running(8)]
        s, records = self._prefill(
            slots, budget=8192, prompt_len=100_000, pipeline=False
        )

        self.assertFalse(hasattr(s, "running_mbs"))
        self.assertLessEqual(self._longest_wait(records, 0), 8192)
        self.assertEqual(s.decode_turns.num_turns, 100_000 // 8192)
        kinds = "".join(rec[1] for rec in records)
        self.assertNotIn("DD", kinds)
        self.assertEqual(kinds[:6], "PPPPDP")

    def test_the_chunks_are_the_ones_cut_without_the_switch(self):
        off = self._prefill([_running(8)], budget=0, prompt_len=70_000, pipeline=False)
        on = self._prefill(
            [_running(8)], budget=4096, prompt_len=70_000, pipeline=False
        )

        self.assertEqual(self._chunks(on[1]), self._chunks(off[1]))

    def test_waiting_prompts_count_as_a_prefill_to_hold_back(self):
        slots = [_running(8)]
        s = self._scheduler(
            slots,
            budget=4096,
            waiting=[_Req("waiting", holds_row=False)],
            pipeline=False,
        )
        s.processed_tokens_counter = 0
        self.assertFalse(s._decode_turn_due(slots[0]))
        s.processed_tokens_counter = 4096
        self.assertTrue(s._decode_turn_due(slots[0]))

    def test_no_prompt_in_sight_takes_no_turn(self):
        slots = [_running(8)]
        s = self._scheduler(slots, budget=4096, pipeline=False)
        s._decode_turn_due(slots[0])
        s.processed_tokens_counter = 50_000
        self.assertFalse(s._decode_turn_due(slots[0]))
        self.assertEqual(self._round(s, slots, 0), ("D",))
        self.assertEqual(s.decode_turns.num_turns, 0)
        # That decode round of its own resets the wait.
        self.assertEqual(s.decode_turns.owed(0, 50_000), 0)


class TestBuildDecodeTurns(unittest.TestCase):
    """What a launch that set a budget gets."""

    def _build(self, budget, **launch):
        return build_decode_turns(budget, **{**PLAIN_LAUNCH, **launch})

    def test_a_budget_builds_the_turns(self):
        self.assertEqual(self._build(32768).budget_tokens, 32768)

    def test_a_launch_that_cannot_take_turns_stays_off(self):
        for name in PLAIN_LAUNCH:
            with self.subTest(launch=name):
                with self.assertLogs(TURNS_LOGGER, level="WARNING") as logs:
                    self.assertIsNone(self._build(32768, **{name: True}))
                self.assertIn(f"{DECODE_TURN_TOKENS_ENV}=32768 ignored", logs.output[0])


class TestSchedulerInit(_Rounds):
    """What the scheduler's init hands to the rule."""

    def _init(self, s, raw):
        with envs.SGLANG_PREFILL_DECODE_TURN_TOKENS.override(raw):
            s.init_decode_turns()
        return s.decode_turns

    def test_the_budget_of_the_launch_builds_the_turns(self):
        s = self._scheduler([_running(1)], budget=0, pipeline=False)
        self.assertEqual(self._init(s, 4096).budget_tokens, 4096)
        self.assertIsNone(self._init(s, 0))

    def test_a_launch_with_upstreams_interval_stays_off(self):
        s = self._scheduler([_running(1)], budget=0, pipeline=False)
        s.prefill_decode_interval = 2
        with self.assertLogs(TURNS_LOGGER, level="WARNING") as logs:
            self.assertIsNone(self._init(s, 4096))
        self.assertIn("--prefill-decode-interval", logs.output[0])


class TestBudgetOfARunningEngine(_Rounds):
    """/set_internal_state, prefill_decode_turn_tokens."""

    def _update(self, s, value):
        controller = SchedulerInternalStateController(s, record_step_time=False)
        return controller.set_internal_state(
            SetInternalStateReq(server_args={"prefill_decode_turn_tokens": value})
        ).updated

    def test_it_is_switched_on_changed_and_switched_off(self):
        s = self._scheduler([_running(1)], budget=0, pipeline=False)
        self.assertTrue(self._update(s, 4096))
        self.assertEqual(s.decode_turns.budget_tokens, 4096)
        self.assertTrue(self._update(s, 8192))
        self.assertEqual(s.decode_turns.budget_tokens, 8192)
        with self.assertLogs(TURNS_LOGGER, level="INFO") as logs:
            self.assertTrue(self._update(s, 0))
        self.assertIsNone(s.decode_turns)
        self.assertEqual(len(logs.output), 1)
        self.assertTrue(logs.output[0].endswith("Decode turns: off"))

    def test_a_count_under_way_is_logged_when_the_budget_changes(self):
        s = self._scheduler([_running(1)], budget=100, pipeline=False)
        turns = s.decode_turns
        for tokens in (0, 100):
            turns.due(0, decodes=True, prefill_pending=True, prefill_tokens=tokens)
        s.processed_tokens_counter = 100
        with self.assertLogs(TURNS_LOGGER, level="INFO") as logs:
            self.assertTrue(self._update(s, 0))
        self.assertIn("1 turns in 1 rounds, 100 prefill tokens", logs.output[0])
        self.assertIn("(the turns were changed)", logs.output[0])

    def test_what_it_cannot_take_changes_nothing(self):
        s = self._scheduler([_running(1)], budget=4096, pipeline=False)
        for value in (-1, 0.5, "4096", True, None):
            with self.subTest(value=value):
                self.assertFalse(self._update(s, value))
        s.require_mlp_sync = True
        self.assertFalse(self._update(s, 8192))
        self.assertEqual(s.decode_turns.budget_tokens, 4096)
        self.assertTrue(self._update(s, 0))
        self.assertIsNone(s.decode_turns)


if __name__ == "__main__":
    unittest.main()
