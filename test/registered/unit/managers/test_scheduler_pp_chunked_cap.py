"""Under PP a chunked request finishes only in a micro-batch under the request cap.

Pipeline parallelism runs one running batch per micro-batch and caps each at
pp_max_micro_batch_size. A request split across prefill chunks is admitted by one
micro-batch, but it joins the running batch of the micro-batch whose pass runs its
last chunk, and that pass used to add the last chunk whatever the batch held: a
micro-batch at the cap went one over it, past the decode CUDA graphs captured for
the cap. The last chunk now waits for a micro-batch with room; earlier chunks run
anywhere, as before.
"""

import inspect
import os
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.decode_token_estimator import (
    DecodeTokenEstimator,
)
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
    PrefillOutcome,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.mem_cache.prefill_budget import PrefillBudget
from sglang.srt.runtime_context import get_context, get_schedule
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

CAP = 9  # pp_max_micro_batch_size: --max-running-requests 27 over --pp-size 3
NUM_MICRO_BATCHES = 3
CHUNK = 2048
PAGE = 256


class _Req:
    """The fields the scheduler and the real PrefillAdder read from a request."""

    extend_len = Req.extend_len
    # The request list that holds it (upstream #49623): none until one adopts it.
    owner_list = None
    # No bidirectional (prefix-LM) prefix (upstream #45776), no input embeddings.
    bidir_prefix_len = -1
    input_embeds = None

    def __init__(self, rid, prompt_len=1028, prefix_len=0, holds_row=True):
        self.rid = rid
        self.full_untruncated_fill_ids = array("q", range(prompt_len))
        self.prefix_len = prefix_len
        self.extend_end = prefix_len
        self.output_ids = array("q")
        self.sampling_params = SimpleNamespace(max_new_tokens=512, ignore_eos=False)
        self.kv = SimpleNamespace(
            holds_kv=holds_row,
            holds_mamba=False,
            req_pool_idx=0 if holds_row else None,
        )
        self.retracted_stain = False
        self.inflight_middle_chunks = 0
        # upstream #53143: a pipeline linker verdict a chunk may wait on (none here)
        self.pp_linker_verdict_pending = False
        self.beam_group = None
        self.token_indices_to_pool = None
        # upstream #60050 and #60694: no session, media or input embeddings here
        self.session = None
        self.input_embeds = None
        self.multimodal_inputs = None
        self.next_round_inputs = 0

    def init_next_round_input(self, tree_cache=None):
        self.next_round_inputs += 1


def _tree_cache():
    cache = MagicMock()
    cache.evictable_size.return_value = 0
    cache.full_evictable_size.return_value = 0
    cache.swa_evictable_size.return_value = 0
    cache.supports_mamba.return_value = False
    cache.supports_prefix_sharing.return_value = False
    cache.disable = False
    cache.buffer_pipeline = None
    return cache


def _allocator():
    allocator = MagicMock()
    allocator.page_size = PAGE
    allocator.available_size.return_value = 1 << 22
    allocator.full_available_size.return_value = 1 << 22
    allocator.request_slot_reserve.return_value = 0
    # Pools of their own, so the budget is the PrefillBudget below (upstream #49300
    # picks the budget by whether the pools share one memory).
    allocator.pools_share_memory = False
    allocator.create_prefill_budget.side_effect = lambda tree_cache, **kw: (
        PrefillBudget(allocator, tree_cache, **kw)
    )
    return allocator


def _adder(running_batch):
    return PrefillAdder(
        PAGE,
        _tree_cache(),
        _allocator(),
        running_batch,
        DecodeTokenEstimator.fixed(1.0),
        16384,
        CHUNK,
    )


def _running(n):
    return ScheduleBatch(reqs=[_Req(f"running-{i}", prompt_len=1) for i in range(n)])


def _chunked(remaining, done=768):
    # The state after the stash of the previous chunk: prefix_len == extend_end.
    return _Req("chunked", prompt_len=done + remaining, prefix_len=done)


class _PriorityReq(_Req):
    """A stub request with the fields priority preemption and admission read."""

    def __init__(self, rid, priority=0, **kwargs):
        super().__init__(rid, **kwargs)
        self.priority = priority
        self.time_stats = SimpleNamespace(wait_queue_entry_time=0.0)
        self.kv.mamba_cow_src_index = None
        self.kv.mamba_needs_clear = False
        self.kv.mamba_pool_idx = None
        self.last_node = None
        self.host_hit_length = 0
        self.swa_host_hit_length = 0
        self.auxiliary_swa_host_hit_length = 0
        self.mamba_host_hit_length = 0
        self.storage_hit_length = 0
        self.storage_hit_start = 0
        self.host_loaded_length = 0
        self.host_hit_is_storage = False
        self.cache_request_handle = None
        self.lora_id = None

    def finished(self):
        return False

    def needs_host_load_back(self):
        return False

    def materialized_host_hit_len(self):
        return 0

    def fulfilled_storage_hit_len(self, prefix_len):
        return 0


class _WaitingReq(_Req):
    """A fresh request on its way through admission."""

    def init_next_round_input(self, tree_cache=None, **kwargs):
        self.next_round_inputs += 1


class _AdmitAdder(PrefillAdder):
    """Admits whatever the scheduler's own gates let through: the hold and the
    micro-batch cap are the scheduler's, not the adder's."""

    def __init__(self, *args, **kwargs):
        # No state-aware admission (no copy-on-write state slots) here.
        self.memory_budget = SimpleNamespace(has_state_slots=False)
        self.can_run_list = []
        self.preempt_list = []
        self.new_chunked_req = None
        self.rem_chunk_tokens = CHUNK
        # No unfinished chunked request waits or is skipped here (upstream
        # #57119): the admitted requests are the counted ones.
        self.chunked_req_waits = False
        self.counted_reqs = self.can_run_list
        self.remaining_mm_patches = None
        self._chunked_hold = None

    def budget_state(self):
        return AddReqResult.CONTINUE

    def add_one_req(self, req, has_chunked_req, truncation_align_size, *, match):
        # The verdict comes as an outcome since upstream #60695.
        match.keep()
        self.can_run_list.append(req)
        return PrefillOutcome(admitted=True, scan_verdict=AddReqResult.CONTINUE)


def _filter_reqs(batch, keep_indices=None, **kwargs):
    # Stub requests carry no tensors: keep the list operation only.
    if keep_indices is not None:
        batch.reqs = [batch.reqs[i] for i in keep_indices]


class _BatchBuilt(Exception):
    pass


class TestScheduler(CustomTestCase):
    def setUp(self):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        override = get_context().override_server_args(pp_max_micro_batch_size=CAP)
        override.install()
        self.addCleanup(override.restore)

    def _scheduler(self, chunked_req, waiting=()):
        s = Scheduler.__new__(Scheduler)
        s.device = "cpu"
        s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        s.enable_priority_preemption = False
        s.is_hybrid_swa = False
        s.waiting_queue = IndexedReqList(ListKind.WAITING, abort=lambda *a, **k: None)
        # Requests enter a list through move (upstream #49677).
        move(waiting, s.waiting_queue)
        # The chunked slot is a request list since upstream #43910.
        s.chunked_reqs = IndexedReqList(ListKind.CHUNKED, abort=lambda *a, **k: None)
        # chunked_req reads the list (its setter went in upstream #49623).
        if chunked_req is not None:
            move([chunked_req], s.chunked_reqs)
        # A last chunk in the batch moves its request here (upstream #49496).
        s.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        s.min_free_slots_delayer = None
        s.request_retirer = Mock()
        s.invariant_checker = Mock()
        # The schedule planner (upstream #51667) orders the waiting list by
        # calc_priority and offers every waiting request; no chunk limit, no
        # bounded active set.
        s.schedule_planner = Mock(
            bounded_lpm_active=False,
            calc_priority=lambda queue, *a, **k: list(queue),
            admission_candidates=lambda queue: iter(queue),
        )
        # The planner keeps the adder's chunk budget and shares none of it
        # (upstream #57119, #54949).
        s.schedule_planner.plan_chunked_req.side_effect = (
            lambda req, queue, budget, *a, **k: (budget, None)
        )
        s.schedule_planner.needs_consensus_clock = False
        s.processed_tokens_counter = 0
        s.chunked_prefill_size = CHUNK
        s.dynamic_chunk_sizer = None
        s.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
        )
        s.page_size = PAGE
        s.tree_cache = _tree_cache()
        s.token_to_kv_pool_allocator = _allocator()
        s.decode_token_estimator = DecodeTokenEstimator.fixed(1.0)
        s.max_prefill_tokens = 16384
        s.is_mixed_chunk = False
        s.priority_scheduling_preemption_threshold = 0
        s.max_prefill_bs = 0
        s.max_running_requests = CAP * NUM_MICRO_BATCHES
        s.dllm_config = None
        s.enable_lora = False
        # disaggregation_mode is a read-only property upstream (NULL by default)
        s.disagg_prefill_bootstrap_queue = None
        s.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
        s.enable_hicache_storage = False
        s.enable_lmcache = False
        s.truncation_align_size = None
        s.model_config = None
        s.enable_overlap = False
        s.spec_algorithm = None
        s.req_to_token_pool = SimpleNamespace(available_size=lambda: 4)
        # Rows promised to beam members, of running groups and of leaders
        # admitted to the prefill being built (upstream #46855): none here.
        s.beam_coordinator = SimpleNamespace(
            pending_member_rows=lambda batch: 0,
            pending_member_rows_of=lambda reqs: 0,
        )
        s.running_reqs = KeyedReqList(ListKind.DECODING)
        return s

    def _pass(self, s, running_batch):
        """One prefill pass of one micro-batch: the batch it builds, or None."""

        def capture(can_run_list, *args, **kwargs):
            raise _BatchBuilt(list(can_run_list))

        with (
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            try:
                ret = s._get_new_batch_prefill_raw(
                    prefill_delayer_single_pass=None, running_batch=running_batch
                )
            except _BatchBuilt as built:
                return built.args[0]
        self.assertIsNone(ret[0])
        self.assertIs(ret[1], running_batch)
        return None

    def test_last_chunk_waits_in_a_micro_batch_at_the_cap(self):
        req = _chunked(remaining=260)
        waiting = _Req("waiting", holds_row=False)
        s = self._scheduler(req, waiting=[waiting])
        running = _running(CAP)

        built = self._pass(s, running)

        self.assertIsNone(built, "the last chunk joined a micro-batch at the cap")
        self.assertIs(s.chunked_req, req)
        # Nothing ran for it, so the stash gate leaves its prefix alone next step.
        self.assertEqual(req.extend_end, req.prefix_len)
        self.assertEqual(req.inflight_middle_chunks, 0)
        self.assertTrue(running.batch_is_full)
        self.assertEqual(list(s.waiting_queue), [waiting])
        self.assertEqual(waiting.next_round_inputs, 0)
        self.assertEqual(len(running.reqs), CAP)

    def test_last_chunk_finishes_in_a_micro_batch_with_room(self):
        req = _chunked(remaining=260)
        s = self._scheduler(req, waiting=[_Req("waiting", holds_row=False)])

        built = self._pass(s, _running(CAP - 1))

        self.assertEqual(built, [req])
        self.assertIsNone(s.chunked_req)
        self.assertEqual(req.extend_len, 260)

    def test_last_chunk_waits_under_a_lowered_admission_cap(self):
        # /set_internal_state can lower the running-request cap below the
        # micro-batch size at runtime (upstream #57834): admission counts against
        # get_admission_cap(), and so does the last chunk.
        lowered = CAP - 2
        req = _chunked(remaining=260)
        s = self._scheduler(req)
        s.get_max_running_requests = lambda: lowered

        self.assertIsNone(self._pass(s, _running(lowered)))
        self.assertIs(s.chunked_req, req)

        self.assertEqual(self._pass(s, _running(lowered - 1)), [req])
        self.assertIsNone(s.chunked_req)

    def test_middle_chunk_still_runs_in_a_micro_batch_at_the_cap(self):
        req = _chunked(remaining=4000)
        s = self._scheduler(req)

        built = self._pass(s, _running(CAP))

        self.assertEqual(built, [req])
        self.assertIs(s.chunked_req, req)
        self.assertEqual(req.extend_len, CHUNK)
        # (upstream #43906 dropped the per-request middle-chunk counter this line read)

    def test_pipeline_puts_the_request_in_the_first_micro_batch_with_room(self):
        # Micro-batches 0 and 1 are at the cap and 2 has room, as when 25 streams
        # fill slots of 9, 9 and 7 while the 25th prompt is still being chunked.
        slots = [_running(CAP), _running(CAP), _running(CAP - 2)]
        req = _chunked(remaining=260)
        s = self._scheduler(req)
        placed = None
        for step in range(2 * NUM_MICRO_BATCHES):
            mb = step % NUM_MICRO_BATCHES
            built = self._pass(s, slots[mb])
            if built:
                # The next pass of this micro-batch merges every finished
                # prefill of its last batch into its running batch.
                slots[mb].reqs.extend(built)
                placed = mb
                break
        sizes = [len(b.reqs) for b in slots]
        self.assertLessEqual(max(sizes), CAP, f"a micro-batch over the cap: {sizes}")
        self.assertEqual(placed, 2)
        self.assertIsNone(s.chunked_req)
        self.assertEqual(sizes, [CAP, CAP, CAP - 1])

    def test_priority_preemption_waits_while_the_last_chunk_is_parked(self):
        # With priority preemption a full micro-batch could make room by
        # preempting, and the waiting request, longer than a chunk, would become
        # a second chunked request beside the parked one. The pass returns first.
        high = -10 if get_schedule().schedule_low_priority_values_first else 10
        req = _chunked(remaining=260)
        waiting = _PriorityReq(
            "waiting", priority=high, prompt_len=5000, holds_row=False
        )
        s = self._scheduler(req, waiting=[waiting])
        s.enable_priority_preemption = True
        s._add_request_to_queue = lambda r, is_retracted=False: move(
            [r], s.waiting_queue
        )
        s.req_to_token_pool = SimpleNamespace(
            available_size=lambda: CAP * NUM_MICRO_BATCHES - CAP - 1
        )
        running = ScheduleBatch(
            reqs=[_PriorityReq(f"running-{i}", prompt_len=1) for i in range(CAP)]
        )
        members = list(running.reqs)

        # A preempted request is released through the request retirer (a Mock
        # here) since upstream #49855.
        with patch.object(ScheduleBatch, "filter_batch", _filter_reqs):
            built = self._pass(s, running)

        self.assertIsNone(built, "the last chunk joined a micro-batch at the cap")
        self.assertIs(s.chunked_req, req)
        self.assertEqual(running.reqs, members, "a running request was preempted")
        self.assertEqual(list(s.waiting_queue), [waiting])
        self.assertTrue(running.batch_is_full)


class TestDSparkAdmissionHold(CustomTestCase):
    """The admission hold of a DFlash-family algorithm (DSpark) under PP.

    Its default counts all 27 running requests against the free slots of a
    micro-batch of 9, min(4, max(2, (27 + 5) // 6)) = 4: a micro-batch running 6
    or more admits nobody (sized to the micro-batch alone it would be 2).
    SGLANG_PP_DSPARK_MIN_FREE_SLOTS replaces it; unset keeps it."""

    SWITCH = "SGLANG_PP_DSPARK_MIN_FREE_SLOTS"

    setUp = TestScheduler.setUp
    _scheduler = TestScheduler._scheduler
    _pass = TestScheduler._pass

    def _launch(self, waiting, switch):
        """A scheduler wired by the real start-up code for DSpark on pp 3, with
        the switch as the launch environment gives it (None = unset)."""
        s = self._scheduler(None, waiting=waiting)
        s.spec_algorithm = SpeculativeAlgorithm.DSPARK
        s.enable_unified_cache_external_linker = False
        s._create_prefill_adder = lambda **kwargs: _AdmitAdder()
        # Rows are not the limit here: only the micro-batch cap is.
        s.req_to_token_pool = SimpleNamespace(available_size=lambda: 1 << 10)
        parallel = SimpleNamespace(
            pp_size=NUM_MICRO_BATCHES, pp_max_micro_batch_size=CAP
        )
        env = {} if switch is None else {self.SWITCH: switch}
        with (
            patch.dict(os.environ, env),
            patch("sglang.srt.managers.scheduler.get_parallel", return_value=parallel),
            self.assertLogs("sglang.srt.managers.scheduler", "INFO") as logs,
        ):
            if switch is None:
                os.environ.pop(self.SWITCH, None)
            self.assertEqual(
                envs.SGLANG_PP_DSPARK_MIN_FREE_SLOTS.get(),
                (None if switch is None else int(switch)),
            )
            s.init_min_free_slots_delayer()
        (line,) = [m for m in logs.output if "Admission hold" in m]
        return s, line

    @staticmethod
    def _waiting(n):
        return [
            _WaitingReq(f"waiting-{i}", prompt_len=512, holds_row=False)
            for i in range(n)
        ]

    def test_unset_holds_a_micro_batch_of_six_over_all_running(self):
        waiting = self._waiting(2)
        s, line = self._launch(waiting, None)

        self.assertEqual(s.min_free_slots_delayer._min_free_slots, 4)
        self.assertIn("at least 4 free slots", line)
        self.assertIn("DFlash-family default under pipeline parallelism", line)
        self.assertIn("(27 + 5) // 6", line)
        for running in (6, 7, 8):
            self.assertIsNone(self._pass(s, _running(running)))
            self.assertEqual(list(s.waiting_queue), waiting)
        self.assertEqual(self._pass(s, _running(5)), waiting)

    def test_unset_follows_a_lower_running_limit(self):
        # 12 running over 3 micro-batches of 9: min(4, max(2, 17 // 6)) = 2.
        waiting = self._waiting(2)
        with patch.object(Scheduler, "get_max_running_requests", lambda self: 12):
            s, line = self._launch(waiting, None)
        self.assertEqual(s.min_free_slots_delayer._min_free_slots, 2)
        self.assertIn("(12 + 5) // 6", line)

    def test_four_holds_a_micro_batch_of_six(self):
        waiting = self._waiting(2)
        s, line = self._launch(waiting, "4")

        self.assertEqual(s.min_free_slots_delayer._min_free_slots, 4)
        self.assertIn("at least 4 free slots", line)
        for running in (6, 7, 8):
            self.assertIsNone(self._pass(s, _running(running)))
            self.assertEqual(list(s.waiting_queue), waiting)
        self.assertEqual(self._pass(s, _running(5)), waiting)

    def test_off_admits_into_any_micro_batch_with_room(self):
        s, line = self._launch(self._waiting(2), "1")

        self.assertIsNone(s.min_free_slots_delayer)
        self.assertIn("Admission hold: off", line)
        self.assertIn(f"{self.SWITCH}=1", line)
        self.assertIn("stock: 4", line)
        self.assertEqual(len(self._pass(s, _running(6))), 2)

        s, _ = self._launch(self._waiting(2), "1")
        built = self._pass(s, _running(CAP - 1))
        self.assertEqual(len(built), 1, "a micro-batch went over its cap")
        self.assertEqual(len(s.waiting_queue), 1)
        self.assertIsNone(self._pass(s, _running(CAP)))

    def test_two_holds_for_two_free_slots(self):
        s, line = self._launch(self._waiting(2), "2")

        self.assertEqual(s.min_free_slots_delayer._min_free_slots, 2)
        self.assertIn("at least 2 free slots", line)
        self.assertIsNone(self._pass(s, _running(CAP - 1)))
        self.assertEqual(len(self._pass(s, _running(6))), 2)

    def test_boundary_values(self):
        for switch, threshold, words in (
            ("0", None, "Admission hold: off"),
            ("-1", None, "Admission hold: off"),
            ("9", 9, "at least 9 free slots"),
            ("10", 9, "capped at the micro-batch size"),
        ):
            s, line = self._launch(self._waiting(2), switch)
            if threshold is None:
                self.assertIsNone(s.min_free_slots_delayer, switch)
            else:
                self.assertEqual(s.min_free_slots_delayer._min_free_slots, threshold)
            self.assertIn(words, line)
            self.assertIn(f"{self.SWITCH}={switch}", line)

    def test_a_value_that_is_not_a_whole_number_stops_the_start(self):
        for switch in ("off", "", "2.5"):
            s = self._scheduler(None, waiting=self._waiting(2))
            s.spec_algorithm = SpeculativeAlgorithm.DSPARK
            parallel = SimpleNamespace(
                pp_size=NUM_MICRO_BATCHES, pp_max_micro_batch_size=CAP
            )
            with (
                patch.dict(os.environ, {self.SWITCH: switch}),
                patch(
                    "sglang.srt.managers.scheduler.get_parallel",
                    return_value=parallel,
                ),
                self.assertRaises(ValueError) as ctx,
            ):
                s.init_min_free_slots_delayer()
            self.assertIn(f"{self.SWITCH}={switch!r}", str(ctx.exception))
            self.assertIn("not a whole number", str(ctx.exception))

    def test_the_value_is_checked_before_the_model_loads(self):
        # Every rank's Scheduler.__init__ reads the switch before init_model_worker,
        # so a bad value stops the launch before minutes of weight loading.
        source = inspect.getsource(Scheduler.__init__)
        self.assertIn("read_pp_min_free_slots()", source)
        self.assertLess(
            source.index("read_pp_min_free_slots()"),
            source.index("self.init_model_worker()"),
        )

    def test_pipeline_of_seven_six_six(self):
        # 19 long streams running as 7 / 6 / 6 and 2 more requests arriving: a hold
        # of 4 (the default) keeps both waiting through every pass; 2 and off
        # admit them at the next pass.
        for switch, admitted in (("4", 0), (None, 0), ("2", 2), ("1", 2)):
            s, _ = self._launch(self._waiting(2), switch)
            slots = [_running(7), _running(6), _running(6)]
            for step in range(2 * NUM_MICRO_BATCHES):
                mb = step % NUM_MICRO_BATCHES
                built = self._pass(s, slots[mb])
                if built:
                    slots[mb].reqs.extend(built)
            sizes = [len(b.reqs) for b in slots]
            self.assertEqual(sum(sizes) - 19, admitted, f"switch {switch}: {sizes}")
            self.assertLessEqual(max(sizes), CAP)
            self.assertEqual(len(s.waiting_queue), 2 - admitted)


class TestPrefillAdder(CustomTestCase):
    def setUp(self):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

    def test_last_chunk_parks_when_it_cannot_finish(self):
        adder = _adder(_running(0))
        adder.chunked_req_can_finish = False
        req = _chunked(remaining=260)

        self.assertIs(adder.add_chunked_req(req, adder.chunk_budget(req)), req)
        self.assertTrue(adder.chunked_req_waits)
        self.assertEqual(adder.can_run_list, [])
        self.assertEqual(adder.rem_chunk_tokens, CHUNK)
        self.assertEqual(req.extend_end, req.prefix_len)

    def test_middle_chunk_runs_when_the_request_cannot_finish(self):
        adder = _adder(_running(0))
        adder.chunked_req_can_finish = False
        req = _chunked(remaining=4000)

        self.assertIs(adder.add_chunked_req(req, adder.chunk_budget(req)), req)
        self.assertEqual(adder.can_run_list, [req])
        self.assertEqual(req.extend_len, CHUNK)

    def test_last_chunk_finishes_by_default(self):
        adder = _adder(_running(0))
        req = _chunked(remaining=260)

        self.assertIsNone(adder.add_chunked_req(req, adder.chunk_budget(req)))
        self.assertEqual(adder.can_run_list, [req])
        self.assertEqual(req.extend_len, 260)


if __name__ == "__main__":
    unittest.main()
