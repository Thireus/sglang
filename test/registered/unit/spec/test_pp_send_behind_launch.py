"""A verify round's rows sent behind the launch (SGLANG_PP_SEND_BEHIND_LAUNCH), on the
toy ring of pp_dspark_toy_ring.py: the real pipeline loop on three stage threads.

The switch moves sends, nothing else. With it on every stage must run the same rounds
on the same rows, and send the same messages in the same order, as with it off. Two
things here are harsher than the stock ring:

- The stages before the last write their rows into one buffer, as a replayed graph
  does. A send that still reads that buffer when the next micro-batch runs hands on
  the wrong rows, and the next stage's check of its input fails.
- The peer takes a message late: only when the sender has put a chosen number of
  further messages behind it, or can get no further. The patterns below go through
  every order in which two sends in flight can be taken.
"""

import itertools
import random
import time
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import torch
from pp_dspark_toy_ring import (
    PP,
    ToyChannel,
    ToyRing,
    ToyStage,
    _Stop,
    plain_output,
)
from test_pp_dspark_comm_switches import _Ctx, _Dev, _St
from test_pp_dspark_split_round import ToyCard, _facts, _requests

from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import SetInternalStateReq
from sglang.srt.managers.scheduler_components import pp_send_behind_launch
from sglang.srt.managers.scheduler_components.internal_state import (
    SchedulerInternalStateController,
)
from sglang.srt.managers.scheduler_components.pp_send_behind_launch import (
    UNWAITED_SENDS,
    SendBehindLaunch,
    send_behind_launch_refusal,
    set_send_behind_launch,
)
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

# How long a late peer waits for the sender to get further.
GRACE_S = 0.006


class LateChannel(ToyChannel):
    """A stage pair whose receiver takes message n only after ``lags[n]`` further
    messages were put, or when the sender has stopped putting any."""

    def __init__(self, stop, lags):
        super().__init__(stop)
        self._lags = itertools.cycle(lags)
        self._put = 0
        self._taken = 0
        # Untaken messages at each send, that one included.
        self.in_flight = []

    def put(self, tensor_dict):
        self._put += 1
        self.in_flight.append(self._put - self._taken)
        return super().put(tensor_dict)

    def get(self):
        want = self._taken + 1 + next(self._lags)
        deadline = time.monotonic() + GRACE_S
        while self._put < want and time.monotonic() < deadline:
            time.sleep(0.0002)
        received = super().get()
        self._taken += 1
        return received


@contextmanager
def ends_drained():
    """The stock ring stops its stages when the last request ends, wherever they are.
    Here every stage runs on for three more laps, and until it has nothing waiting
    and nothing in flight (the toy goes on with the chunks of a prompt that was
    aborted): all stages then stop in the same round, and two runs can be compared
    down to their last message."""

    def note_finished(self, rank):
        with self._lock:
            self._finished[rank] += 1
            if all(n >= len(self.requests) for n in self._finished):
                self.last_round = max(s.iterations for s in self.stages) + 3 * PP

    real_increment = ToyStage.increment_scheduler_iterations

    def increment(self):
        quiet = not self.waiting and all(mb is None for mb in self.mbs)
        last_round = getattr(self.ring, "last_round", self.iterations + 1)
        if quiet and self.iterations >= last_round:
            raise _Stop()
        real_increment(self)

    with (
        mock.patch.object(ToyRing, "note_finished", note_finished),
        mock.patch.object(ToyStage, "increment_scheduler_iterations", increment),
    ):
        yield


def _module_facts():
    """What the switch's own module reads of the launch."""
    return mock.patch.multiple(
        pp_send_behind_launch,
        get_parallel=lambda: SimpleNamespace(pp_size=PP, pp_async_batch_depth=0),
        get_disagg=lambda: SimpleNamespace(disaggregation_mode="null"),
    )


def set_internal_state(scheduler, **switches):
    controller = SchedulerInternalStateController(scheduler, record_step_time=False)
    return controller.set_internal_state(
        SetInternalStateReq(server_args=switches)
    ).updated


def _one_buffer(real_forward):
    """The stages before the last write their rows where the forward before did."""

    def toy_forward(self, forward_batch, pp_proxy_tensors):
        result = real_forward(self, forward_batch, pp_proxy_tensors)
        proxy = result.pp_hidden_states_proxy_tensors
        if proxy is None:
            return result
        hidden = proxy["hidden_states"]
        if not hasattr(self, "graph_output"):
            self.graph_output = torch.zeros((256, hidden.shape[1]))
        view = self.graph_output[: hidden.shape[0]]
        view.copy_(hidden)
        result.pp_hidden_states_proxy_tensors = PPProxyTensors({"hidden_states": view})
        return result

    return toy_forward


def run_ring(
    requests,
    *,
    behind=True,
    lags=None,
    flips=None,
    launch_first=True,
    patches=(),
    timeout=60.0,
    **ring_kwargs,
):
    """One run with the pipeline's other switches on, as a launch sets them.

    ``lags``: per stage pair the pattern of a late peer. ``flips``: per stage
    {round: switches}, through the handler of /set_internal_state."""
    real_init = ToyStage.init_pp_loop_state
    real_ingest = ToyStage.ingest_requests

    def init(self):
        real_init(self)
        # A skipped output's done event waits on a side stream of its own.
        self.device_module.Stream = lambda: SimpleNamespace(
            wait_event=lambda event: None
        )

    def ingest(self, stop_at_pause=False):
        if flips is not None and self.iterations in flips[self.rank]:
            assert set_internal_state(self, **flips[self.rank][self.iterations])
        return real_ingest(self, stop_at_pause)

    with (
        envs.SGLANG_ENABLE_PP_SPEC.override(True),
        envs.SGLANG_PP_DSPARK_SPLIT_ROUND.override(True),
        envs.SGLANG_PP_DSPARK_LAUNCH_FIRST.override(launch_first),
        envs.SGLANG_PP_DSPARK_ACCEPT_FIRST.override(True),
        envs.SGLANG_PP_DSPARK_ACCEPT_FIRST_MAX_SLOTS.override(1),
        envs.SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM.override(True),
        envs.SGLANG_PP_SEND_BEHIND_LAUNCH.override(behind),
        mock.patch.multiple(
            ToyStage,
            init_pp_loop_state=init,
            ingest_requests=ingest,
            toy_forward=_one_buffer(ToyStage.toy_forward),
        ),
        _module_facts(),
        ends_drained(),
    ):
        with _all(patches):
            ring = ToyRing(requests, launch_first=launch_first, **ring_kwargs)
            if lags is not None:
                # Channel r + 1 carries what stage r sends.
                ring.channels = [
                    LateChannel(ring.stop, lags[(r - 1) % PP]) for r in range(PP)
                ]
            ToyCard(ring, "mixed")
            ring.run(timeout=timeout)
    return ring


@contextmanager
def _all(patches):
    for patch in patches:
        patch.start()
    try:
        yield
    finally:
        for patch in patches:
            patch.stop()


class RingCase(CustomTestCase):
    def assert_right(self, ring, requests, aborted=()):
        for rank, stage in enumerate(ring.stages):
            for r in requests:
                got = stage.finished_rids.get(r["rid"])
                want = plain_output(r["prompt"], r["max_new"], r.get("stop"))
                if r["rid"] in aborted:
                    want = want[: len(got)]
                self.assertEqual(got, want, f"stage {rank}, {r['rid']}")

    def assert_same_run(self, off, on):
        """The same rounds on the same rows, the same drafts, and per stage the same
        messages in the same order."""
        want, got = _facts(off), _facts(on)
        for key in want:
            self.assertEqual(got[key], want[key], key)

    def compare(self, requests, *, aborted=(), lags=None, **kwargs):
        off = run_ring(requests, behind=False, **kwargs)
        on = run_ring(requests, lags=lags, **kwargs)
        self.assert_right(off, requests, aborted)
        self.assert_right(on, requests, aborted)
        self.assert_same_run(off, on)
        self.assertIsNone(off.stages[0]._pp_send_behind)
        self.assertIsNone(on.stages[-1]._pp_send_behind)
        for stage in on.stages[:-1]:
            self.assertIsNotNone(stage._pp_send_behind)
            self.assertFalse(stage._pp_send_behind.rows_due)
        return on


class TestTheSameRunWithTheSwitchOn(RingCase):
    def test_one_to_nine_streams(self):
        for num in range(1, 10):
            with self.subTest(streams=num):
                self.compare(
                    _requests(num, seed=num, arrival_gap=4, max_new=50),
                    accuracy=0.8,
                    seed=num,
                    max_micro_batch=3,
                )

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

    def test_a_draft_that_goes_off_and_on(self):
        """Plain rounds keep the old place of the send, verify rounds take the new."""
        self.compare(
            _requests(4, arrival_gap=3, max_new=120, seed=8),
            accuracy=0.25,
            seed=5,
            mode="auto",
            breakeven=[(1, 2.0), (2, 2.65), (9, 2.76), (25, 3.59)],
        )

    def test_every_order_of_two_sends_in_flight(self):
        """Every pattern of three lags of 0 to 2 messages, on every stage pair."""
        requests = _requests(3, arrival_gap=1, max_new=14, seed=3)
        kwargs = dict(accuracy=0.8, seed=3, max_micro_batch=1)
        off = run_ring(requests, behind=False, **kwargs)
        seen = set()
        for lags in itertools.product((0, 1, 2), repeat=3):
            with self.subTest(lags=lags):
                on = run_ring(requests, lags=[lags] * PP, **kwargs)
                self.assert_right(on, requests)
                self.assert_same_run(off, on)
                for channel in on.channels[1:]:
                    seen.update(channel.in_flight)
        # A stage was ahead of its peer by two sends and more.
        self.assertGreaterEqual(max(seen), 3)

    def test_flipped_in_a_running_pipeline(self):
        """Also with the stages flipping in different rounds: no message changes."""
        requests = _requests(5, arrival_gap=5, max_new=70, seed=6)
        kwargs = dict(accuracy=0.8, seed=6, max_micro_batch=2)
        off = run_ring(requests, behind=False, **kwargs)
        rng = random.Random(1)
        for together in (True, False):
            for _ in range(4):
                rounds = sorted(rng.sample(range(3, 90), 4))
                flips = [
                    {
                        at + (0 if together else rng.randrange(6)): {
                            "pp_send_behind_launch": int(i % 2 == 0)
                        }
                        for i, at in enumerate(rounds)
                    }
                    for _ in range(PP)
                ]
                with self.subTest(flips=flips):
                    on = run_ring(
                        requests,
                        behind=False,
                        flips=flips,
                        lags=[(2, 0, 1)] * PP,
                        **kwargs,
                    )
                    self.assert_right(on, requests)
                    self.assert_same_run(off, on)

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
                    aborted=tuple(aborts),
                    aborts=aborts,
                    lags=[[rng.randint(0, 2) for _ in range(5)] for _ in range(PP)],
                    accuracy=rng.choice((0.4, 0.8, 1.0)),
                    chunk=rng.choice((4, 9, 1 << 30)),
                    max_micro_batch=rng.randint(1, 4),
                    seed=seed,
                )


class TestTheControls(RingCase):
    """What the checks above must catch."""

    REQUESTS = staticmethod(lambda: _requests(3, arrival_gap=1, max_new=30, seed=3))
    RUN = dict(accuracy=0.8, seed=3, max_micro_batch=1, timeout=5.0)

    def test_rows_that_are_not_copied(self):
        with self.assertRaises(Exception):
            run_ring(
                self.REQUESTS(),
                lags=[(2, 2, 2)] * PP,
                patches=[
                    mock.patch.object(
                        pp_send_behind_launch,
                        "_copy_rows",
                        lambda tensors: dict(tensors),
                    )
                ],
                **self.RUN,
            )

    def test_two_sends_that_change_places(self):
        real_send, held = SendBehindLaunch.send_rows, {}

        def swapped(self):
            """Hold the tenth send back and let it go behind the eleventh."""
            count, due = held.get(self, (0, None))
            if count == 10:
                held[self] = (11, self._due)
                self._sent, self._due = self._due, None
                return
            real_send(self)
            if due is not None:
                self._due = due
                real_send(self)
            held[self] = (count + 1, None)

        with self.assertRaises(Exception):
            run_ring(
                self.REQUESTS(),
                patches=[mock.patch.object(SendBehindLaunch, "send_rows", swapped)],
                **self.RUN,
            )


class TestStreams(CustomTestCase):
    """What a card would be told, on the stand-in that logs what each stream gets."""

    def _logs(self, behind):
        """The first two stages' logs behind the last prompt's send."""
        devs, real_init = {}, ToyStage.init_pp_loop_state
        real_forward, real_run = ToyStage.toy_forward, ToyStage.run_batch
        real_send, real_recv = ToyStage._send_tensor_dict, ToyStage._recv_tensor_dict

        def init(self):
            dev = devs[self.rank] = _Dev()
            self.device_module = dev
            real_init(self)
            self.schedule_stream, self.forward_stream = dev.schedule, dev.forward
            self.forward_stream_ctx = _Ctx(dev, dev.forward)
            self.copy_stream = _St(dev, "copy")
            self.copy_stream_ctx = _Ctx(dev, self.copy_stream)
            self.pp_comm_stream = dev.comm
            self.pp_comm_stream_ctx = _Ctx(dev, dev.comm)
            if self._pp_send_behind is not None:
                self._pp_send_behind._stream = _St(dev, "send")

        def note(self, what, kind=None):
            dev = self.device_module
            dev.log.append((what, dev.current.name, kind))

        def forward(self, forward_batch, pp_proxy_tensors):
            note(self, "forward")
            return real_forward(self, forward_batch, pp_proxy_tensors)

        def run_batch(self, batch, pp_proxy_tensors):
            result = real_run(self, batch, pp_proxy_tensors)
            # A verify round replays a graph.
            result.can_run_cuda_graph = result.spec_verify_ids is not None
            return result

        def send(self, tensor_dict, all_gather_group=None, async_send=True):
            note(self, "send", tensor_dict["__msg_type__"])
            return real_send(self, tensor_dict, all_gather_group, async_send)

        def recv(self, all_gather_group=None):
            received = real_recv(self, all_gather_group)
            note(self, "recv", received["__msg_type__"])
            return received

        requests = _requests(2, arrival_gap=1, max_new=40, seed=4)
        with (
            envs.SGLANG_ENABLE_PP_SPEC.override(True),
            envs.SGLANG_PP_DSPARK_LAUNCH_FIRST.override(True),
            envs.SGLANG_PP_COMM_OVERLAP.override(True),
            envs.SGLANG_PP_SEND_BEHIND_LAUNCH.override(behind),
            mock.patch.multiple(
                ToyStage,
                init_pp_loop_state=init,
                toy_forward=forward,
                run_batch=run_batch,
                _send_tensor_dict=send,
                _recv_tensor_dict=recv,
            ),
            _module_facts(),
        ):
            ring = ToyRing(requests, launch_first=True, max_micro_batch=1, seed=4)
            ring.run()
        for r in requests:
            for stage in ring.stages:
                want = plain_output(r["prompt"], r["max_new"])
                self.assertEqual(stage.finished_rids[r["rid"]], want)
        logs = []
        for rank in range(PP - 1):
            log = devs[rank].log
            forwards = [i for i, entry in enumerate(log) if entry[0] == "forward"]
            # The toy's prompts run no toy_forward: start behind the first rounds.
            logs.append(log[forwards[4] :])
        return logs

    @staticmethod
    def _streams_that_wait_for_a_forward(log):
        recorded = {}
        waits = set()
        for what, stream, name in log:
            if what == "record":
                recorded[name] = stream
            elif what == "wait_event" and recorded.get(name) == "forward":
                waits.add(stream)
        return waits

    def test_only_the_rows_stream_waits_for_a_forward(self):
        for behind, stream in ((True, "send"), (False, "comm")):
            for rank, log in enumerate(self._logs(behind)):
                with self.subTest(behind=behind, stage=rank):
                    self.assertGreater(sum(entry[0] == "forward" for entry in log), 10)
                    waits = self._streams_that_wait_for_a_forward(log)
                    self.assertIn(stream, waits)
                    # The stream of the receives, with the switch on: never.
                    self.assertEqual("comm" in waits, not behind)

    def test_the_rows_leave_behind_the_relayed_output_and_before_the_receive(self):
        for rank, log in enumerate(self._logs(True)):
            with self.subTest(stage=rank):
                talk = [e for e in log if e[0] in ("forward", "send", "recv")]
                after = 0
                for i, entry in enumerate(talk[:-3]):
                    if entry[0] != "forward":
                        continue
                    # Two streams in three micro-batches: the launch, the output of
                    # this micro-batch's previous round, its rows.
                    self.assertEqual(talk[i + 1], ("send", "comm", "output"))
                    self.assertEqual(talk[i + 2], ("send", "send", "proxy"))
                    after += 1
                self.assertGreater(after, 10)

    def test_no_forward_waits_for_a_send(self):
        for behind in (True, False):
            log = self._logs(behind)[0]
            # The first stage receives no rows: a wait of its forward stream on an
            # event of another stream could only be the fence of a send.
            recorded = {e[2]: e[1] for e in log if e[0] == "record"}
            fences = [
                e
                for e in log
                if e[:2] == ("wait_event", "forward") and recorded.get(e[2]) == "comm"
            ]
            self.assertEqual(bool(fences), not behind)


class TestTheSwitch(CustomTestCase):
    def setUp(self):
        self.pp_size, self.depth, self.disaggregation = 3, 0, "null"
        patch = mock.patch.multiple(
            pp_send_behind_launch,
            get_parallel=lambda: SimpleNamespace(
                pp_size=self.pp_size, pp_async_batch_depth=self.depth
            ),
            get_disagg=lambda: SimpleNamespace(disaggregation_mode=self.disaggregation),
        )
        patch.start()
        self.addCleanup(patch.stop)
        self.s = SimpleNamespace(
            _pp_send_behind=None,
            _pp_dspark_launch_first=True,
            device="cpu",
            pp_group=SimpleNamespace(is_last_rank=False),
        )

    def _set(self, value):
        return set_internal_state(self.s, pp_send_behind_launch=value)

    def test_off_by_default(self):
        self.assertFalse(envs.SGLANG_PP_SEND_BEHIND_LAUNCH.get())
        self.assertIsNone(SchedulerPPMixin._pp_send_behind)

    def test_on_and_off_in_a_running_engine(self):
        self.assertTrue(self._set(1))
        self.assertIsInstance(self.s._pp_send_behind, SendBehindLaunch)
        self.assertTrue(self._set(0))
        self.assertIsNone(self.s._pp_send_behind)
        self.assertFalse(self._set(2))

    def test_the_last_stage_sends_no_rows(self):
        self.s.pp_group.is_last_rank = True
        self.assertTrue(self._set(1))
        self.assertIsNone(self.s._pp_send_behind)

    def test_a_launch_it_does_not_serve(self):
        self.assertIsNone(send_behind_launch_refusal(self.s))
        for owner, name, value in (
            (self.s, "_pp_dspark_launch_first", False),
            (self, "pp_size", 2),
            (self, "depth", 1),
            (self, "disaggregation", "prefill"),
        ):
            with self.subTest(name=name), mock.patch.object(owner, name, value):
                self.assertIsInstance(send_behind_launch_refusal(self.s), str)
                self.assertFalse(self._set(1))
                with self.assertLogs(pp_send_behind_launch.logger, "WARNING"):
                    set_send_behind_launch(self.s, True)
                self.assertIsNone(self.s._pp_send_behind)

    def test_switching_off_waits_for_every_send(self):
        self._set(1)
        behind, waited = self.s._pp_send_behind, []
        for i in range(UNWAITED_SENDS + 1):
            behind._sends.begin_round()
            behind._sends.add([SimpleNamespace(wait=lambda i=i: waited.append(i))])
        self.assertEqual(waited, [])
        self._set(0)
        self.assertEqual(waited, list(range(UNWAITED_SENDS + 1)))


if __name__ == "__main__":
    unittest.main()
