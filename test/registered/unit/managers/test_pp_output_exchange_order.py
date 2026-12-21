"""PP output exchange must not cross-deadlock with two microbatches in flight.

Each scheduler loop iteration, every PP rank sends one microbatch's output
downstream (the last rank returns it to rank 0, earlier ranks relay it on) and
receives another microbatch's output from upstream. NCCL p2p ops between a peer
pair are serialized on one stream, and a device send only completes on its own
while the peer's connection buffer has free slots (about two ops over NET/IB, so
any cross-node PP); after that it waits for the peer's matching recv. If every
rank posts its send first, each rank's send sits ahead of the recv its peer's
send is waiting for, and both GPUs hang. Model the worst case, where every send
must rendezvous with the peer's recv at the head of its stream.
"""

import unittest
from collections import deque
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers import scheduler_pp_mixin as pp_mod  # noqa: E402
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin  # noqa: E402
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _posted_output_ops(pp_rank, spec_relay, send_msg, recv_msg, **server_args):
    """Device p2p ops one PP2 rank posts for one output exchange, in stream order.

    Fences on this rank's own forward show up as ("wait", "own-forward").
    """
    ops = []
    scheduler = SchedulerPPMixin()
    scheduler._pp_spec_relay = spec_relay
    scheduler.pp_group = SimpleNamespace(is_first_rank=pp_rank == 0)
    scheduler.launch_event = "own-forward"
    scheduler.pp_comm_stream_ctx = nullcontext()
    scheduler.schedule_stream = None
    scheduler.copy_stream = SimpleNamespace(
        wait_stream=lambda stream: None, wait_event=lambda event: None
    )
    scheduler.copy_stream_ctx = nullcontext()
    scheduler.device_module = SimpleNamespace(
        Event=lambda: SimpleNamespace(record=lambda stream: None),
        current_stream=lambda: SimpleNamespace(
            wait_event=lambda event: ops.append(("wait", event))
        ),
    )
    scheduler._pp_prep_batch_result = lambda *args: SimpleNamespace(logits_output=None)

    def send(*args):
        ops.append(("send", send_msg))
        return []

    def recv():
        ops.append(("recv", recv_msg))
        return {}, None

    scheduler._pp_send_output_to_next_stage = send
    scheduler._pp_recv_dict_from_prev_stage = recv
    target = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        reqs=[object(), object()],
        contains_last_prefill_chunk=True,
        return_logprob=True,
    )
    with published_topology(
        role="scheduler", ranks={"world_rank": pp_rank}, pp_size=2, **server_args
    ):
        scheduler._pp_send_recv_and_preprocess_output_tensors(
            0,
            1,
            [None, target],
            [None, pp_mod.PPBatchMetadata(can_run_cuda_graph=False)],
            deque(),
            None,
        )
    return ops


class TestPPOutputExchangeOrder(CustomTestCase):
    def test_two_in_flight_output_exchange_does_not_cross_deadlock(self):
        for spec_relay in (False, True):
            with self.subTest(spec_relay=spec_relay):
                # Rank 1 (last) returns output A to rank 0 while rank 0 relays
                # output B (received last iteration) on to rank 1.
                streams = [
                    deque(_posted_output_ops(0, spec_relay, "relay-B", "output-A")),
                    deque(_posted_output_ops(1, spec_relay, "output-A", "relay-B")),
                ]
                self.assertEqual([len(s) for s in streams], [2, 2])
                while streams[0] or streams[1]:
                    heads = {streams[0][0], streams[1][0]}
                    kinds = sorted(kind for kind, _ in heads)
                    self.assertTrue(
                        kinds == ["recv", "send"] and len({m for _, m in heads}) == 1,
                        f"PP output exchange deadlocks: rank0={list(streams[0])}, "
                        f"rank1={list(streams[1])}",
                    )
                    streams[0].popleft()
                    streams[1].popleft()

    def test_only_first_rank_fences_output_recv_on_its_forward(self):
        """With the fence on, rank 0 must not post its output recv before its own
        forward finishes: an early recv holds an SM through the forward and hangs
        flashinfer MLA."""
        with envs.SGLANG_ENABLE_PP_OUTPUT_RECV_AFTER_FORWARD.override(True):
            self.assertEqual(
                _posted_output_ops(0, False, "relay", "output"),
                [("send", "relay"), ("wait", "own-forward"), ("recv", "output")],
            )
            # Later ranks receive relays that already exist, the spec relay
            # exchanges before its forward, and depth > 0 receives before launch.
            for pp_rank, spec_relay, server_args in (
                (1, False, {}),
                (0, True, {}),
                (0, False, {"pp_async_batch_depth": 1}),
            ):
                with self.subTest(
                    pp_rank=pp_rank, spec_relay=spec_relay, **server_args
                ):
                    ops = _posted_output_ops(
                        pp_rank, spec_relay, "relay", "output", **server_args
                    )
                    self.assertNotIn(("wait", "own-forward"), ops)


def _last_stage_for_split(pp_size, ops, queue):
    """A last stage whose output exchange logs what it posts; the send and the
    receive are the mixin's own."""
    scheduler = SchedulerPPMixin()
    scheduler._pp_spec_relay = True
    scheduler.pp_group = SimpleNamespace(is_first_rank=False, is_last_rank=True)
    scheduler.launch_event = None
    scheduler.pp_comm_stream_ctx = nullcontext()
    scheduler.schedule_stream = None
    scheduler.copy_stream = SimpleNamespace(
        wait_stream=lambda stream: None, wait_event=lambda event: None
    )
    scheduler.copy_stream_ctx = nullcontext()
    scheduler.device_module = SimpleNamespace(
        Event=lambda: SimpleNamespace(record=lambda stream: None),
        current_stream=lambda: SimpleNamespace(wait_event=lambda event: None),
    )
    scheduler._pp_prep_batch_result = lambda *args: SimpleNamespace(logits_output=None)
    scheduler._pp_send_dict_to_next_stage = lambda tensors, **kw: (
        ops.append(("send", tensors["round"])) or []
    )
    scheduler._pp_recv_dict_from_prev_stage = lambda: (
        ops.append(("recv", "relay")) or ({}, None)
    )

    def decode_batch():
        return SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            reqs=[object(), object()],
            contains_last_prefill_chunk=True,
            return_logprob=False,
        )

    scheduler.mbs = [decode_batch() for _ in range(pp_size)]
    # Each launched micro-batch has its metadata; upstream reads its
    # pd_local_result before the exchange.
    scheduler.mb_metadata = [
        pp_mod.PPBatchMetadata(can_run_cuda_graph=False) for _ in range(pp_size)
    ]
    scheduler.last_rank_comm_queue = queue
    scheduler.send_output_work = []
    scheduler.pp_outputs = None
    return scheduler


class TestSplitRoundExchange(CustomTestCase):
    """SGLANG_PP_DSPARK_SPLIT_ROUND: the last stage launches a verify round in one
    iteration and sends its output from the next, after the round's second half."""

    def test_an_iteration_that_began_a_round_only_receives(self):
        """Its exchange posts the receive and takes nothing from the output queue:
        the round's output is not there yet. Today's exchange would take it."""
        ops, queue = [], deque()
        scheduler = _last_stage_for_split(3, ops, queue)
        with published_topology(role="scheduler", ranks={"world_rank": 2}, pp_size=3):
            got = scheduler._pp_dspark_recv_outputs(0, 1)
            self.assertEqual(ops, [("recv", "relay")])
            self.assertEqual(len(got), 3)
            self.assertIsNotNone(got[1])
            # The micro-batches themselves are as they were.
            self.assertTrue(all(mb is not None for mb in scheduler.mbs))
            with self.assertRaises(IndexError):
                scheduler._pp_send_recv_and_preprocess_output_tensors(
                    0, 1, scheduler.mbs, scheduler.mb_metadata, queue, None
                )

    def test_the_last_stage_keeps_send_then_receive(self):
        """Per iteration the last stage of three still posts one output send, then
        one receive, as an even rank does today: the send is the previous round's
        (posted with its second half), the receive this iteration's. An odd last
        rank receives first today, an order the split does not keep, so the switch
        is refused there (dspark_pp_launch.split_round_refusal)."""
        ops, queue = [], deque()
        scheduler = _last_stage_for_split(3, ops, queue)
        with published_topology(role="scheduler", ranks={"world_rank": 2}, pp_size=3):
            # Today: iteration n sends round n's output, then receives.
            queue.append((None, SimpleNamespace(tensors={"round": "n"})))
            scheduler._pp_send_recv_and_preprocess_output_tensors(
                0, 1, scheduler.mbs, scheduler.mb_metadata, queue, None
            )
            today = [kind for kind, _ in ops]
            ops.clear()
            # Split: iteration n sends round n - 1's output with its second half,
            # then begins round n and receives.
            queue.append((None, SimpleNamespace(tensors={"round": "n - 1"})))
            scheduler.send_output_work = scheduler._pp_send_output_to_next_stage(
                2, scheduler.mbs, queue, None
            )
            scheduler._pp_dspark_recv_outputs(0, 1)
        self.assertEqual(today, ["send", "recv"])
        self.assertEqual(ops, [("send", "n - 1"), ("recv", "relay")])
        self.assertEqual(len(queue), 0)


def _ring_streams(rounds, split):
    """What three stages post on their communication streams, in order, with every
    micro-batch a verify round, launch first, depth 0 (read off event_loop_pp).
    ("send" | "recv", kind, round, peer): a proxy goes 0 -> 1 -> 2, an output goes
    2 -> 0 -> 1 -> 2, relayed one iteration after it was received. ``split``: the
    last stage sends round n - 1's output before it receives proxy n."""
    streams = [deque(), deque(), deque()]

    def post(rank, op, kind, n, peer):
        if 0 <= n < rounds:
            streams[rank].append((op, kind, n, peer))

    for n in range(rounds + 4):
        # Stage 0: launch; relay the output received one iteration ago, receive
        # the last stage's; then its proxy.
        post(0, "send", "output", n - 3, 1)
        post(0, "recv", "output", n - 2, 2)
        post(0, "send", "proxy", n, 1)
        # Stage 1 (odd: receives before it relays).
        post(1, "recv", "proxy", n, 0)
        post(1, "recv", "output", n - 2, 0)
        post(1, "send", "output", n - 3, 2)
        post(1, "send", "proxy", n, 2)
        # The last stage.
        if split:
            post(2, "send", "output", n - 1, 0)
            post(2, "recv", "proxy", n, 1)
        else:
            post(2, "recv", "proxy", n, 1)
            post(2, "send", "output", n, 0)
        post(2, "recv", "output", n - 2, 1)
    return streams


def _drain(streams):
    """The worst case: an operation completes only with its peer's matching one,
    each at the head of its stream. Returns what is left when nothing moves."""
    moved = True
    while moved:
        moved = False
        for rank, stream in enumerate(streams):
            if not stream or stream[0][0] != "send":
                continue
            _, kind, n, peer = stream[0]
            if streams[peer] and streams[peer][0] == ("recv", kind, n, rank):
                stream.popleft()
                streams[peer].popleft()
                moved = True
    return [list(stream) for stream in streams]


class TestSplitRoundRingOrder(CustomTestCase):
    def test_three_stages_drain_with_the_last_stage_split(self):
        """One stream a stage and rendezvous sends: today's order drains, and so
        does the order with the last stage's verify round in two halves, where the
        output send moved ahead of the proxy receive."""
        for split in (False, True):
            with self.subTest(split=split):
                streams = _ring_streams(rounds=12, split=split)
                self.assertEqual([len(s) for s in streams], [36, 48, 36])
                self.assertEqual(_drain(streams), [[], [], []])

    def test_the_model_does_see_a_cross_wait(self):
        """The same model on the order the parity rule forbids: two stages that
        both send first never drain."""
        streams = [
            deque([("send", "output", 0, 1), ("recv", "output", 1, 1)]),
            deque([("send", "output", 1, 0), ("recv", "output", 0, 0)]),
        ]
        self.assertEqual([len(s) for s in _drain(streams)], [2, 2])


class TestPPOutputSkipWhileCapturingRoutedExperts(CustomTestCase):
    def test_middle_prefill_chunks_keep_their_output_message(self):
        """The output message carries a chunk's routed experts to the first
        stage; skipping it returns zeros for that chunk's tokens."""
        middle_chunk = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            reqs=[object()],
            pp_linker_load=False,
            contains_last_prefill_chunk=False,
            return_logprob=False,
        )
        with envs.SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM.override(True):
            for capturing in (False, True):
                features = SimpleNamespace(enable_return_routed_experts=capturing)
                with (
                    self.subTest(capturing=capturing),
                    mock.patch.object(
                        pp_mod,
                        "get_exec",
                        return_value=SimpleNamespace(features=features),
                    ),
                ):
                    self.assertEqual(
                        pp_mod._pp_can_skip_output_comm(middle_chunk), not capturing
                    )


if __name__ == "__main__":
    unittest.main()
