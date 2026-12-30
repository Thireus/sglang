"""SGLANG_PP_DSPARK_ACCEPT_FIRST on the toy ring of pp_dspark_toy_ring.py.

The switch moves no work and changes no value: the last stage's output of a round in
two halves leaves in two messages, the accept before the draft and the chain behind
it. With it on, every stage must run the same rounds on the same rows, the first
stage must send the next one the same outputs, every request must get the same
output, and the two messages put together must be the one message. The first stage
must have processed a round's result and scheduled before it takes the round's chain.
"""

import ast
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pp_dspark_toy_ring as toy_ring
import torch
from pp_dspark_accept_first_fold import fold_accept_first_off
from pp_dspark_forced_fold import fold_forced_text_off
from pp_dspark_toy_ring import PP, ToyRing
from test_pp_dspark_split_round import (
    TestSplitRoundChangesNoOutput,
    ToyCard,
    _facts,
    _requests,
    _SplitCase,
)

from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_pp_dspark import PendingLastStageRound
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.speculative.dspark_components import dspark_pp_verify_schedule
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

SOURCES = (
    "environ.py",
    "managers/scheduler_pp_dspark.py",
    "managers/scheduler_pp_mixin.py",
    "speculative/dspark_components/dspark_pp_round.py",
)
ACCEPT = {
    "next_token_ids",
    "spec_accept_lens",
    "spec_new_seq_lens",
    "spec_bonus_tokens",
}
CHAIN = {"spec_next_chain"}


class FirstStageLog:
    """What the first stage did, in its order: the messages it took by their keys,
    the results it processed, its schedules and its launches."""

    def __init__(self, ring: ToyRing):
        self.events = []
        stage = ring.stages[0]
        recv, result = stage._recv_tensor_dict, stage.process_batch_result
        schedule, run = stage.get_next_batch_to_run, stage.run_batch

        def on_recv(all_gather_group=None):
            message = recv(all_gather_group=all_gather_group)
            keys = {k for k, v in message.items() if isinstance(v, torch.Tensor)}
            self.events.append("chain" if keys == CHAIN else "output")
            return message

        def on_result(batch, output):
            self.events.append("result")
            return result(batch, output)

        def on_schedule(running_batch, last_batch):
            self.events.append("schedule")
            return schedule(running_batch, last_batch)

        def on_run(batch, pp_proxy_tensors):
            self.events.append("launch")
            return run(batch, pp_proxy_tensors)

        stage.pp_group.recv_tensor_dict = on_recv
        stage.process_batch_result = on_result
        stage.get_next_batch_to_run = on_schedule
        stage.run_batch = on_run


class _AcceptCase(_SplitCase):
    def _run(
        self,
        requests,
        *,
        accept_first,
        split=True,
        launch_first=True,
        max_slots=0,
        **kwargs,
    ):
        with (
            envs.SGLANG_PP_DSPARK_SPLIT_ROUND.override(split),
            envs.SGLANG_PP_DSPARK_LAUNCH_FIRST.override(launch_first),
            envs.SGLANG_PP_DSPARK_ACCEPT_FIRST.override(accept_first),
            envs.SGLANG_PP_DSPARK_ACCEPT_FIRST_MAX_SLOTS.override(max_slots),
        ):
            ring = ToyRing(requests, **kwargs)
            card = ToyCard(ring, "mixed") if split else None
            log = FirstStageLog(ring)
            if split:
                # Before a round's draft, the last stage's newest message is that
                # round's accept (the switch on) or an older round's output.
                propose = ring.proposer.propose
                self.accepts_before_draft = []

                def on_propose(*, batch, **kw):
                    if card.log[-1][0] == "verify":
                        sent = [keys for rank, keys in ring.sent if rank == PP - 1]
                        self.accepts_before_draft.append(
                            bool(sent) and set(sent[-1]) == ACCEPT
                        )
                    return propose(batch=batch, **kw)

                ring.proposer.propose = on_propose
            ring.run(timeout=240)
        self.assertTrue(all(s._pp_dspark_chain_due is None for s in ring.stages))
        self.assertIsNone(ring.stages[-1]._pp_dspark_pending_round)
        return ring, card, log

    def _assert_same_run(self, off, on, label):
        want, got = _facts(off), _facts(on)
        for key in want:
            if key != "sent":
                self.assertEqual(got[key], want[key], f"{label}: {key}")
        # What the first and the middle stages send on is what they sent.
        for rank in range(PP - 1):
            self.assertEqual(got["sent"][rank], want["sent"][rank], f"{label}: {rank}")
        # The last stage's two messages, put together, are its one message.
        merged = []
        for keys in got["sent"][PP - 1]:
            if set(keys) == CHAIN:
                self.assertEqual(set(merged[-1]), ACCEPT, label)
                merged[-1] = {**merged[-1], **keys}
            else:
                merged.append(dict(keys))
        self.assertEqual(merged, want["sent"][PP - 1], f"{label}: last stage")

    def _assert_first_stage_order(self, log, label):
        """A chain is taken after its round's output came, its result was processed
        and the next schedule made, and before anything else arrives; a launch
        between the output and its result is the turn's own (exchange first)."""
        events = log.events
        chains = [i for i, event in enumerate(events) if event == "chain"]
        for i in chains:
            self.assertEqual(events[i - 2 : i], ["result", "schedule"], label)
            self.assertIn("output", events[i - 4 : i - 2], label)
            # The next thing the stage takes or runs is that round's launch, or
            # nothing of it when its requests are gone (or the ring has stopped).
            if i + 1 < len(events):
                self.assertIn(events[i + 1], ("launch", "output", "schedule"), label)
        return len(chains)


class TestAcceptFirstChangesNoOutput(_AcceptCase):
    def test_every_request_and_every_round_as_with_the_switch_off(self):
        chains = accepts = 0
        for label, (make, kwargs) in TestSplitRoundChangesNoOutput.SCENARIOS.items():
            with self.subTest(scenario=label):
                requests = make()
                off, _, _ = self._run(requests, accept_first=False, **kwargs)
                self.assertFalse(any(self.accepts_before_draft))
                on, card, log = self._run(requests, accept_first=True, **kwargs)
                self._assert_plain_greedy(on, requests)
                self._assert_same_run(off, on, label)
                # Every draft of a round in two halves came behind its accept.
                self.assertTrue(all(self.accepts_before_draft), label)
                taken = self._assert_first_stage_order(log, label)
                self.assertEqual(taken, len(self.accepts_before_draft), label)
                chains += taken
                sent = [keys for rank, keys in on.sent if rank == PP - 1]
                accepts += sum(set(keys) == ACCEPT for keys in sent)
        self.assertGreater(chains, 100)
        # Rounds that did not draft (the switch on auto) sent the accept alone.
        self.assertGreater(accepts, chains)

    def test_both_launch_orders(self):
        for launch_first in (False, True):
            for num, gap, chunk in ((1, 0, 1 << 30), (2, 1, 3), (3, 0, 2), (6, 2, 4)):
                with self.subTest(launch_first=launch_first, num=num):
                    requests = _requests(num, arrival_gap=gap, max_new=25)
                    kwargs = dict(chunk=chunk, seed=num, launch_first=launch_first)
                    off, _, _ = self._run(requests, accept_first=False, **kwargs)
                    on, _, log = self._run(requests, accept_first=True, **kwargs)
                    self._assert_plain_greedy(on, requests)
                    self._assert_same_run(off, on, f"{launch_first}, {num}")
                    self.assertGreater(self._assert_first_stage_order(log, num), 0)

    def test_scheduled_verify(self):
        """SGLANG_PP_DSPARK_VERIFY_SURVIVAL: the lengths ride the chain's message."""
        requests = _requests(6, arrival_gap=2, max_new=40)
        self.addCleanup(dspark_pp_verify_schedule.forget_threshold)
        with envs.SGLANG_PP_DSPARK_VERIFY_SURVIVAL.override(0.5):
            dspark_pp_verify_schedule.forget_threshold()
            off, _, _ = self._run(requests, accept_first=False, accuracy=0.8, seed=7)
            on, _, log = self._run(requests, accept_first=True, accuracy=0.8, seed=7)
        self.assertGreater(off.masked_rows, 0)
        self.assertEqual(on.masked_rows, off.masked_rows)
        self._assert_plain_greedy(on, requests)
        self._assert_same_run(off, on, "scheduled verify")
        self.assertGreater(self._assert_first_stage_order(log, "scheduled"), 20)

    def test_block_size_three(self):
        requests = _requests(5, arrival_gap=3)
        with (
            unittest.mock.patch.object(toy_ring, "WIDTH", 4),
            unittest.mock.patch.object(toy_ring, "GAMMA", 3),
        ):
            off, _, _ = self._run(requests, accept_first=False, accuracy=0.8, seed=11)
            on, _, _ = self._run(requests, accept_first=True, accuracy=0.8, seed=11)
        self._assert_plain_greedy(on, requests)
        self._assert_same_run(off, on, "block 3")

    def test_a_request_aborted_while_its_chain_is_due(self):
        """A client's abort at any turn around a round: the aborted request keeps
        what it had, the others their output, on every stage as without the
        switch."""
        requests = _requests(4, max_new=90)
        for abort_at in (40, 41, 42, 43, 44, 45):
            with self.subTest(abort_at=abort_at):
                kwargs = dict(accuracy=0.8, seed=6, aborts={"r1": abort_at})
                off, _, _ = self._run(requests, accept_first=False, **kwargs)
                on, _, log = self._run(requests, accept_first=True, **kwargs)
                self._assert_plain_greedy(on, requests, aborted={"r1"})
                self._assert_same_run(off, on, f"abort at {abort_at}")
                self._assert_first_stage_order(log, abort_at)

    def test_only_while_few_micro_batches_are_in_flight(self):
        """SGLANG_PP_DSPARK_ACCEPT_FIRST_MAX_SLOTS: with more slots in flight than
        the limit a round keeps its one message, and a round of either kind gives
        the same run."""
        alone = _requests(1, max_new=60)
        off, _, _ = self._run(alone, accept_first=False, accuracy=1.0)
        on, _, log = self._run(alone, accept_first=True, max_slots=1, accuracy=1.0)
        self._assert_same_run(off, on, "one stream, limit 1")
        # One stream holds one slot: every round of it sends its accept first.
        self.assertTrue(all(self.accepts_before_draft))
        self.assertGreater(self._assert_first_stage_order(log, "alone"), 8)
        many = _requests(6, arrival_gap=2, max_new=40)
        off, _, _ = self._run(many, accept_first=False, accuracy=0.8, seed=2)
        counts = {}
        for limit in (0, 1, 2):
            on, _, log = self._run(
                many, accept_first=True, max_slots=limit, accuracy=0.8, seed=2
            )
            self._assert_plain_greedy(on, many)
            self._assert_same_run(off, on, f"six requests, limit {limit}")
            counts[limit] = self._assert_first_stage_order(log, limit)
        # Three slots in flight for most of the run: the lower the limit, the
        # fewer rounds send in two messages.
        self.assertGreater(counts[0], counts[2])
        self.assertGreaterEqual(counts[2], counts[1])
        self.assertGreater(counts[0], 20)

    def test_the_trace_names_the_two_messages(self):
        """SGLANG_PP_ROUND_TRACE: the accept's send on the last stage and the
        chain's receive on the first are spans of their own, and the lines still
        tile each stage's time."""
        requests = _requests(1, max_new=80)
        with tempfile.TemporaryDirectory() as folder:
            with envs.SGLANG_PP_ROUND_TRACE.override(os.path.join(folder, "t")):
                on, _, _ = self._run(requests, accept_first=True, accuracy=1.0)
            self._assert_plain_greedy(on, requests)
            names = {}
            for stage in on.stages:
                stage._pp_round_trace.close()
                with open(stage._pp_round_trace.path) as file:
                    lines = [json.loads(line) for line in file]
                timed = [line for line in lines if "t0" in line]
                for before, after in zip(timed, timed[1:]):
                    self.assertEqual(before["t0"] + before["ns"], after["t0"])
                for line in timed:
                    if "s" in line:
                        self.assertEqual(sum(line["s"][1::2]), line["ns"])
                names[stage.rank] = set().union(
                    *(line["s"][0::2] for line in timed if "s" in line)
                )
        self.assertIn("recv_chain", names[0])
        self.assertIn("accept_send", names[PP - 1])
        self.assertNotIn("recv_chain", names[1] | names[PP - 1])
        self.assertNotIn("accept_send", names[0] | names[1])

    def test_without_the_split_round_nothing_changes(self):
        """Only a round in two halves sends its accept first."""
        requests = _requests(4, arrival_gap=2, max_new=30)
        off, _, _ = self._run(requests, accept_first=False, split=False)
        on, _, log = self._run(requests, accept_first=True, split=False)
        self._assert_plain_greedy(on, requests)
        self.assertEqual(_facts(on), _facts(off))
        self.assertNotIn("chain", log.events)


class TestTheAcceptMessage(CustomTestCase):
    def _stage(self, sent):
        stage = object.__new__(SchedulerPPMixin)
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_prebuilt=lambda: False),
            return_logprob=False,
            spec_algorithm=SimpleNamespace(is_dspark=lambda: True),
            reqs=[1],
        )
        stage.mbs = [batch]
        stage.send_output_work = []
        stage._pp_spec_relay = True
        stage._pp_commit_comm_work = lambda work: None
        stage.device_module = SimpleNamespace(
            Event=lambda: SimpleNamespace(record=lambda stream=None: None),
            current_stream=lambda: None,
        )
        stage._pp_send_dict_to_next_stage = lambda tensor_dict, **kw: (
            sent.append((dict(tensor_dict), kw)) or ["work"]
        )
        pending = PendingLastStageRound(batch=batch, round=None, batch_state={})
        return stage, pending

    def _result(self, **logits):
        output = SimpleNamespace(
            sampling_mask_output=None, auxiliary_device_output=None, **logits
        )
        return GenerationBatchResult(
            logits_output=output,
            next_token_ids=torch.arange(6),
            accept_lens=torch.tensor([3], dtype=torch.int32),
            new_seq_lens=torch.tensor([12]),
            next_draft_input=SimpleNamespace(bonus_tokens=torch.tensor([7])),
        )

    def test_the_accept_is_the_output_without_its_chain(self):
        with unittest.mock.patch(
            "sglang.srt.managers.scheduler_pp_mixin.get_exec",
            lambda: SimpleNamespace(
                features=SimpleNamespace(enable_return_routed_experts=False)
            ),
        ):
            for chain_follows in (True, False):
                sent = []
                stage, pending = self._stage(sent)
                stage._pp_dspark_send_accept(pending, self._result(), chain_follows)
                ((message, how),) = sent
                self.assertEqual(set(pending.accept_keys), ACCEPT)
                self.assertEqual(
                    set(message), ACCEPT | {"spec_chain_follows"}, chain_follows
                )
                self.assertIs(message["spec_chain_follows"], chain_follows)
                self.assertEqual(how["msg_type"], "output")
                self.assertIsNotNone(how["ready_event"])
                self.assertEqual(stage.send_output_work, ["work"])

    def test_an_output_with_more_than_the_accept_stays_one_message(self):
        for extra in ("sampling_mask_output", "auxiliary_device_output"):
            with self.subTest(extra=extra):
                sent = []
                stage, pending = self._stage(sent)
                result = self._result()
                setattr(result.logits_output, extra, object())
                stage._pp_dspark_send_accept(pending, result, True)
                self.assertEqual(sent, [])
                self.assertEqual(pending.accept_keys, ())


class TestTheFold(CustomTestCase):
    def test_the_fold_removes_the_switch_from_a_round(self):
        before = """
def finish(self, pending):
    result = self.stage.finish_round(pending.batch, pending.round)
    if self.switch.should_draft():
        chain = self.draft()
    else:
        self.drop()
    adopt(self, result)
    self.work = self.send_output(result)
"""
        after = """
def finish(self, pending):
    if self._pp_dspark_accept_first:
        pending.on_accept = lambda result, follows: self.send_accept(result, follows)
    result = self.stage.finish_round(
        pending.batch, pending.round, on_accept=pending.on_accept
    )
    if self.switch.should_draft():
        if on_accept is not None:
            on_accept(result, True)
        chain = self.draft()
    else:
        if on_accept is not None:
            on_accept(result, False)
        self.drop()
    if self._pp_dspark_accept_first and outputs.pop(KEY, False):
        self._pp_dspark_chain_due = (result,)
    else:
        adopt(self, result)
    if self._pp_dspark_accept_first and pending.accept_keys:
        self.work = self.send_chain()
    else:
        self.work = self.send_output(result)
"""
        folded = ast.dump(fold_accept_first_off(ast.parse(after)))
        self.assertEqual(folded, ast.dump(ast.parse(before)))
        other = after.replace("self.drop()", "self.drop(); self.extra()")
        self.assertNotEqual(
            ast.dump(fold_accept_first_off(ast.parse(other))),
            ast.dump(ast.parse(before)),
        )


@unittest.skipUnless(
    os.environ.get("SGLANG_TEST_PP_DSPARK_ACCEPT_FIRST_BASE_TREE"),
    "needs SGLANG_TEST_PP_DSPARK_ACCEPT_FIRST_BASE_TREE, the tree the switch was "
    "cut from",
)
class TestOffIsTheBaseProgram(CustomTestCase):
    def test_every_source_file_folds_to_the_base(self):
        base_root = (
            Path(os.environ["SGLANG_TEST_PP_DSPARK_ACCEPT_FIRST_BASE_TREE"])
            / "python/sglang/srt"
        )
        here = Path(__file__).resolve().parents[4] / "python/sglang/srt"
        for rel in SOURCES:
            with self.subTest(file=rel):
                base = ast.parse((base_root / rel).read_text())
                patched = ast.parse((here / rel).read_text())
                # SGLANG_PP_DSPARK_FORCED_TEXT came after this switch: off first.
                patched = fold_forced_text_off(patched)
                self.assertNotEqual(ast.dump(base), ast.dump(patched))
                self.assertEqual(
                    ast.dump(base), ast.dump(fold_accept_first_off(patched))
                )


if __name__ == "__main__":
    unittest.main()
