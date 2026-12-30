"""Seats beside a chunk (SGLANG_PP_SEAT_CHUNK_SHARERS) on the pipeline loop, on the
toy ring of pp_dspark_toy_ring.py as test_pp_even_seating_ring.py runs it.

The toy scheduler is given what --prefill-chunk-share-min-tokens gives the engine's:
a chunk of a long prompt keeps a floor, whole short prompts that have a seat join it,
and the long prompt takes the rest, so that one prefill batch ends some prompts and
not the other. The real loop, relay, DSpark round, split round, accept first and
output skip run those batches, with the real ``EvenSeating`` and decode turns, one of
each a stage. A run is right when the three stages took the same decisions and every
request got the output plain greedy decoding gives it.
"""

import random
import unittest
from unittest import mock

import test_pp_even_seating_ring as even_ring
import torch
from pp_dspark_toy_ring import (
    HIDDEN,
    PP,
    ToyBatch,
    ToyReq,
    ToyStage,
    toy_next,
)

from sglang.srt.managers.scheduler_components.decode_turns import PrefillDecodeTurns
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

CAP, CHUNK = even_ring.CAP, even_ring.CHUNK
FLOOR = 2
streams, long_prompt = even_ring.streams, even_ring.long_prompt


def _seating(on):
    class Seating(even_ring.RecordedSeating):
        def __init__(self, miscount=0):
            super().__init__(miscount)
            self.seat_chunk_sharers = on

        def decide(self, *, waiting, chunk_pending, **round_):
            # The toy's queue holds the request between two chunks; the engine's
            # waiting queue does not.
            return super().decide(
                waiting=waiting - chunk_pending, chunk_pending=chunk_pending, **round_
            )

    return Seating


def _share_ring(on, budget):
    """The toy ring with chunk sharing and, with a budget, decode turns."""
    real_next_prefill = ToyStage._next_prefill
    real_get_next = ToyStage.get_next_batch_to_run
    real_init = ToyStage.init_pp_loop_state

    def init(self):
        real_init(self)
        self.launched = 0
        self.turns = PrefillDecodeTurns(budget) if budget else None
        self.turn_slots = []

    def next_prefill(self, running_batch):
        batch = shared_chunk(self, running_batch)
        if batch is None:
            batch = real_next_prefill(self, running_batch)
        if batch is not None:
            self.launched += len(batch.extend_tokens)
        return batch

    def shared_chunk(self, running_batch):
        long = even_ring._chunked_req(self)
        if long is None or running_batch.batch_size() >= CAP:
            return None
        free = CAP - running_batch.batch_size() - 1
        seats = min(self.even_seating.decisions[-1][2].waiting, free)
        room, sharers = CHUNK - FLOOR, []
        for req in self.waiting[1:]:
            if len(sharers) < seats and len(req.prompt) <= room:
                sharers.append(req)
                room -= len(req.prompt)
        if not sharers:
            return None
        rest = len(long.prompt) - long.prompt_done
        take = min(rest, FLOOR + room)
        # An expanded chunk is counted anew, behind the ones that joined.
        reqs = [*sharers, long] if take > FLOOR else [long, *sharers]
        tokens, ends = [], []
        for req in reqs:
            start = req.prompt_done
            req.prompt_done += take if req is long else len(req.prompt)
            tokens += req.prompt[start : req.prompt_done]
            ends.append(req.prompt_done)
        self.waiting = [r for r in self.waiting if r.prompt_done < len(r.prompt)]
        return ToyBatch(
            reqs=reqs,
            forward_mode=ForwardMode.EXTEND,
            seq_lens=torch.tensor(ends, dtype=torch.int64),
            seq_lens_cpu=torch.tensor(ends, dtype=torch.int64),
            orig_seq_lens=torch.tensor(ends, dtype=torch.int64),
            req_pool_indices=torch.tensor([r.slot for r in reqs], dtype=torch.int64),
            contains_last_prefill_chunk=True,
            chunked_req=None if take == rest else long,
            extend_tokens=tokens,
        )

    def toy_prefill(self, batch, pp_proxy_tensors):
        rows = len(batch.extend_tokens)
        if self.rank > 0:
            assert pp_proxy_tensors["hidden_states"].shape[0] == rows
        if self.rank < PP - 1:
            hidden = PPProxyTensors({"hidden_states": torch.zeros((rows, HIDDEN))})
            return GenerationBatchResult(pp_hidden_states_proxy_tensors=hidden)
        # 0: a middle chunk's placeholder, which nobody may read.
        tokens = [
            0 if req is batch.chunked_req else toy_next(req.prompt)
            for req in batch.reqs
        ]
        return GenerationBatchResult(
            next_token_ids=torch.tensor(tokens, dtype=torch.int64),
            new_seq_lens=batch.seq_lens,
        )

    real_process = ToyStage.process_batch_result

    def process(self, batch, result):
        if not batch.forward_mode.is_extend():
            return real_process(self, batch, result)
        for i, req in enumerate(batch.reqs):
            if req is not batch.chunked_req and not req.finished():
                req.output_ids.append(int(result.next_token_ids[i]))
                req.kv_committed_len = len(req.prompt)
                self._maybe_finish(req)

    def get_next(self, running_batch, last_batch):
        plan = real_get_next(self, running_batch, last_batch)
        batch = plan.batch_to_run
        if self.turns is not None and batch is not None:
            if batch.forward_mode is ForwardMode.DECODE:
                self.turns.note_decode(_slot(self), self.launched)
        return plan

    return (
        mock.patch.object(even_ring, "RecordedSeating", _seating(on)),
        mock.patch.multiple(
            ToyStage,
            init_pp_loop_state=init,
            _next_prefill=next_prefill,
            _toy_prefill=toy_prefill,
            process_batch_result=process,
            get_next_batch_to_run=get_next,
        ),
        # What the rule reads to tell a last chunk.
        mock.patch.multiple(
            ToyStage, create=True, chunked_prefill_size=CHUNK, dynamic_chunk_sizer=None
        ),
        mock.patch.multiple(
            ToyReq,
            create=True,
            full_untruncated_fill_ids=property(lambda r: r.prompt),
            prefix_len=property(lambda r: r.prompt_done),
            pp_linker_verdict_pending=False,
        ),
    )


def _slot(stage):
    return next(
        i for i, batch in enumerate(stage.running_mbs) if batch is stage.running_batch
    )


def _turn_due(stage, running_batch):
    if stage.turns is None:
        return False
    slot = _slot(stage)
    due = stage.turns.due(
        slot,
        decodes=not running_batch.is_empty(),
        prefill_pending=bool(stage.waiting),
        prefill_tokens=stage.launched,
        num_slots=PP,
    )
    if due:
        stage.turn_slots.append((stage.iterations, slot, stage.launched))
    return due


class TestSharedChunksOnTheRing(even_ring.RingCase):
    def _run(self, requests, *, on, budget=0, **kwargs):
        a, b, c, d = _share_ring(on, budget)
        with a, b, c, d:
            ring, batches = self.check(
                requests, turn_due=_turn_due, accuracy=0.8, **kwargs
            )
            slots = [stage.turn_slots for stage in ring.stages]
        self.assertEqual(slots, [slots[0]] * PP)
        return ring, batches

    @staticmethod
    def _starts(batches, rid):
        """The round of a request's first and last prefill batch."""
        rounds = [b[0] for b in batches if b[2] in "PL" and rid in b[3]]
        return rounds[0], rounds[-1]

    def _read(self, num_streams, *, prompt_len=400):
        """``num_streams`` that decode, a long read from round 60, and one short
        prompt in the middle of it."""
        return [
            *streams(num_streams, max_new=200, seed=num_streams),
            long_prompt("long", prompt_len=prompt_len, arrival=60),
            long_prompt("short", prompt_len=4, arrival=75, max_new=30, seed=2),
        ]

    def test_one_short_prompt_during_a_long_read(self):
        # 0, 3 and 6 streams: the micro-batches hold equal numbers.
        for num in (0, 3, 6):
            for on in (False, True):
                with self.subTest(streams=num, on=on):
                    _, batches = self._run(self._read(num), on=on, seed=num)
                    short = self._starts(batches, "short")[0]
                    end = self._starts(batches, "long")[1]
                    if on:
                        self.assertLess(short, 75 + 2 * PP)
                        self.assertLess(short, end)
                    else:
                        self.assertGreater(short, end)

    def test_short_prompts_of_every_length_beside_a_read(self):
        """Batches that end one, two or no prompt, the long one before or behind
        the others, at random rounds."""
        for seed in range(6):
            for budget in (0, 5 * CHUNK):
                with self.subTest(seed=seed, budget=budget):
                    rng = random.Random(seed)
                    requests = streams(3, max_new=150, seed=seed)
                    requests.append(long_prompt("long", prompt_len=300, arrival=25))
                    requests += [
                        long_prompt(
                            f"w{i}",
                            prompt_len=rng.randint(1, CHUNK + 2),
                            arrival=rng.randrange(26, 60),
                            max_new=40,
                            seed=10 + i,
                        )
                        for i in range(7)
                    ]
                    requests.append(
                        long_prompt("long2", prompt_len=90, arrival=40, seed=3)
                    )
                    _, batches = self._run(requests, on=True, budget=budget, seed=seed)
                    beside = [b[3] for b in batches if "long" in b[3] and len(b[3]) > 1]
                    self.assertGreater(len(beside), 0)

    def test_the_decode_turns_keep_their_place(self):
        """The micro-batches that decode take a turn once the budget is spent, with
        the switch as without it."""
        budget = 6 * CHUNK
        for on in (False, True):
            with self.subTest(on=on):
                ring, batches = self._run(self._read(3), on=on, budget=budget, seed=5)
                first, last = self._starts(batches, "long")
                for slot in range(PP):
                    spent = [
                        tokens
                        for rnd, turn_slot, tokens in ring.stages[0].turn_slots
                        if turn_slot == slot and first <= rnd <= last
                    ]
                    self.assertGreater(len(spent), 4)
                    waited = max(b - a for a, b in zip(spent, spent[1:]))
                    # A turn waits for the ones of the other micro-batches.
                    self.assertLessEqual(waited, budget + PP * PP * CHUNK)

    def test_an_abort_of_a_request_that_shared_a_chunk(self):
        requests = self._read(3)
        self._run(
            requests,
            on=True,
            budget=5 * CHUNK,
            seed=8,
            aborts={"short": 90, "s1": 95},
            aborted=("short", "s1"),
        )


if __name__ == "__main__":
    unittest.main()
