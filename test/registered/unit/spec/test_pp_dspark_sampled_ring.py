"""Sampled rounds on the toy ring of pp_dspark_toy_ring.py.

The toy ring runs its batches without sampling info, so its accept is the greedy one
and nothing reads the draft's step logits. Here the last stage has the real sampling
state (a ``SamplingParamsPool`` and each micro-batch's ``SamplingBatchInfo``), the toy
target calls two tokens per history, and the draft draws its chain from step logits of
its own that it writes to one static buffer, as the draft graph does. The real stash
carries them to the verify of the next turn of the ring and the real accept reads them
(its Triton kernel in torch).

Being right here means: a greedy request says what it says alone, whatever it shares a
micro-batch with; a sampled one says only what the target calls, as often as the target
calls it; every verify reads the step logits its own chain was drawn from, also while a
request ends or is cancelled between the two halves of a round; and the switches that
move host work (SGLANG_PP_DSPARK_SPLIT_ROUND, SGLANG_PP_DSPARK_ACCEPT_FIRST) give the
same run, draw for draw.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import test_pp_dspark_split_round as split_round
import torch
from pp_dspark_toy_ring import GAMMA, PP, VOCAB, WIDTH, ToyRing, plain_output, toy_next
from test_pp_dspark_split_round import _facts, _requests, _SplitCase, _with_stops
from test_pp_dspark_verify_sampling import ACCEPT, INFO, POOL, _chain_sampling_torch

from sglang.srt.environ import envs
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool
from sglang.srt.speculative.dspark_components.dspark_draft import (
    DraftBlockResult,
    DraftProposal,
    resolve_draft_params,
)
from sglang.srt.speculative.dspark_components.dspark_pp_stash import DsparkPPStash
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

SLOTS = 32
# The target calls the greedy token of a history this often, one other token else.
FIRST = 0.7
_NEVER = -40.0


def _other(token: int) -> int:
    return token - 1 if token > 3 else VOCAB - 1


def _call(history, share):
    """The log-probabilities of the two tokens a history may continue with."""
    row = torch.full((VOCAB,), _NEVER)
    token = toy_next(history)
    row[token] = torch.log(torch.tensor(share))
    row[_other(token)] = torch.log(torch.tensor(1.0 - share))
    return row


def _draft_share(history) -> float:
    """The draft is wrong about the target, and differently after each history: a
    verify that read another chain's step logits would accept at a wrong rate."""
    return 0.9 if sum(history) % 2 else 0.35


class SampledRing(ToyRing):
    def __init__(self, requests, **kwargs):
        super().__init__(requests, **kwargs)
        last = self.stages[-1]
        kinds = {r["rid"]: r.get("sampled", True) for r in requests}
        self.pool = SamplingParamsPool(num_rows=SLOTS, vocab_size=VOCAB, device="cpu")
        reqs = list(self.per_stage_reqs[-1].values())
        for req in reqs:
            self._add_sampling(req, sampled=kinds[req.rid])
        self.pool.admit(reqs)
        # The verify's plan and the draft read a launch's sampling state.
        for name in ("run_batch", "_pp_dspark_run_batch_begin"):
            setattr(last, name, self._with_launch_state(getattr(last, name)))
        self._toy_forward = last.toy_forward
        last.toy_forward = self._forward
        self.proposer.propose = self._propose
        self.static_logits = torch.zeros((WIDTH * PP, GAMMA, VOCAB))
        # (rid, seq_len) -> the step logits and the tokens of the chain drafted there.
        self.drawn = {}
        self.chains_read = 0
        self.rows_without_chain = 0
        self.draws = torch.Generator().manual_seed(kwargs.get("seed", 0))
        self._take = self.last_stage.stash.take
        self.last_stage.stash.take = self._on_take

    @staticmethod
    def _add_sampling(req, *, sampled):
        req.sampling_params = SimpleNamespace(
            temperature=1.0,
            top_p=1.0,
            top_k=TOP_K_ALL if sampled else 1,
            min_p=0.0,
            sampling_seed=None,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            repetition_penalty=1.0,
            min_new_tokens=0,
            watermark=None,
            custom_params=None,
        )
        req.kv = SimpleNamespace(req_pool_idx=req.slot)
        req.filler_seed = 0
        req.penalty_index = None
        req.logit_bias_entries = None
        req.grammar = None
        req.custom_logit_processor = None
        req.return_sampling_mask = False
        req.sampling_logprobs_mode = None

    def _with_launch_state(self, run):
        def launch(batch, pp_proxy_tensors):
            if not batch.forward_mode.is_extend():
                if batch.sampling_info is None:
                    batch.sampling_info = SamplingBatchInfo(
                        vocab_size=VOCAB, device="cpu"
                    )
                slots = batch.req_pool_indices
                batch.sampling_info.set_launch_state(
                    batch.reqs, self.pool.gather(slots, slots), num_prefill_rows=0
                )
                top_ks = [int(r.sampling_params.top_k) for r in batch.reqs]
                state = batch.spec_info.alloc_state
                state.max_top_k = max(top_ks)
                state.uniform_top_k_value = top_ks[0] if len(set(top_ks)) == 1 else None
            return run(batch, pp_proxy_tensors)

        return launch

    # ---- the target and the draft --------------------------------------------------

    def _forward(self, forward_batch, pp_proxy_tensors):
        result = self._toy_forward(forward_batch, pp_proxy_tensors)
        logits = result.logits_output.next_token_logits
        width = logits.shape[0] // len(forward_batch.reqs)
        for row, req in enumerate(forward_batch.reqs):
            history = self.last_rows[req.rid]
            for col in range(width):
                end = len(history) - width + col + 1
                logits[row * width + col] = _call(history[:end], FIRST)
            if result.next_token_ids is not None and req.sampling_params.top_k != 1:
                probs = logits[row].softmax(dim=-1)
                result.next_token_ids[row] = self._draw(probs)
        return result

    def _draw(self, probs) -> int:
        return int(torch.multinomial(probs, 1, generator=self.draws))

    def _propose(self, *, batch, draft_input, sampling_info, bs, **kwargs):
        self.proposer.num_proposals += 1
        params = resolve_draft_params(sampling_info=sampling_info, bs=bs, device="cpu")
        new_seq_lens = draft_input.new_seq_lens.tolist()
        bonus = draft_input.bonus_tokens.tolist()
        tokens = self.proposer.static_tokens
        for row, req in enumerate(batch.reqs):
            history = self.last_rows[req.rid][: new_seq_lens[row]] + [bonus[row]]
            for col in range(GAMMA):
                logits = _call(history, _draft_share(history))
                self.static_logits[row, col] = logits
                token = (
                    int(logits.argmax())
                    if bool(params.greedy_mask[row])
                    else self._draw(logits.softmax(dim=-1))
                )
                tokens[row, col] = token
                history = history + [token]
            self.drawn[req.rid, new_seq_lens[row]] = (
                self.static_logits[row].clone(),
                tokens[row].clone(),
            )
        block = DraftBlockResult(
            draft_tokens=tokens[:bs],
            corrected_logits=self.static_logits[:bs],
            greedy_mask=params.greedy_mask,
            temperatures=params.temperatures,
            greedy_draft=False,
        )
        return DraftProposal(
            draft_block_ids=torch.zeros((bs, GAMMA), dtype=torch.int64),
            draft_block=block,
            folded=True,
        )

    def _on_take(self, *, rids, seq_lens, draft_tokens, vocab):
        got = self._take(
            rids=rids, seq_lens=seq_lens, draft_tokens=draft_tokens, vocab=vocab
        )
        for row, (rid, seq_len) in enumerate(zip(rids, seq_lens)):
            drawn = self.drawn.get((rid, seq_len))
            if drawn is None:
                self.rows_without_chain += 1
                continue
            logits, tokens = drawn
            assert torch.equal(draft_tokens[row], tokens), f"{rid}: another chain"
            assert torch.equal(got[row], logits), f"{rid}: another chain's logits"
            self.chains_read += 1
        return got


def _mixed(requests, greedy=()):
    for r in requests:
        r["sampled"] = r["rid"] not in greedy
    return requests


class _SampledCase(_SplitCase):
    def setUp(self):
        super().setUp()
        exec_ns = SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=False),
            features=SimpleNamespace(
                enable_watermark=False,
                watermark_algorithm=None,
                enable_custom_logit_processor=False,
            ),
        )
        spec_ns = SimpleNamespace(speculative_algorithm="DSPARK")
        for target, value in (
            (f"{ACCEPT}.chain_speculative_sampling_triton", _chain_sampling_torch),
            (f"{POOL}.get_exec", lambda: exec_ns),
            ("sglang.srt.sampling.watermarking.runtime.get_exec", lambda: exec_ns),
            (f"{POOL}.get_spec", lambda: spec_ns),
            (f"{INFO}.get_exec", lambda: exec_ns),
        ):
            patch = mock.patch(target, value)
            patch.start()
            self.addCleanup(patch.stop)
        patch = mock.patch.object(split_round, "ToyRing", SampledRing)
        patch.start()
        self.addCleanup(patch.stop)

    def _sampled_run(self, requests, *, split, accept_first=False, **kwargs):
        torch.manual_seed(kwargs.get("seed", 0))
        with envs.SGLANG_PP_DSPARK_ACCEPT_FIRST.override(accept_first):
            ring, card = self._run(requests, split=split, **kwargs)
        self.assertGreater(ring.chains_read, 0)
        # A one-hot stands in for step logits nobody has: right for a request merged
        # in without a chain, a lost entry for any other.
        self.assertEqual(ring.last_stage.stash.num_missed_rows, ring.rows_without_chain)
        # Nothing of a request that is gone stays behind.
        self.assertEqual(len(ring.last_stage.stash), 0)
        return ring, card

    def _assert_outputs(self, ring, requests, aborted=()):
        """Every stage's output of every request; returns how often a sampled one
        said the target's first call, and out of how many."""
        first = total = 0
        for r in requests:
            outputs = [stage.finished_rids[r["rid"]] for stage in ring.stages]
            self.assertTrue(all(o == outputs[0] for o in outputs), r["rid"])
            out = outputs[0]
            if r["rid"] in aborted:
                self.assertLess(len(out), r["max_new"])
            elif r.get("stop") is None:
                self.assertEqual(len(out), r["max_new"])
            if not r["sampled"]:
                want = plain_output(r["prompt"], r["max_new"], r.get("stop"))
                self.assertEqual(out, want[: len(out)], r["rid"])
                continue
            # The first token is the prompt pass's, which this ring decides greedily.
            for i in range(1, len(out)):
                token = toy_next(r["prompt"] + out[:i])
                self.assertIn(out[i], (token, _other(token)), (r["rid"], i))
                first += out[i] == token
                total += 1
        return first, total

    def _assert_same_run(self, off, on, label):
        want, got = _facts(off), _facts(on)
        for key in want:
            # SGLANG_PP_DSPARK_ACCEPT_FIRST sends the last stage's output in two
            # messages (test_pp_dspark_accept_first.py puts them together).
            if key != "sent":
                self.assertEqual(got[key], want[key], f"{label}: {key}")

    def _arms(self, requests, label, aborted=(), **kwargs):
        """The run as one round, in two halves, and in two halves with the accept
        first: one and the same. Returns the first and the cards of the others."""
        whole, _ = self._sampled_run(requests, split=False, **kwargs)
        self._assert_outputs(whole, requests, aborted)
        cards = []
        for accept_first in (False, True):
            ring, card = self._sampled_run(
                requests,
                split=True,
                accept_first=accept_first,
                done_early="mixed",
                **kwargs,
            )
            self._assert_outputs(ring, requests, aborted)
            self._assert_same_run(whole, ring, f"{label}, accept first {accept_first}")
            cards.append(card)
        return whole, cards


class TestSampledRing(_SampledCase):
    def test_one_stream_a_slot_loses_no_step_logits(self):
        """Three requests, one a micro-batch slot, so three chains are on the ring at
        once: each verify finds the step logits of its own chain, none is missing, and
        two drafts between a chain and its verify force a copy of them."""
        requests = _mixed(_requests(3, max_new=60), greedy=("r1",))
        whole, _ = self._arms(requests, "one a slot", seed=3)
        self.assertEqual(whole.last_stage.stash.num_missed_rows, 0)
        self.assertGreater(whole.last_stage.stash.num_spilled_rows, 30)

    def test_one_stream_alone_copies_nothing(self):
        requests = _mixed(_requests(1, max_new=60))
        whole, _ = self._arms(requests, "alone", seed=1)
        self.assertEqual(whole.last_stage.stash.num_missed_rows, 0)
        self.assertEqual(whole.last_stage.stash.num_spilled_rows, 0)

    def test_a_request_ends_and_one_is_cancelled_between_the_halves(self):
        """Six requests in three slots, two of them greedy: one is cancelled at each
        of six turns around a round, others reach their length while another slot's
        verify is on the card. Nobody else's output moves, no chain loses its step
        logits, nothing of the gone requests stays."""
        cancelled = ended = 0
        for abort_at in range(30, 36):
            with self.subTest(abort_at=abort_at):
                requests = _mixed(_requests(6, max_new=36), greedy=("r2", "r4"))
                _, cards = self._arms(
                    requests,
                    f"cancel at {abort_at}",
                    aborted=("r1",),
                    seed=6,
                    aborts={"r1": abort_at},
                )
                cancelled += sum(card.aborts_between_halves for card in cards)
                ended += sum(card.finished_between_halves for card in cards)
        self.assertGreater(cancelled, 0)
        self.assertGreater(ended, cancelled)

    def test_a_greedy_request_beside_sampled_ones_stays_greedy(self):
        requests = _requests(7, arrival_gap=2, max_new=40)
        requests = _mixed(_with_stops(requests, 25), greedy=("r0", "r3", "r6"))
        for r in requests:
            if r["sampled"]:
                del r["stop"]
        self._arms(requests, "mixed", seed=5, max_micro_batch=3, chunk=4)

    def test_sampled_requests_say_what_the_target_calls_as_often(self):
        """The accept corrects for what the draft drew from, so the share of the
        target's first call is the target's, whatever the draft thinks."""
        first = total = 0
        for seed in range(4):
            requests = _mixed(_requests(6, seed=seed, arrival_gap=1, max_new=150))
            ring, _ = self._sampled_run(requests, split=True, seed=seed)
            counts = self._assert_outputs(ring, requests)
            first, total = first + counts[0], total + counts[1]
        self.assertGreater(total, 3500)
        spread = (FIRST * (1 - FIRST) / total) ** 0.5
        self.assertLess(abs(first / total - FIRST), 4 * spread, (first, total))


class TestTheRingSeesABrokenStash(_SampledCase):
    """Controls: each breaks the carrying of the step logits, and must be seen."""

    def test_a_buffer_the_next_draft_overwrites(self):
        requests = _mixed(_requests(3, max_new=60))
        with mock.patch.object(DsparkPPStash, "spill_borrowed", lambda self: None):
            with self.assertRaisesRegex(AssertionError, "another chain's logits"):
                self._sampled_run(requests, split=False, seed=3)
            # One stream never notices.
            self._sampled_run(requests[:1], split=False, seed=3)

    def test_an_entry_dropped_too_early(self):
        requests = _mixed(_requests(3, max_new=60))
        put = DsparkPPStash.put

        def lossy(stash, *, rids, seq_lens, **kwargs):
            put(stash, rids=rids, seq_lens=seq_lens, **kwargs)
            if rids[0] == "r2" and seq_lens[0] > 40:
                stash.drop("r2")

        with mock.patch.object(DsparkPPStash, "put", lossy):
            with self.assertRaisesRegex(AssertionError, "another chain's logits"):
                self._sampled_run(requests, split=False, seed=3)


if __name__ == "__main__":
    unittest.main()
