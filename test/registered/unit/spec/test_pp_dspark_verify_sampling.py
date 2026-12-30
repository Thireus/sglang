"""The last pipeline stage's verify round on real sampling state.

The toy ring runs its batches without a sampling info, so the round's sampling
stages (bound to the block, adjusted after the launch, accepted, committed) never
ran there on the objects a launch gives them. Here ``DSparkPPLastStage._run_verify``
runs on a real ``SamplingParamsPool`` and ``SamplingBatchInfo`` with the real
pipeline, accept and penalty state, beside the single-stage step's own sequence
(``DSparkWorkerV2``'s: bind_verify, adjust, accept_and_finalize, commit) on a second
copy of the same state. Both must commit the same tokens and leave the same penalty
counts, round after round, for greedy, sampled, penalised, biased and grammar rows.
"""

import random
import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.constrained.base_grammar_backend import BaseGrammarObject
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.host_verify_tree import HostVerifyTree
from sglang.srt.sampling.logit_bias import LogitBiasEntries
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool
from sglang.srt.sampling.sampling_pipeline import SamplingPipeline
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dspark_components.dspark_draft import (
    DraftBlockResult,
    resolve_draft_params,
)
from sglang.srt.speculative.dspark_components.dspark_pp_relay import DSparkPPRelayInput
from sglang.srt.speculative.dspark_components.dspark_pp_round import DSparkPPLastStage
from sglang.srt.speculative.dspark_components.dspark_pp_stash import DsparkPPStash
from sglang.srt.speculative.dspark_components.dspark_switch import DsparkPPSwitch
from sglang.srt.speculative.dspark_components.dspark_verify import (
    TargetVerifyExecutor,
    TargetVerifyResult,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSync
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

VOCAB = 48
WIDTH = 6
GAMMA = 5
SLOTS = 16
POOL = "sglang.srt.sampling.sampling_params_pool"
INFO = "sglang.srt.sampling.sampling_batch_info"
ACCEPT = "sglang.kernels.ops.speculative.dspark.dspark_accept"


class _ModGrammar(BaseGrammarObject):
    """A grammar whose allowed tokens depend on how many it accepted: token t is
    allowed at step n when (t + n) % 3 == 0. Its mask is packed as xgrammar's: 32
    tokens an int32, a set bit allows the token (the verify's tree walk reads the
    parent row's bits)."""

    def __init__(self):
        super().__init__()
        self.steps = 0
        self.accepted = []

    def _allows(self, token: int, step: int) -> bool:
        return (token + step) % 3 == 0

    def accept_token(self, token: int) -> None:
        if not self._allows(token, self.steps):
            raise ValueError(f"token {token} refused at step {self.steps}")
        self.accepted.append(token)
        self.steps += 1

    def rollback(self, k: int):
        self.steps -= k
        del self.accepted[len(self.accepted) - k :]

    def is_terminated(self):
        return False

    def allocate_vocab_mask(self, vocab_size: int, batch_size: int, device):
        return torch.full(
            (batch_size, (vocab_size + 31) // 32), -1, dtype=torch.int32, device=device
        )

    def fill_vocab_mask(self, vocab_mask: torch.Tensor, idx: int) -> None:
        words = [0] * vocab_mask.shape[1]
        for token in range(VOCAB):
            if self._allows(token, self.steps):
                words[token // 32] |= 1 << (token % 32)
        vocab_mask[idx] = torch.tensor(
            [w - (1 << 32) if w >= 1 << 31 else w for w in words], dtype=torch.int32
        )

    @staticmethod
    def move_vocab_mask(vocab_mask: torch.Tensor, device) -> torch.Tensor:
        return vocab_mask.to(device)

    @staticmethod
    def apply_vocab_mask(logits: torch.Tensor, vocab_mask: torch.Tensor) -> None:
        tokens = torch.arange(logits.shape[-1])
        words = vocab_mask[:, tokens // 32].to(torch.int64)
        allowed = (words >> (tokens % 32)) & 1
        logits.masked_fill_(allowed == 0, float("-inf"))

    def copy(self):
        return _ModGrammar()


def _chain_sampling_torch(
    predicts,
    accept_index,
    accept_token_num,
    candidates,
    retrive_index,
    retrive_next_token,
    retrive_next_sibling,
    uniform_samples,
    uniform_samples_for_final_sampling,
    target_probs,
    draft_probs,
    threshold_single,
    threshold_acc,
    deterministic,
    *,
    block_verification: bool = False,
):
    """The chain rule of the sampled accept in torch, for a host without a card
    (the kernel is Triton): draft i commits with probability min(1, p / q); the
    token after the last committed one is drawn from the residual, or from the
    target's row when every draft committed."""
    bs, width = candidates.shape
    for b in range(bs):
        n = 0
        final = None
        while n < width - 1:
            token = int(candidates[b, n + 1])
            p, q = target_probs[b, n], draft_probs[b, n]
            if float(uniform_samples[b, n]) * float(q[token]) < float(p[token]):
                # A committed draft is its row's prediction: a verify length that
                # cuts the accept here reads it as the bonus.
                predicts[int(retrive_index[b, n])] = token
                n += 1
                continue
            final = torch.relu(p - q)
            if float(final.sum()) <= 0.0:
                final = p
            break
        if final is None:
            final = target_probs[b, n]
        cdf = torch.cumsum(final.double() / final.double().sum(), dim=0)
        draw = float(uniform_samples_for_final_sampling[b])
        bonus = int(torch.searchsorted(cdf, torch.tensor(draw, dtype=cdf.dtype)))
        bonus = min(bonus, final.shape[0] - 1)
        accept_index[b] = retrive_index[b]
        accept_token_num[b] = n
        predicts[int(retrive_index[b, n])] = bonus


def _req(slot, *, grammar=None, logit_bias=None, **params):
    values = dict(
        temperature=1.0,
        top_p=1.0,
        top_k=TOP_K_ALL,
        min_p=0.0,
        sampling_seed=None,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.0,
        min_new_tokens=0,
        watermark=None,
        custom_params=None,
    )
    values.update(params)
    return SimpleNamespace(
        rid=f"r{slot}",
        kv=SimpleNamespace(req_pool_idx=slot),
        sampling_params=SimpleNamespace(**values),
        filler_seed=0,
        penalty_index=None,
        output_ids=[],
        logit_bias_entries=(
            None if logit_bias is None else LogitBiasEntries.parse(logit_bias)
        ),
        grammar=grammar,
        custom_logit_processor=None,
        return_sampling_mask=False,
        sampling_logprobs_mode=None,
    )


# The request kinds a micro-batch mixes; a greedy row is top_k 1.
KINDS = {
    "greedy": dict(top_k=1),
    "sampled": dict(temperature=1.3, top_p=0.9, top_k=20, min_p=0.02),
    "sampled_plain": dict(temperature=0.8),
    "frequency": dict(top_k=1, frequency_penalty=1.5),
    "presence_sampled": dict(temperature=1.1, presence_penalty=0.9),
    "repetition": dict(top_k=1, repetition_penalty=1.4),
    "bias": dict(top_k=1, logit_bias={"5": 30.0, "7": -100.0}),
    "grammar": dict(top_k=1),
    "grammar_sampled": dict(temperature=1.2),
}


class _World:
    """One copy of the state a launch holds: the pool, the requests, the info."""

    def __init__(self, kinds):
        self.pool = SamplingParamsPool(num_rows=SLOTS, vocab_size=VOCAB, device="cpu")
        self.reqs = [
            _req(
                slot + 1,
                grammar=_ModGrammar() if kind.startswith("grammar") else None,
                **{k: v for k, v in KINDS[kind].items() if k != "logit_bias"},
                logit_bias=KINDS[kind].get("logit_bias"),
            )
            for slot, kind in enumerate(kinds)
        ]
        self.pool.admit(self.reqs)
        self.slots = torch.tensor(
            [r.kv.req_pool_idx for r in self.reqs], dtype=torch.int64
        )
        self.info = SamplingBatchInfo(vocab_size=VOCAB, device="cpu")
        self.seq_lens = torch.full((len(kinds),), 10, dtype=torch.int64)
        # What DFlashDraftInputV2.prepare_for_decode reads off the requests.
        top_ks = [int(r.sampling_params.top_k) for r in self.reqs]
        self.draft_input = DFlashDraftInputV2.create_idle_input(device="cpu")
        self.draft_input.max_top_k = max(max(top_ks), 1)
        self.draft_input.uniform_top_k_value = (
            top_ks[0] if top_ks.count(top_ks[0]) == len(top_ks) else None
        )

    def launch(self):
        """What Scheduler._set_sampling_launch_state does for a decode batch."""
        rows = self.pool.gather(self.slots, self.slots)
        self.info.set_launch_state(self.reqs, rows, num_prefill_rows=0)
        return SimpleNamespace(
            reqs=self.reqs,
            sampling_info=self.info,
            seq_lens=self.seq_lens,
            seq_lens_cpu=self.seq_lens.clone(),
            seq_lens_sum=int(self.seq_lens.sum()),
            req_pool_indices=self.slots,
            forward_mode=ForwardMode.DECODE,
            return_logprob=False,
            has_grammar=any(r.grammar is not None for r in self.reqs),
        )

    def counts(self):
        tables = self.pool.penalty_state_pool.live_tables()
        if tables is None:
            return {}
        return {
            r.rid: tables.counts[r.penalty_index].clone()
            for r in self.reqs
            if r.penalty_index is not None
        }

    def process(self, tokens, accept_lens):
        """What the result processor does with a round's accept."""
        for row, req in enumerate(self.reqs):
            run = tokens[row, : int(accept_lens[row])].tolist()
            req.output_ids.extend(run)
            if req.grammar is not None:
                for tok in run:
                    req.grammar.accept_token(tok)
        self.seq_lens = self.seq_lens + accept_lens.to(torch.int64)


def _logits_output(logits):
    return LogitsProcessorOutput(
        next_token_logits=logits.clone(),
        hidden_states=torch.zeros((logits.shape[0], 4)),
    )


def _executor(pipeline):
    model_runner = SimpleNamespace(
        sampling_pipeline=pipeline,
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type="deepseek_v41")
        ),
    )
    target_worker = SimpleNamespace(model_runner=model_runner, random_seed=0)
    return TargetVerifyExecutor(
        target_worker=target_worker,
        gamma=GAMMA,
        verify_num_draft_tokens=WIDTH,
        model_runner=model_runner,
        kv_injector=None,
        tp_sync=SpecTpSync(SimpleNamespace(world_size=1)),
    )


class _Engram:
    """NgramEmbeddingManager's keywords (test_pp_dspark_call_shapes.py holds them)."""

    def __init__(self):
        self.commits = []

    def update_after_verify(self, *, verify_ids_2d, req_pool_indices, accept_lens):
        self.commits.append(accept_lens.tolist())


def _single_stage_round(
    world, pipeline, executor, verify_ids, draft_logits, logits, cutoff=None
):
    """The sampling stages of DSparkWorkerV2's eager static step, in its order;
    ``cutoff``: the verify lengths of a planned (ragged) verify."""
    batch = world.launch()
    bs = len(batch.reqs)
    positions = batch.seq_lens[:, None] + torch.arange(WIDTH)
    sampling_info = batch.sampling_info
    facts = sampling_info.facts
    params = resolve_draft_params(sampling_info=sampling_info, bs=bs, device="cpu")
    draft_block = DraftBlockResult(
        draft_tokens=verify_ids[:, 1:],
        corrected_logits=None if facts.all_greedy else draft_logits,
        greedy_mask=params.greedy_mask,
        temperatures=params.temperatures,
        greedy_draft=False,
    )
    verify = pipeline.bind_verify(
        batch, VerifyRows.block(verify_ids, positions=positions)
    )
    host_tree = (
        HostVerifyTree.from_block(verify_ids) if verify.needs_host_tree else None
    )
    logits_output = _logits_output(logits)
    target_logits, info = verify.adjust(
        logits_output, host_tree=host_tree, barrier=None
    )
    if facts.edits_logits:
        sampling_info = info
    accept = executor.accept_and_finalize(
        folded_accept=False,
        bs=bs,
        verify_ids_2d=verify_ids,
        target_logits=target_logits,
        draft_block=draft_block,
        sampling_info=sampling_info,
        draft_input=world.draft_input,
        layout=None if cutoff is None else SimpleNamespace(verify_lens=cutoff),
        prefix_lens=batch.seq_lens,
        draft_tokens=verify_ids[:, 1:],
        simulate_bonus_sampling_info=None,
    )
    return verify.commit(accept, logits_output=logits_output)


class TestPPDsparkVerifySampling(CustomTestCase):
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
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)

    def _stage(self, pipeline, executor, logits_box):
        engram = _Engram()
        worker = SimpleNamespace(
            verify_num_draft_tokens=WIDTH,
            gamma=GAMMA,
            device="cpu",
            model_runner=SimpleNamespace(
                sampling_pipeline=pipeline, ngram_embedding_manager=engram
            ),
            _verify_executor=executor,
            _greedy_draft=False,
            _simulated_num_correct_drafts=None,
            _draft_context=nullcontext,
        )
        stage = DSparkPPLastStage(
            worker,
            stash=DsparkPPStash(capacity=SLOTS),
            switch=DsparkPPSwitch(mode="on", breakeven=()),
        )
        stage._window = lambda batch, bs: SimpleNamespace(
            positions_2d=batch.seq_lens[:, None] + torch.arange(WIDTH)
        )
        executor.run_non_compact = lambda **kw: TargetVerifyResult(
            logits_output=_logits_output(logits_box[0]),
            can_run_cuda_graph=False,
            expert_distribution_metrics=None,
        )
        executor.commit_hidden = lambda **kw: None
        return stage, engram

    def _rounds(self, kinds, *, rounds=4, seed=0, chains=None, schedule=False):
        """``chains``: which rows carry a drafted chain (default: all); ``schedule``:
        a scheduled verify, each chained row with a length of its own."""
        rng = random.Random(seed)
        gen = torch.Generator().manual_seed(seed)
        pipeline = SamplingPipeline(sampler=None, watermark=None)
        ported, single = _World(kinds), _World(kinds)
        logits_box = [None]
        stage, engram = self._stage(pipeline, _executor(pipeline), logits_box)
        reference_executor = _executor(pipeline)
        bs = len(kinds)
        history = []
        for round_no in range(rounds):
            # A target with a few strong tokens per row, and a draft that is the
            # target's argmax most of the time: accepts of every length.
            logits = torch.randn((bs * WIDTH, VOCAB), generator=gen) * 2.0
            best = logits.view(bs, WIDTH, VOCAB).argmax(dim=-1)
            anchor = torch.randint(0, VOCAB, (bs, 1), generator=gen)
            drafts = best[:, :GAMMA].clone()
            for row in range(bs):
                for col in range(GAMMA):
                    if rng.random() < 0.3:
                        drafts[row, col] = rng.randrange(VOCAB)
            verify_ids = torch.cat([anchor, drafts], dim=1)
            draft_logits = torch.randn((bs, GAMMA, VOCAB), generator=gen)

            has_chain = [True] * bs if chains is None else list(chains)
            verify_lens = (
                torch.tensor([rng.randint(1, WIDTH) for _ in range(bs)])
                if schedule
                else None
            )
            relay = DSparkPPRelayInput(
                rids=[r.rid for r in ported.reqs],
                tokens=verify_ids,
                has_chain=has_chain,
                alloc_state=ported.draft_input,
                verify_lens=verify_lens,
            )
            cutoff = relay.verify_cutoff()

            torch.manual_seed(1000 * seed + round_no)
            want = _single_stage_round(
                single,
                pipeline,
                reference_executor,
                verify_ids,
                draft_logits,
                logits,
                cutoff,
            )

            batch = ported.launch()
            info = batch.sampling_info
            # The previous round's tail draft left its step logits in the stash.
            stage.stash.put(
                rids=[r.rid for r in ported.reqs],
                seq_lens=batch.seq_lens_cpu.tolist(),
                logits=None if info.facts.all_greedy else draft_logits,
                borrowed=False,
            )
            logits_box[0] = logits
            steps = [r.grammar.steps for r in ported.reqs if r.grammar is not None]
            torch.manual_seed(1000 * seed + round_no)
            got = stage._run_verify(batch, relay, None, [r.rid for r in ported.reqs])
            # The mask walked the block and came back: the FSM is where the last
            # processed result left it.
            self.assertEqual(
                steps, [r.grammar.steps for r in ported.reqs if r.grammar is not None]
            )

            self.assertEqual(got.commit_lens.tolist(), want.accept_lens.tolist())
            if cutoff is not None:
                # No row commits past the rows its verify computed.
                self.assertTrue(bool((got.commit_lens <= cutoff).all()))
            self.assertEqual(
                got.next_token_ids.view(bs, WIDTH).tolist(), want.tokens.tolist()
            )
            self.assertEqual(got.bonus.tolist(), want.bonus_tokens.tolist())
            self.assertEqual(got.new_seq_lens.tolist(), want.new_seq_lens.tolist())
            self.assertEqual(engram.commits[-1], want.accept_lens.tolist())
            got_counts, want_counts = ported.counts(), single.counts()
            self.assertEqual(sorted(got_counts), sorted(want_counts))
            for rid, counts in got_counts.items():
                self.assertTrue(torch.equal(counts, want_counts[rid]), rid)

            tokens = got.next_token_ids.view(bs, WIDTH)
            history.append(
                (tokens.clone(), got.commit_lens.clone(), verify_ids, logits, cutoff)
            )
            ported.process(tokens, got.commit_lens)
            single.process(want.tokens, want.accept_lens)
        return ported, history

    def test_every_kind_alone_commits_what_the_single_stage_step_commits(self):
        for kind in KINDS:
            for seed in range(3):
                with self.subTest(kind=kind, seed=seed):
                    self._rounds([kind, kind], seed=seed)

    def test_a_mixed_micro_batch_commits_what_the_single_stage_step_commits(self):
        kinds = list(KINDS)
        for seed in range(4):
            with self.subTest(seed=seed):
                self._rounds(kinds, seed=seed)

    def test_penalty_counts_are_the_committed_tokens(self):
        """The counts advance by each round's accepted tokens, bonus included, and
        by nothing of the rejected tail."""
        kinds = ["frequency", "presence_sampled", "repetition", "greedy"]
        ported, history = self._rounds(kinds, rounds=5, seed=7)
        counts = ported.counts()
        self.assertEqual(sorted(counts), ["r1", "r2", "r3"])
        for row, req in enumerate(ported.reqs[:3]):
            tally = torch.zeros(VOCAB, dtype=torch.int32)
            for tok in req.output_ids:
                tally[tok] += 1
            self.assertTrue(torch.equal(counts[req.rid], tally), req.rid)
        self.assertTrue(any(int(h[1].max()) > 1 for h in history))

    def test_a_sampled_row_is_not_decided_greedily(self):
        """Over many rounds a sampled row commits tokens the argmax would not."""
        differs = 0
        for seed in range(6):
            _, history = self._rounds(["sampled_plain", "greedy"], rounds=4, seed=seed)
            for tokens, lens, verify_ids, logits, _ in history:
                best = logits.view(2, WIDTH, VOCAB).argmax(dim=-1)
                for row in range(2):
                    n = int(lens[row])
                    # The greedy accept: drafts while they equal the argmax, then it.
                    k = 0
                    while k < GAMMA and int(verify_ids[row, k + 1]) == int(
                        best[row, k]
                    ):
                        k += 1
                    greedy = verify_ids[row, 1 : k + 1].tolist() + [int(best[row, k])]
                    if row == 1:
                        self.assertEqual(tokens[row, :n].tolist(), greedy)
                    elif tokens[row, :n].tolist() != greedy:
                        differs += 1
        self.assertGreater(differs, 0)

    def test_grammar_rows_commit_only_what_the_grammar_allows(self):
        ported, _ = self._rounds(["grammar", "grammar_sampled", "greedy"], rounds=5)
        for req in ported.reqs[:2]:
            # process() walked every committed token through the FSM, which asserts.
            self.assertEqual(req.grammar.accepted, req.output_ids)
            self.assertGreater(len(req.output_ids), 5)

    def test_a_row_without_a_chain_commits_its_bonus_alone(self):
        """A request merged in after the draft verifies beside drafted rows."""
        kinds = ["sampled", "greedy", "frequency", "sampled_plain", "grammar"]
        chains = [True, False, True, False, True]
        for seed in range(3):
            with self.subTest(seed=seed):
                _, history = self._rounds(kinds, seed=seed, chains=chains)
                for _, lens, _, _, cutoff in history:
                    self.assertEqual(cutoff.tolist(), [WIDTH, 1, WIDTH, 1, WIDTH])
                    self.assertEqual([int(lens[1]), int(lens[3])], [1, 1])

    def test_a_scheduled_verify_commits_within_its_lengths(self):
        """SGLANG_PP_DSPARK_VERIFY_SURVIVAL: each row verifies a length of its own."""
        for seed in range(4):
            with self.subTest(seed=seed):
                self._rounds(list(KINDS), seed=seed, schedule=True)

    def test_a_block_of_six(self):
        """--speculative-dspark-block-size 6: seven rows a request."""
        module = sys.modules[__name__]
        with patch.multiple(module, WIDTH=7, GAMMA=6):
            for seed in range(3):
                with self.subTest(seed=seed):
                    _, history = self._rounds(list(KINDS), seed=seed)
                    self.assertEqual(history[0][0].shape[1], 7)

    def test_logit_bias_reaches_every_row_of_the_block(self):
        ported, history = self._rounds(["bias", "bias"], rounds=4, seed=3)
        for req in ported.reqs:
            self.assertNotIn(7, req.output_ids)
        # +30 on token 5 outweighs the toy target: every bonus is 5, on any row.
        for tokens, lens, _, _, _ in history:
            for row in range(2):
                self.assertEqual(int(tokens[row, int(lens[row]) - 1]), 5)


if __name__ == "__main__":
    unittest.main()
