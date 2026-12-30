"""The last pipeline stage's half of a DSpark decode round.

Round r, for a micro-batch: verify the chain drafted at the tail of round r-1 (or run
the plain forward when no row has one), accept, commit, then draft for round r+1. The
next round's tokens go back round the ring with the accept; earlier stages must have
them before they start, which is why the draft moved to the tail.

The order on this stage is the single-stage order (draft, verify, accept, commit), one
draft shifted. Everything it writes is position-addressed and overwritten before anyone
reads it, so nothing rolls back.
"""

from __future__ import annotations

import importlib
import logging
import time
from typing import TYPE_CHECKING, List, NamedTuple, Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.runtime_context import get_exec, get_schedule
from sglang.srt.sampling.host_verify_tree import HostVerifyTree
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.srt.speculative.dspark_components.dspark_draft import (
    DraftBlockResult,
    make_next_draft_input,
    resolve_draft_params,
)
from sglang.srt.speculative.dspark_components.dspark_planner import VerifyWindow
from sglang.srt.speculative.dspark_components.dspark_pp_embed import (
    install_pp_draft_embedding,
)
from sglang.srt.speculative.dspark_components.dspark_pp_relay import (
    DSparkPPRelayInput,
    prepare_plain_round,
    relay_verify_window,
)
from sglang.srt.speculative.dspark_components.dspark_pp_stash import DsparkPPStash
from sglang.srt.speculative.dspark_components.dspark_pp_verify_schedule import (
    VerifyStats,
    pack_chain,
    read_round,
    relay_row_mask,
    verify_schedule_enabled,
    verify_survival_threshold,
)
from sglang.srt.speculative.dspark_components.dspark_switch import DsparkPPSwitch
from sglang.srt.speculative.dspark_components.dspark_verify import TargetVerifyResult
from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite
from sglang.srt.utils import is_flashinfer_available

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2

logger = logging.getLogger(__name__)

# The FlashInfer modules only a sampled round calls, by the function that loads
# each: the top-k select of the accept's sparse rows (radix_topk), and the module
# of the softmax, the renormalizations and the draws.
SAMPLED_ROUND_KERNELS = (
    ("flashinfer.topk", "get_topk_module"),
    ("flashinfer.sampling", "get_sampling_module"),
)


def load_sampled_round_kernels(device) -> None:
    """Load the FlashInfer modules of a sampled round before the stage serves.

    FlashInfer loads a module at its first call. Where it ships no prebuilt copy
    for the card and none is in its cache, that call compiles the module, for the
    top-k select more than ten minutes: at the first request that sets a top-k
    the last stage would sit in the compiler inside its round, the ring would
    wait for it and the scheduler's watchdog would end the stages. Here the same
    compile only makes the launch longer. Loading runs nothing on the card."""
    if torch.device(device).type != "cuda" or not is_flashinfer_available():
        return
    logger.info(
        "DSpark on the pipeline, last stage: loading the FlashInfer modules of a "
        "sampled round; one without a prebuilt copy is compiled first."
    )
    for module_name, loader in SAMPLED_ROUND_KERNELS:
        start = time.perf_counter()
        getattr(importlib.import_module(module_name), loader)()
        logger.info(
            "DSpark on the pipeline, last stage: %s.%s() took %.1f s.",
            module_name,
            loader,
            time.perf_counter() - start,
        )


class _RoundOutcome(NamedTuple):
    logits_output: object
    next_token_ids: torch.Tensor  # flat, stride rows per request
    commit_lens: torch.Tensor
    new_seq_lens: torch.Tensor
    bonus: torch.Tensor
    can_run_graph: bool
    stride: int


class PendingRound(NamedTuple):
    """A verify round between its two halves (SGLANG_PP_DSPARK_SPLIT_ROUND)."""

    relay: DSparkPPRelayInput
    outcome: _RoundOutcome
    rids: List[str]
    sampling_info: object
    return_logprob: bool
    mb_id: int
    decoding_requests: int


class DSparkPPLastStage:
    # The requests that finished while a verify round was between its halves; None
    # when no round is.
    _held_finished: Optional[List[str]] = None
    # SGLANG_PP_ROUND_TRACE: the stage's trace of its loop; None when off.
    trace = None
    # SGLANG_PP_DSPARK_FORCED_TEXT: known texts replayed for a KLD; None when off.
    forced = None

    def __init__(
        self,
        worker: DSparkWorkerV2,
        *,
        stash: Optional[DsparkPPStash] = None,
        switch: Optional[DsparkPPSwitch] = None,
        embedding=None,
    ) -> None:
        self.worker = worker
        self.width = int(worker.verify_num_draft_tokens)
        self.gamma = int(worker.gamma)
        self.warm_when_off = envs.SGLANG_PP_DSPARK_WARM_WHEN_OFF.get()
        self.stash = (
            stash
            if stash is not None
            else DsparkPPStash(capacity=get_schedule().max_running_requests or 48)
        )
        self.switch = switch if switch is not None else DsparkPPSwitch.from_env(envs)
        self.embedding = embedding
        # SGLANG_PP_DSPARK_VERIFY_STATS; None when off.
        self.verify_stats = VerifyStats.from_env(self.width)
        if envs.SGLANG_PP_DSPARK_FORCED_TEXT.get():
            from sglang.srt.speculative.dspark_components.dspark_pp_forced import (
                ForcedText,
            )

            self.forced = ForcedText.from_env(width=self.width)

    @classmethod
    def build(cls, worker: DSparkWorkerV2, folder: str) -> DSparkPPLastStage:
        embedding = install_pp_draft_embedding(
            draft_model=worker.draft_model,
            route=envs.SGLANG_PP_DSPARK_EMBED.get(),
            folder=folder,
            # An eager draft can serve any micro-batch; a graph at most its list.
            max_bs=max(
                *get_exec().graph.cuda_graph_config.decode.bs,
                get_schedule().max_running_requests or 1,
            ),
            query_token_num=int(worker.query_token_num),
            mask_token_id=int(worker._mask_token_id),
            device=worker.device,
        )
        logger.info(
            "DSpark on the pipeline, last stage: draft experts=%s, switch=%s, "
            "launch_first=%s, embedding=%s.",
            getattr(worker.draft_model.config, "dspark_n_routed_experts", None),
            envs.SGLANG_PP_DSPARK_SWITCH.get(),
            envs.SGLANG_PP_DSPARK_LAUNCH_FIRST.get(),
            envs.SGLANG_PP_DSPARK_EMBED.get(),
        )
        if verify_schedule_enabled():
            logger.info(
                "DSpark on the pipeline, last stage: verify lengths from the "
                "confidence head, survival >= %g of %d rows.",
                verify_survival_threshold(),
                int(worker.verify_num_draft_tokens),
            )
        if envs.SGLANG_PP_DSPARK_VERIFY_STATS.get() > 0:
            logger.info(
                "DSpark on the pipeline, last stage: verify counters logged every "
                "%d request-rounds and at each request's end.",
                envs.SGLANG_PP_DSPARK_VERIFY_STATS.get(),
            )
        load_sampled_round_kernels(worker.device)
        return cls(worker, embedding=embedding)

    def forward_round(
        self,
        batch: ScheduleBatch,
        relay: DSparkPPRelayInput,
        *,
        plain: bool,
        pp_proxy_tensors,
        mb_id: int,
        decoding_requests: int,
    ) -> GenerationBatchResult:
        """Runs inside the scheduler's forward isolation: edits to ``batch`` stay in it."""
        rids = [req.rid for req in batch.reqs]
        sampling_info = batch.sampling_info
        return_logprob = batch.return_logprob
        outcome = (
            self._run_plain(batch, relay, pp_proxy_tensors)
            if plain
            else self._run_verify(batch, relay, pp_proxy_tensors, rids)
        )
        if not plain:
            if self.verify_stats is None:
                self.switch.note_verify(rids, outcome.commit_lens.tolist())
            else:
                commit_lens, verify_lens = read_round(
                    outcome.commit_lens,
                    relay.verify_cutoff() if verify_schedule_enabled() else None,
                )
                self.switch.note_verify(rids, commit_lens)
                self.verify_stats.note(commit_lens, verify_lens)
        chain = None
        if self.switch.should_draft(
            mb_id=mb_id,
            rids=rids,
            decoding_requests=decoding_requests,
            return_logprob=return_logprob,
        ):
            chain = self._tail_draft(batch, outcome, rids, sampling_info)
        else:
            # This request's chain will not be verified; nor will its logits be read.
            for rid in rids:
                self.stash.drop(rid)
        return GenerationBatchResult(
            logits_output=outcome.logits_output,
            next_token_ids=outcome.next_token_ids,
            accept_lens=outcome.commit_lens,
            can_run_cuda_graph=outcome.can_run_graph,
            next_draft_input=make_next_draft_input(
                bonus_tokens=outcome.bonus,
                new_seq_lens=outcome.new_seq_lens,
            ),
            speculative_num_draft_tokens=self.width,
            speculative_output_stride=outcome.stride,
            new_seq_lens=outcome.new_seq_lens,
            next_verify_chain=chain,
        )

    # ---- the round in two halves (SGLANG_PP_DSPARK_SPLIT_ROUND) -------------------

    def begin_round(
        self,
        batch: ScheduleBatch,
        relay: DSparkPPRelayInput,
        *,
        pp_proxy_tensors,
        mb_id: int,
        decoding_requests: int,
    ) -> PendingRound:
        """``forward_round`` of a verify round up to its first host read: the verify
        is launched, the accept and the commits are queued behind it, and nothing
        waits for the card. ``finish_round`` is the rest. Runs inside the scheduler's
        forward isolation; the other half runs on the batch as this one left it."""
        rids = [req.rid for req in batch.reqs]
        sampling_info = batch.sampling_info
        return_logprob = batch.return_logprob
        outcome = self._run_verify(batch, relay, pp_proxy_tensors, rids)
        # The stash and the switch hear of a request that finishes from here on
        # after this round's draft, as when the round ran whole.
        if self._held_finished is None:
            self._held_finished = []
        return PendingRound(
            relay=relay,
            outcome=outcome,
            rids=rids,
            sampling_info=sampling_info,
            return_logprob=return_logprob,
            mb_id=mb_id,
            decoding_requests=decoding_requests,
        )

    def finish_round(
        self, batch: ScheduleBatch, pending: PendingRound, on_accept=None
    ) -> Tuple[GenerationBatchResult, torch.Tensor]:
        """``forward_round`` from its first host read, on what ``begin_round`` left:
        the same statements in the same order. Also returns the new lengths on the
        host, read before the draft is queued: read after it, they wait for it."""
        relay, outcome, rids = pending.relay, pending.outcome, pending.rids
        trace = self.trace
        try:
            if self.verify_stats is None:
                self.switch.note_verify(rids, outcome.commit_lens.tolist())
            else:
                commit_lens, verify_lens = read_round(
                    outcome.commit_lens,
                    relay.verify_cutoff() if verify_schedule_enabled() else None,
                )
                self.switch.note_verify(rids, commit_lens)
                self.verify_stats.note(commit_lens, verify_lens)
            new_seq_lens_cpu = outcome.new_seq_lens.to("cpu")
            if trace is not None:
                trace.mark("accept_read")
            chain = None
            if self.switch.should_draft(
                mb_id=pending.mb_id,
                rids=rids,
                decoding_requests=pending.decoding_requests,
                return_logprob=pending.return_logprob,
            ):
                # SGLANG_PP_DSPARK_ACCEPT_FIRST: ``on_accept`` gets the round's
                # result without its chain, and whether one follows, before the
                # draft is launched.
                if on_accept is not None:
                    on_accept(self._accept_result(outcome), True)
                chain = self._tail_draft(batch, outcome, rids, pending.sampling_info)
            else:
                if on_accept is not None:
                    on_accept(self._accept_result(outcome), False)
                # This request's chain will not be verified; nor will its logits be read.
                for rid in rids:
                    self.stash.drop(rid)
            if trace is not None:
                trace.mark("draft_pack")
            result = GenerationBatchResult(
                logits_output=outcome.logits_output,
                next_token_ids=outcome.next_token_ids,
                accept_lens=outcome.commit_lens,
                can_run_cuda_graph=outcome.can_run_graph,
                next_draft_input=make_next_draft_input(
                    bonus_tokens=outcome.bonus,
                    new_seq_lens=outcome.new_seq_lens,
                ),
                speculative_num_draft_tokens=self.width,
                speculative_output_stride=outcome.stride,
                new_seq_lens=outcome.new_seq_lens,
                next_verify_chain=chain,
            )
        finally:
            held, self._held_finished = self._held_finished, None
        for rid in held or ():
            self.note_request_finished(rid)
        return result, new_seq_lens_cpu

    def _accept_result(self, outcome: _RoundOutcome) -> GenerationBatchResult:
        """``finish_round``'s result before the draft: all of it but the chain."""
        return GenerationBatchResult(
            logits_output=outcome.logits_output,
            next_token_ids=outcome.next_token_ids,
            accept_lens=outcome.commit_lens,
            can_run_cuda_graph=outcome.can_run_graph,
            next_draft_input=make_next_draft_input(
                bonus_tokens=outcome.bonus,
                new_seq_lens=outcome.new_seq_lens,
            ),
            speculative_num_draft_tokens=self.width,
            speculative_output_stride=outcome.stride,
            new_seq_lens=outcome.new_seq_lens,
        )

    # ---- this round ------------------------------------------------------------

    def _window(self, batch: ScheduleBatch, bs: int) -> VerifyWindow:
        worker = self.worker
        return relay_verify_window(
            batch,
            bs=bs,
            device=worker.device,
            width=self.width,
            block_pos_offsets=worker._block_pos_offsets,
            model_runner=worker.model_runner,
        )

    def _run_verify(
        self, batch, relay: DSparkPPRelayInput, pp_proxy_tensors, rids
    ) -> _RoundOutcome:
        worker = self.worker
        executor = worker._verify_executor
        bs = len(batch.seq_lens)
        prefix_lens = batch.seq_lens
        sampling_info = batch.sampling_info
        trace = self.trace
        if trace is not None:
            trace.mark("round_enter")
        verify_ids_2d = relay.tokens.to(worker.device, dtype=torch.int64)
        draft_tokens = verify_ids_2d[:, 1:]
        seq_lens_cpu = batch.seq_lens_cpu
        verify_window = self._window(batch, bs)
        # The verify's sampling stages, in the single-stage step's order: bound to
        # the block before the launch, the adjustments (grammar mask included) after
        # it, the accept, then the commit of the per-request state.
        verify = None
        host_tree = None
        if sampling_info is not None:
            verify = worker.model_runner.sampling_pipeline.bind_verify(
                batch,
                VerifyRows.block(verify_ids_2d, positions=verify_window.positions_2d),
            )
            if verify.needs_host_tree:
                host_tree = HostVerifyTree.from_block(verify_ids_2d)
        executor.begin_simulated_step()
        if trace is not None:
            trace.mark("verify_window")
        target_verify: TargetVerifyResult = executor.run_non_compact(
            batch=batch,
            draft_input=relay.alloc_state,
            verify_ids_2d=verify_ids_2d,
            verify_window=verify_window,
            pp_proxy_tensors=pp_proxy_tensors,
            # A scheduled verify: the rows past a request's length skip the routed
            # experts on every stage, and the accept below never reads them.
            moe_row_mask=relay_row_mask(relay, bs, self.width, worker.device),
        )
        if trace is not None:
            trace.mark("verify_forward")
        logits_output = target_verify.logits_output
        target_logits = logits_output.next_token_logits
        if verify is not None:
            # Penalty, grammar mask, logit_bias and the custom processors, on the
            # rows of the block; a scheduled verify's masked rows are never read.
            target_logits, info = verify.adjust(
                logits_output, host_tree=host_tree, barrier=None
            )
            if sampling_info.facts.edits_logits:
                sampling_info = info
        else:
            # A batch without sampling info decides greedily: upstream's accept and
            # draft parameters read a SamplingBatchInfo, so take its greedy one.
            sampling_info = SamplingBatchInfo.greedy(
                bs, vocab_size=target_logits.shape[-1], device=worker.device
            )
        accept = executor.accept_and_finalize(
            folded_accept=False,
            bs=bs,
            verify_ids_2d=verify_ids_2d,
            target_logits=target_logits,
            draft_block=self._draft_block(
                rids, seq_lens_cpu, draft_tokens, sampling_info, target_logits
            ),
            sampling_info=sampling_info,
            draft_input=relay.alloc_state,
            layout=_cutoff_layout(relay),
            prefix_lens=prefix_lens,
            draft_tokens=draft_tokens,
            simulate_bonus_sampling_info=_simulated_bonus_sampling(
                worker, sampling_info
            ),
        )
        if self.forced is not None:
            accept = self.forced.accept(
                rids,
                prefix_lens,
                relay.has_chain,
                verify_ids_2d,
                logits_output.next_token_logits,
                accept,
            )
        if trace is not None:
            trace.mark("accept_launch")
        if verify is not None:
            # The penalties' per-request state takes the accepted tokens. A round
            # that returns logprobs runs plain, so none are computed here.
            accept = verify.commit(accept, logits_output=logits_output)
        # This stage holds a hasher too: no layer here reads it, but it runs in every
        # forward, and one code path commits on all three stages.
        worker.model_runner.ngram_embedding_manager.update_after_verify(
            verify_ids_2d=verify_ids_2d,
            req_pool_indices=batch.req_pool_indices,
            accept_lens=accept.accept_lens,
        )
        with worker._draft_context():
            executor.commit_hidden(
                batch=batch,
                layout=None,
                hidden_strided=None,
                verify_window=verify_window,
                logits_output=logits_output,
                commit_lens=accept.accept_lens,
                bs=bs,
                run_compact=False,
            )
        if trace is not None:
            trace.mark("commit_launch")
        logits_output.hidden_states = None
        return _RoundOutcome(
            logits_output=logits_output,
            next_token_ids=accept.tokens.reshape(-1),
            commit_lens=accept.accept_lens,
            new_seq_lens=accept.new_seq_lens,
            bonus=accept.bonus_tokens,
            can_run_graph=target_verify.can_run_cuda_graph,
            stride=self.width,
        )

    def _draft_block(
        self, rids, seq_lens_cpu, draft_tokens, sampling_info, target_logits
    ) -> DraftBlockResult:
        worker = self.worker
        bs = draft_tokens.shape[0]
        params = resolve_draft_params(
            sampling_info=sampling_info, bs=bs, device=worker.device
        )
        all_greedy = sampling_info is None or sampling_info.facts.all_greedy
        corrected_logits = None
        if worker._greedy_draft or all_greedy:
            # A greedy accept reads no draft logits, and a greedy draft keeps none.
            for rid in rids:
                self.stash.drop(rid)
        else:
            corrected_logits = self.stash.take(
                rids=rids,
                seq_lens=seq_lens_cpu.tolist(),
                draft_tokens=draft_tokens,
                vocab=target_logits.shape[-1],
            )
        return DraftBlockResult(
            draft_tokens=draft_tokens,
            corrected_logits=corrected_logits,
            greedy_mask=params.greedy_mask,
            temperatures=params.temperatures,
            greedy_draft=worker._greedy_draft,
        )

    def _run_plain(
        self, batch, relay: DSparkPPRelayInput, pp_proxy_tensors
    ) -> _RoundOutcome:
        worker = self.worker
        bs = len(batch.seq_lens)
        prefix_lens = batch.seq_lens
        plan = prepare_plain_round(batch, relay, worker.model_runner.runner_ids)
        output = worker.target_worker.forward_batch_generation(
            batch,
            pp_proxy_tensors=pp_proxy_tensors,
            capture_hidden_mode=(
                CaptureHiddenMode.FULL if self.warm_when_off else CaptureHiddenMode.NULL
            ),
        )
        logits_output = output.logits_output
        next_token_ids = worker._tp_sync.sync(
            SpecTpSyncSite.DSPARK_TARGET, output.next_token_ids
        )
        if self.forced is not None:
            next_token_ids = self.forced.plain_tokens(
                [req.rid for req in batch.reqs],
                prefix_lens,
                relay.tokens[:, 0],
                logits_output.next_token_logits,
                next_token_ids,
            )
        commit_lens = torch.ones_like(prefix_lens, dtype=torch.int32)
        if self.warm_when_off:
            self._commit_plain_row(batch, plan, logits_output, prefix_lens, commit_lens)
        logits_output.hidden_states = None
        if batch.return_logprob and logits_output.next_token_logprobs is not None:
            # The result processor reads a speculative row per request.
            logits_output.next_token_logprobs = logits_output.next_token_logprobs.view(
                bs, -1
            )
        return _RoundOutcome(
            logits_output=logits_output,
            next_token_ids=next_token_ids.reshape(-1),
            commit_lens=commit_lens,
            new_seq_lens=prefix_lens + 1,
            bonus=next_token_ids.reshape(-1).to(torch.int64),
            can_run_graph=output.can_run_cuda_graph,
            stride=1,
        )

    def _commit_plain_row(self, batch, plan, logits_output, prefix_lens, commit_lens):
        worker = self.worker
        injector = worker._kv_injector
        bs = prefix_lens.shape[0]
        hidden = logits_output.hidden_states
        if hidden is None:
            raise RuntimeError("DSpark plain round expected target hidden, got None.")
        cache_loc = injector.ids_for(plan)
        state_slot = (
            batch.req_pool_indices[:bs].reshape(-1)
            if injector.swa_ring_size is not None
            else None
        )
        with worker._draft_context():
            injector.inject_target_hidden(
                target_hidden=hidden.reshape(bs, -1),
                cache_loc=cache_loc,
                cache_loc_2d=cache_loc.view(bs, 1),
                positions=prefix_lens.to(torch.int64),
                commit_lens=commit_lens,
                state_slot=state_slot,
            )

    # ---- the next round's chain --------------------------------------------------

    def _tail_draft(
        self, batch, outcome: _RoundOutcome, rids, sampling_info
    ) -> torch.Tensor:
        """The state the proposer reads at the head of an iteration; the isolation
        around this round undoes it. Returns the rows [bs, gamma + 1] the ring carries,
        followed by the [bs] verify lengths of a scheduled verify: a new tensor, so a
        later replay of the draft graph cannot change it in flight."""
        worker = self.worker
        bs = len(rids)
        new_seq_lens = outcome.new_seq_lens
        new_seq_lens_cpu = new_seq_lens.to("cpu")
        self.stash.spill_borrowed()
        batch.seq_lens = new_seq_lens
        batch.seq_lens_cpu = new_seq_lens_cpu
        batch.seq_lens_sum = int(new_seq_lens_cpu.sum())
        batch.input_ids = None
        batch.spec_info = None
        draft_input = make_next_draft_input(
            bonus_tokens=outcome.bonus, new_seq_lens=new_seq_lens
        )
        if self.embedding is not None:
            self.embedding.stage_anchors(draft_input.bonus_tokens)
        trace = self.trace
        if trace is not None:
            trace.mark("draft_prepare")
        with worker._draft_context():
            proposal = worker._proposer.propose(
                batch=batch,
                draft_input=draft_input,
                verify_window=self._window(batch, bs),
                bs=bs,
                device=worker.device,
                target_model=worker.target_worker.model_runner.model,
                sampling_info=sampling_info,
            )
        if trace is not None:
            trace.mark("draft_propose")
        block = proposal.draft_block
        all_greedy = sampling_info is None or sampling_info.facts.all_greedy
        self.stash.put(
            rids=rids,
            seq_lens=new_seq_lens_cpu.tolist(),
            logits=None if all_greedy else block.corrected_logits,
            borrowed=proposal.folded,
        )
        rows = torch.cat(
            [draft_input.bonus_tokens.view(bs, 1), block.draft_tokens.to(torch.int64)],
            dim=1,
        )
        if self.forced is not None:
            rows = self.forced.chain(rids, new_seq_lens_cpu.tolist(), rows)
        return pack_chain(rows, proposal.verify_lens)

    # ---- housekeeping ------------------------------------------------------------

    def note_request_finished(self, rid: str) -> None:
        if self._held_finished is not None:
            # A verify round is between its halves: finish_round passes this on.
            self._held_finished.append(rid)
            return
        self.stash.drop(rid)
        self.switch.forget(rid)
        if self.forced is not None:
            self.forced.finish(rid)
        if self.verify_stats is not None:
            self.verify_stats.flush()

    def clear(self) -> None:
        self.stash.clear()
        self.switch.clear()
        if self.forced is not None:
            self.forced.clear()


class _CutoffLayout(NamedTuple):
    verify_lens: torch.Tensor


def _cutoff_layout(relay: DSparkPPRelayInput) -> Optional[_CutoffLayout]:
    cutoff = relay.verify_cutoff()
    return None if cutoff is None else _CutoffLayout(cutoff)


def _simulated_bonus_sampling(worker, sampling_info):
    """As the single-stage step: simulated acceptance draws its bonus at that row."""
    if (
        worker._simulated_num_correct_drafts is not None
        and sampling_info is not None
        and not sampling_info.facts.all_greedy
    ):
        return sampling_info
    return None
