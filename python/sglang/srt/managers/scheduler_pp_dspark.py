"""One decode round of DSpark under pipeline parallelism, on any stage.

Prefill runs the path it always ran. A decode round either verifies the chain the
last stage drafted at the tail of the previous round, or, when no row has one, runs
the plain decode forward. Non-last stages run their layers and hand the proxies on;
accept, commit and the next draft live on the last stage (DSparkPPLastStage).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.schedule_batch import (
    schedule_batch_field_names,
    schedule_batch_field_values,
)
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.observability.scheduler_stage_metrics import (
    SCHEDULER_STAGE_RUN_BATCH,
    scheduler_stage_method,
)
from sglang.srt.runtime_context import get_spec
from sglang.srt.speculative.draft_worker_common import build_block_pos_offsets
from sglang.srt.speculative.dspark_components.dspark_pp_relay import (
    DSparkPPRelayInput,
    prepare_plain_round,
    relay_verify_input,
    relay_verify_window,
)
from sglang.srt.speculative.dspark_components.dspark_pp_verify_schedule import (
    relay_row_mask,
    unpack_chain,
)

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.speculative.dspark_components.dspark_pp_round import PendingRound

logger = logging.getLogger(__name__)


def pp_dspark_round_runs_plain(batch: Optional[ScheduleBatch]) -> bool:
    relay = None if batch is None else batch.spec_info
    return isinstance(relay, DSparkPPRelayInput) and relay.runs_plain(
        batch, verify_max_bs=envs.SGLANG_PP_DSPARK_VERIFY_MAX_BS.get()
    )


def _aligned_relay(batch: ScheduleBatch) -> DSparkPPRelayInput:
    relay = batch.spec_info
    if not isinstance(relay, DSparkPPRelayInput):
        raise RuntimeError(
            f"DSpark under pipeline parallelism expected relayed rows, got {relay!r}."
        )
    # The rows track the batch through filter and merge; a recomposition that
    # bypasses those must not hand a request another's chain.
    live_rids = [req.rid for req in batch.reqs]
    if relay.rids != live_rids:
        relay = relay.reindex(live_rids)
        batch.spec_info = relay
    return relay


def run_pp_dspark_decode_round(
    self: Scheduler,
    batch: ScheduleBatch,
    pp_proxy_tensors: Optional[PPProxyTensors],
) -> GenerationBatchResult:
    relay = _aligned_relay(batch)
    plain = relay.runs_plain(
        batch, verify_max_bs=envs.SGLANG_PP_DSPARK_VERIFY_MAX_BS.get()
    )
    if self.pp_group.is_last_rank:
        return _run_last_stage(self, batch, relay, plain, pp_proxy_tensors)
    with self._forward_isolation(batch, overlap=False):
        if plain:
            prepare_plain_round(batch, relay, self.tp_worker.model_runner.runner_ids)
            result = self.tp_worker.forward_batch_generation(
                batch, pp_proxy_tensors=pp_proxy_tensors
            )
        else:
            result = _forward_verify_on_earlier_stage(
                self, batch, relay, pp_proxy_tensors
            )
    batch.input_ids = None
    return result


def _forward_verify_on_earlier_stage(
    self: Scheduler,
    batch: ScheduleBatch,
    relay: DSparkPPRelayInput,
    pp_proxy_tensors: Optional[PPProxyTensors],
) -> GenerationBatchResult:
    model_runner = self.tp_worker.model_runner
    width = get_spec().speculative_num_draft_tokens
    bs = len(batch.seq_lens)
    trace = self._pp_round_trace
    if trace is not None:
        trace.mark("round_enter")
    verify_ids_2d = relay.tokens.to(self.device, dtype=torch.int64)
    window = relay_verify_window(
        batch,
        bs=bs,
        device=self.device,
        width=width,
        block_pos_offsets=_block_pos_offsets(self, width),
        model_runner=model_runner,
    )
    if trace is not None:
        trace.mark("verify_window")
    verify_input = relay_verify_input(
        batch,
        verify_ids_2d,
        window,
        width,
        row_mask=relay_row_mask(relay, bs, width, self.device),
    )
    forward_batch, can_run_cuda_graph = verify_input.prepare_for_verify(
        batch, self.tp_worker
    )
    # prepare_for_verify planned the attention backend for these rows already.
    forward_batch.mark_forward_metadata_ready()
    if trace is not None:
        trace.mark("verify_prepare")
    result = self.tp_worker.forward_batch_generation(
        batch=None,
        forward_batch=forward_batch,
        pp_proxy_tensors=pp_proxy_tensors,
        is_verify=True,
    )
    if trace is not None:
        trace.mark("verify_forward")
    result.can_run_cuda_graph = can_run_cuda_graph
    # Commit once the accept comes round the ring; the batch forgets these with
    # the isolation's restore.
    result.spec_verify_ids = verify_ids_2d
    return result


def _block_pos_offsets(self: Scheduler, width: int) -> torch.Tensor:
    offsets = getattr(self, "_pp_dspark_block_pos_offsets", None)
    if offsets is None:
        offsets = build_block_pos_offsets(length=width, device=self.device)
        self._pp_dspark_block_pos_offsets = offsets
    return offsets


def _forward_reads_lengths(self: Scheduler, batch: ScheduleBatch) -> None:
    """The last stage's round reads ``batch.seq_lens`` on the forward stream up to
    its end, where it computes the round's new lengths from it, and the scheduler
    drops it when those replace it, as soon as the round is launched. It can be
    another stream's tensor (the relayed lengths, a recomposition, a merge or a
    filter), whose memory that stream's next tensor would get at once; the round
    would then add one to that tensor's bytes. Recorded on the forward stream, its
    memory waits for the forward's work."""
    seq_lens = batch.seq_lens
    if seq_lens is not None and seq_lens.is_cuda:
        seq_lens.record_stream(self.forward_stream)


def _run_last_stage(
    self: Scheduler,
    batch: ScheduleBatch,
    relay: DSparkPPRelayInput,
    plain: bool,
    pp_proxy_tensors: Optional[PPProxyTensors],
) -> GenerationBatchResult:
    mb_id = next((i for i, mb in enumerate(self.mbs) if mb is batch), 0)
    decoding_requests = sum(mb.batch_size() for mb in self.running_mbs)
    _forward_reads_lengths(self, batch)
    with self._forward_isolation(batch, overlap=False):
        result = self.model_worker.pp_last_stage.forward_round(
            batch,
            relay,
            plain=plain,
            pp_proxy_tensors=pp_proxy_tensors,
            mb_id=mb_id,
            decoding_requests=decoding_requests,
        )
    batch.spec_info = relay
    batch.seq_lens = result.new_seq_lens
    if batch.seq_lens_cpu is not None:
        # A plain round's lengths are known here; reading the device tensor would
        # hold the scheduler until the forward ends.
        batch.seq_lens_cpu = (
            batch.seq_lens_cpu + 1 if plain else result.new_seq_lens.to("cpu")
        )
        batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
    batch.input_ids = None
    self.update_cache_from_scheduler(batch, result)
    return result


@dataclass
class PendingLastStageRound:
    """A verify round of the last stage between its halves
    (SGLANG_PP_DSPARK_SPLIT_ROUND)."""

    batch: ScheduleBatch
    round: PendingRound
    # The batch's fields as the first half left them, for the second.
    batch_state: Dict[str, Any]
    # Filled by the loop: the micro-batch slot, the step's launch record and an
    # event recorded on the forward stream behind the first half.
    mb_id: int = 0
    launch: Any = None
    launched: Any = None
    # SGLANG_PP_DSPARK_ACCEPT_FIRST: what sends the accept before the draft, and
    # the output keys it sent.
    on_accept: Any = None
    accept_keys: tuple = ()
    # SGLANG_PP_DSPARK_HOST_ACCEPT: the accept on its way to the host, then its values
    # until they are sent.
    host_accept: Any = None


def pp_dspark_round_splits(batch: ScheduleBatch) -> bool:
    """Whether the last stage runs this launch in two halves: a verify round. A
    prefill batch and a plain round keep the whole round, and so does a round
    whose rows are not labelled in the batch's order: the whole round relabels
    them on the forward stream."""
    if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
        return False
    relay = batch.spec_info
    if not isinstance(relay, DSparkPPRelayInput):
        return False
    if relay.rids != [req.rid for req in batch.reqs]:
        return False
    return not relay.runs_plain(
        batch, verify_max_bs=envs.SGLANG_PP_DSPARK_VERIFY_MAX_BS.get()
    )


def _field_values(batch: ScheduleBatch) -> Dict[str, Any]:
    return dict(
        zip(
            schedule_batch_field_names(type(batch)),
            schedule_batch_field_values(batch),
        )
    )


def begin_last_stage_round(
    self: Scheduler,
    batch: ScheduleBatch,
    pp_proxy_tensors: Optional[PPProxyTensors],
) -> PendingLastStageRound:
    """``_run_last_stage`` of a verify round up to the round's first host read."""
    relay = _aligned_relay(batch)
    mb_id = next((i for i, mb in enumerate(self.mbs) if mb is batch), 0)
    decoding_requests = sum(mb.batch_size() for mb in self.running_mbs)
    _forward_reads_lengths(self, batch)
    with self._forward_isolation(batch, overlap=False):
        half = self.model_worker.pp_last_stage.begin_round(
            batch,
            relay,
            pp_proxy_tensors=pp_proxy_tensors,
            mb_id=mb_id,
            decoding_requests=decoding_requests,
        )
        # The isolation hands the scheduler its batch back for the statements
        # that run between the halves; the second half takes these fields again.
        batch_state = _field_values(batch)
    return PendingLastStageRound(batch=batch, round=half, batch_state=batch_state)


def finish_last_stage_round(
    self: Scheduler, pending: PendingLastStageRound
) -> GenerationBatchResult:
    """The rest of ``_run_last_stage``: the second half inside the same isolation,
    then the batch's new lengths."""
    batch = pending.batch
    scheduler_state = _field_values(batch)
    batch.__dict__.update(pending.batch_state)
    try:
        result, new_seq_lens_cpu = self.model_worker.pp_last_stage.finish_round(
            batch, pending.round, on_accept=pending.on_accept
        )
    finally:
        batch.__dict__.update(scheduler_state)
    batch.spec_info = pending.round.relay
    batch.seq_lens = result.new_seq_lens
    if batch.seq_lens_cpu is not None:
        batch.seq_lens_cpu = new_seq_lens_cpu
        batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
    batch.input_ids = None
    self.update_cache_from_scheduler(batch, result)
    return result


@scheduler_stage_method(SCHEDULER_STAGE_RUN_BATCH)
def run_batch_begin(
    self: Scheduler,
    batch: ScheduleBatch,
    pp_proxy_tensors: Optional[PPProxyTensors],
) -> PendingLastStageRound:
    """``Scheduler.run_batch`` for a verify round of the last stage, up to the
    round's first host read: the statements it runs before the round."""
    launch = self._on_step_launch(batch)
    if self.forward_sleep_time is not None:
        logger.info(f"Scheduler.run_batch sleep {self.forward_sleep_time}s")
        time.sleep(self.forward_sleep_time)
    self._set_sampling_launch_state(batch)
    pending = begin_last_stage_round(self, batch, pp_proxy_tensors)
    pending.launch = launch
    return pending


@scheduler_stage_method(SCHEDULER_STAGE_RUN_BATCH)
def run_batch_finish(
    self: Scheduler, pending: PendingLastStageRound
) -> GenerationBatchResult:
    """The rest of ``Scheduler.run_batch`` for that round. Its other tail
    statements do nothing on this launch: no unified memory and no external linker
    (dspark_pp_launch.split_round_refusal), and a verify round returns no
    logprobs."""
    result = finish_last_stage_round(self, pending)
    result.extend_input_len_per_req = None
    result.extend_logprob_start_len_per_req = None
    self._maybe_report_active_ranks()
    result.forward_launch = pending.launch
    return result


def commit_relayed_engram(
    self: Scheduler,
    fwd_batch: ScheduleBatch,
    verify_ids_2d: Optional[torch.Tensor],
    pp_outputs: PPProxyTensors,
) -> None:
    """A verify's Engram history commits after the accept: the anchor and the accepted
    drafts, never the bonus. The last stage commits inside its round; a plain round
    committed in the forward and left no ids here."""
    if verify_ids_2d is None or self.pp_group.is_last_rank:
        return
    self.tp_worker.model_runner.ngram_embedding_manager.update_after_verify(
        verify_ids_2d=verify_ids_2d,
        req_pool_indices=fwd_batch.req_pool_indices.to(verify_ids_2d.device),
        accept_lens=pp_outputs["spec_accept_lens"].to(verify_ids_2d.device),
    )


def adopt_relayed_chain(
    self: Scheduler,
    batch: ScheduleBatch,
    fwd_rids: list[str],
    pp_outputs: PPProxyTensors,
) -> None:
    """Fold what the last stage drafted (or the bonus alone) into the live batch."""
    width = get_spec().speculative_num_draft_tokens
    chain = pp_outputs.tensors.get("spec_next_chain")
    if chain is None:
        relayed = DSparkPPRelayInput.degenerate(
            rids=fwd_rids,
            bonus_tokens=pp_outputs["spec_bonus_tokens"],
            num_draft_tokens=width,
        )
    else:
        # The rows, and after them the verify lengths of a scheduled verify.
        tokens, verify_lens = unpack_chain(chain, len(fwd_rids), width)
        relayed = DSparkPPRelayInput(
            rids=fwd_rids,
            tokens=tokens,
            has_chain=[True] * len(fwd_rids),
            verify_lens=verify_lens,
        )
    self._pp_spec_set_relay(batch, relayed)
