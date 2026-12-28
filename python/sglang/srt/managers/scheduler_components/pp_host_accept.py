"""A verify round's accept as host values on the ring (SGLANG_PP_DSPARK_HOST_ACCEPT).

The first stage starts a micro-batch's next round when the last stage's output has come
back: it processes the accepted tokens, schedules, and launches the verify of the chain
the last stage has drafted. The output carries card tensors, so the first stage's host
waits until the draft has run before it can read the accept, and does all of that while
no card works on this micro-batch.

The accept is on the last stage's host before the draft is launched. With the switch on
it travels as host values, and the first stage never waits for the card:

- The last stage queues the copies of the accept to its host behind the verify. While a
  micro-batch slot is free, it sends the values ahead of the draft in a message without
  tensors; with every slot in flight the last card is the busy one, and they ride in the
  output message, which costs that stage nothing.
- The first stage processes them as they come. It takes the output itself before the
  launch that verifies its chain; that launch waits for the chain on the card, behind
  the schedule stream. The output then goes on to the next stage as it always did.
- Reading the output used to hold the first stage's host behind its own card. What is
  left of that is one wait: a launch is prepared once the forward two launches back
  is over, so the host never gets further ahead of the card than one launch.

The other stages, the forwards, their inputs and their order do not change.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.runtime_context import get_disagg, get_exec, get_spec
from sglang.srt.utils.device import async_d2h, async_h2d

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import P2PWork
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.scheduler_pp_dspark import PendingLastStageRound
    from sglang.srt.managers.scheduler_pp_mixin import PPBatchMetadata

logger = logging.getLogger(__name__)

HOST_ACCEPT_ENV = "SGLANG_PP_DSPARK_HOST_ACCEPT"

# The message ahead of the draft, and the key of the values in either message.
_ACCEPT = "accept"
_VALUES = "spec_host_accept"


def host_accept_refusal(scheduler: Scheduler) -> Optional[str]:
    """Why this launch cannot send the accept as host values, or None."""
    if not scheduler._pp_dspark_relay or not envs.SGLANG_PP_DSPARK_SPLIT_ROUND.get():
        return (
            "it is for DSpark's verify rounds on the pipeline, with "
            "SGLANG_PP_DSPARK_SPLIT_ROUND"
        )
    if get_disagg().disaggregation_mode != DisaggregationMode.NULL.value:
        return "a disaggregated launch runs another loop"
    if get_exec().features.enable_return_routed_experts:
        return "the routed experts come back with the output"
    return None


def set_host_accept(scheduler: Scheduler, enabled: bool) -> None:
    """Switch it on or off, at launch or in a running engine. The first stage reads
    what a message is, so a round that began before the switch ends as it began."""
    if scheduler._pp_host_accept is not None:
        scheduler._pp_host_accept.close()
        scheduler._pp_host_accept = None
    if not enabled:
        logger.info("Host accept: off")
        return
    refusal = host_accept_refusal(scheduler)
    if refusal is not None:
        logger.warning(f"Host accept: off, {HOST_ACCEPT_ENV} ignored ({refusal})")
        return
    logger.info(
        "Host accept: on, the first stage processes a verify round's accept while "
        f"the last stage drafts ({HOST_ACCEPT_ENV})"
    )
    if scheduler.pp_group.is_first_rank:
        scheduler._pp_host_accept = FirstStageHostAccept(scheduler)
    elif scheduler.pp_group.is_last_rank:
        scheduler._pp_host_accept = LastStageHostAccept(scheduler)


class LastStageHostAccept:
    """The last stage's part: read the accept, send it."""

    def __init__(self, scheduler: Scheduler) -> None:
        self._scheduler = scheduler
        self._works: List[P2PWork] = []
        self.num_ahead = 0
        self.num_attached = 0

    def queue(self, pending: PendingLastStageRound) -> None:
        """In a round's first half, on the forward stream behind the accept: start
        the copies that ``pending.launched`` will cover."""
        outcome = pending.round.outcome
        logits_output = outcome.logits_output
        if logits_output is not None and (
            logits_output.sampling_mask_output is not None
            or logits_output.auxiliary_device_output is not None
        ):
            # The first stage needs more than the accept to process this round.
            return
        pending.host_accept = {
            "next_token_ids": async_d2h(outcome.next_token_ids),
            "accept_lens": async_d2h(outcome.commit_lens),
            "new_seq_lens": async_d2h(outcome.new_seq_lens),
        }

    def send(self, pending: PendingLastStageRound) -> None:
        """Behind the wait for the verify and ahead of the draft: the values on their
        own while a slot is free."""
        if pending.host_accept is None:
            return
        # The accept has its way already: no message of card tensors ahead of the draft.
        pending.on_accept = None
        pending.host_accept = {
            key: (value.dtype, value.tolist())
            for key, value in pending.host_accept.items()
        }
        scheduler = self._scheduler
        if all(mb is not None for mb in scheduler.mbs):
            return
        self._wait()
        self._works = scheduler.pp_group.send_tensor_dict(
            tensor_dict={_VALUES: pending.host_accept, "__msg_type__": _ACCEPT},
            all_gather_group=scheduler.attn_tp_group,
            async_send=True,
        )
        pending.host_accept = None
        self.num_ahead += 1

    def attach(self, pending: PendingLastStageRound, output: Dict[str, Any]) -> None:
        """The values that did not go ahead ride in the output."""
        if pending.host_accept is not None:
            output[_VALUES] = pending.host_accept
            self.num_attached += 1

    def _wait(self) -> None:
        works, self._works = self._works, []
        for work in works:
            work.wait()

    def close(self) -> None:
        self._wait()


class FirstStageHostAccept:
    """The first stage's part: process the accept, then take the output."""

    def __init__(self, scheduler: Scheduler) -> None:
        self._scheduler = scheduler
        # The round whose output is still to be taken: its batch, the rids that ran
        # it, and the output if it came with the values.
        self._due: Optional[Tuple[ScheduleBatch, List[str], Optional[tuple]]] = None
        self.num_ahead = 0
        self.num_attached = 0

    @property
    def output_due(self) -> bool:
        return self._due is not None

    def take(
        self, batch: ScheduleBatch, metadata: PPBatchMetadata
    ) -> Optional[Tuple[GenerationBatchResult, Any]]:
        """The next message of the last stage. With host values: the result to
        process and an event of this stage's own forward, which is over. An output
        without them is left to the loop's own receive: None."""
        scheduler = self._scheduler
        with scheduler.pp_comm_stream_ctx:
            message = scheduler.pp_group.recv_tensor_dict(
                all_gather_group=scheduler.attn_tp_group
            )
            received = scheduler._pp_record_comm_event()
        if scheduler._pp_round_trace is not None:
            scheduler._pp_round_trace.mark("recv_out")
        kind = message.get("__msg_type__", "default")
        values = message.pop(_VALUES, None)
        if values is None:
            scheduler._pp_tensor_dict_inbox[kind].append((message, received))
            return None
        fwd_batch = metadata.fwd_batch if metadata.fwd_batch is not None else batch
        fwd_rids = [req.rid for req in fwd_batch.reqs]
        ahead = kind == _ACCEPT
        self.num_ahead += ahead
        self.num_attached += not ahead
        self._due = (batch, fwd_rids, None if ahead else (message, received))
        return self._result(batch, fwd_batch, metadata, values), metadata.forward_done

    def _result(self, batch, fwd_batch, metadata, values) -> GenerationBatchResult:
        """What ``_pp_prep_batch_result`` builds of a verify round, from host values.
        Its card work is copies of host values on the schedule stream: they wait for
        nothing, and what is scheduled or launched next comes behind them."""
        from sglang.srt.managers.scheduler_pp_dspark import commit_relayed_engram

        scheduler = self._scheduler
        host = {
            key: torch.tensor(rows, dtype=dtype)
            for key, (dtype, rows) in values.items()
        }
        accept_lens, new_seq_lens = host["accept_lens"], host["new_seq_lens"]
        device = batch.seq_lens.device
        commit_relayed_engram(
            scheduler,
            fwd_batch,
            metadata.spec_verify_ids,
            {
                "spec_accept_lens": async_h2d(
                    accept_lens.tolist(), dtype=accept_lens.dtype, device=device
                )
            },
        )
        rows = {req.rid: i for i, req in enumerate(fwd_batch.reqs)}
        live_rids = [req.rid for req in batch.reqs]
        if live_rids != list(rows):
            own = batch.seq_lens.tolist()
            new_seq_lens = torch.tensor(
                [
                    int(new_seq_lens[rows[rid]]) if rid in rows else own[i]
                    for i, rid in enumerate(live_rids)
                ],
                dtype=batch.seq_lens.dtype,
            )
        batch.seq_lens = async_h2d(
            new_seq_lens.tolist(), dtype=new_seq_lens.dtype, device=device
        )
        if batch.seq_lens_cpu is not None:
            batch.seq_lens_cpu = new_seq_lens
            batch.seq_lens_sum = int(new_seq_lens.sum())
        next_token_ids = host["next_token_ids"]
        return GenerationBatchResult(
            next_token_ids=next_token_ids,
            accept_lens=accept_lens,
            new_seq_lens=host["new_seq_lens"],
            speculative_num_draft_tokens=get_spec().speculative_num_draft_tokens,
            speculative_output_stride=next_token_ids.numel() // len(rows),
            can_run_cuda_graph=metadata.can_run_cuda_graph,
            fpm_timing=metadata.fpm_timing,
            forward_launch=metadata.forward_launch,
            unified_forward_done=metadata.unified_forward_done,
        )

    def take_output(self, mb_id: int) -> None:
        """Before the launch of micro-batch ``mb_id`` that verifies the round's chain:
        the output, which the exchange passes on, and the chain into the batch. The
        host does not wait for the draft; the schedule stream does, and the launch
        behind it."""
        scheduler = self._scheduler
        older = scheduler.mb_metadata[(mb_id - 2) % len(scheduler.mb_metadata)]
        if older is not None and older.forward_done is not None:
            older.forward_done.synchronize()
        self._take_output()

    def _take_output(self) -> None:
        scheduler = self._scheduler
        (batch, fwd_rids, output), self._due = self._due, None
        if output is None:
            output = scheduler._pp_recv_dict_from_prev_stage()
        tensors, received = output
        stream = scheduler.device_module.current_stream()
        if received is not None:
            stream.wait_event(received)
        for tensor in tensors.values():
            if isinstance(tensor, torch.Tensor) and not tensor.is_cpu:
                # The host does not wait for this stream before it lets go of them.
                tensor.record_stream(stream)
        scheduler.pp_outputs = PPProxyTensors(tensors)
        self._adopt_chain(batch, fwd_rids, scheduler.pp_outputs)

    def _adopt_chain(self, batch, fwd_rids, output: PPProxyTensors) -> None:
        from sglang.srt.managers.scheduler_pp_dspark import adopt_relayed_chain
        from sglang.srt.speculative.dspark_components.dspark_pp_relay import (
            DSparkPPRelayInput,
        )
        from sglang.srt.speculative.dspark_components.dspark_pp_verify_schedule import (
            unpack_chain,
        )

        rows, chain = batch.spec_info, output.tensors.get("spec_next_chain")
        if (
            chain is None
            or not isinstance(rows, DSparkPPRelayInput)
            or rows.rids != fwd_rids
        ):
            # The batch has changed since, or nothing was drafted. Folding the rows in
            # by request copies an index to the card, which waits for the draft.
            adopt_relayed_chain(self._scheduler, batch, fwd_rids, output)
            return
        # The same requests in the same order: every row is the relayed one.
        width = get_spec().speculative_num_draft_tokens
        tokens, verify_lens = unpack_chain(chain, len(fwd_rids), width)
        rows.tokens = tokens.clone()
        rows.verify_lens = None if verify_lens is None else verify_lens.clone()
        rows.has_chain = [True] * len(fwd_rids)

    def close(self) -> None:
        if not self.output_due:
            return
        for metadata in self._scheduler.mb_metadata:
            if metadata is not None and metadata.forward_done is not None:
                metadata.forward_done.synchronize()
        self._take_output()
