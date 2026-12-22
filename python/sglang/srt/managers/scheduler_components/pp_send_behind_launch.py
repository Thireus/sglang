"""Send a verify round's rows behind its launch (SGLANG_PP_SEND_BEHIND_LAUNCH).

A pipeline stage launches micro-batch k, waits for the output of micro-batch k+1,
processes it, and only then sends k's rows to the next stage. With two micro-batches
in flight that output often comes later than the end of k's forward, and the next
card waits for it with nothing to do. With the switch on, a stage sends the rows of a
verify round right behind the launch, before it waits for that output.

- Order. The stage first passes on the output of k's previous round, then sends the
  rows, then receives. The next stage's host needs that output; behind the rows, on
  the same connection, it would arrive when the forward ends. Each pair of stages
  sees the messages it saw without the switch, in the same order.
- Stream. The rows wait for the forward on a stream of their own. On the stream of
  the receives, the stage's next receive would wait for the forward as well.
- Buffer. A replayed graph writes its output where the replay before it did, and the
  next micro-batch's replay may start before the next stage has read these rows. So
  they are copied on the forward stream, right behind the forward, and the copy is
  sent. No forward waits for a send.

Prompt batches and plain rounds send their rows where they did. Every forward runs on
the same inputs in the same order.
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, Dict, Optional

import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.distributed.pp_sync_window import PPSyncSendWindow
from sglang.srt.managers.utils import allocate_distinct_stream
from sglang.srt.runtime_context import get_disagg, get_parallel

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.utils import GenerationBatchResult

logger = logging.getLogger(__name__)

SEND_BEHIND_LAUNCH_ENV = "SGLANG_PP_SEND_BEHIND_LAUNCH"

# Older sends of rows that may still be on their way when the next one goes out.
UNWAITED_SENDS = 2


def _copy_rows(tensors: Dict[str, Any]) -> Dict[str, Any]:
    return {
        key: value.clone() if isinstance(value, torch.Tensor) else value
        for key, value in tensors.items()
    }


def send_behind_launch_refusal(scheduler: Scheduler) -> Optional[str]:
    """Why this launch cannot send the rows behind the launch, or None."""
    if not scheduler._pp_dspark_launch_first:
        return (
            "it moves the sends of DSpark's verify rounds on the pipeline, with "
            "SGLANG_PP_DSPARK_LAUNCH_FIRST"
        )
    parallel = get_parallel()
    if parallel.pp_size < 3:
        return "two stages share one connection for both directions"
    if parallel.pp_async_batch_depth > 0:
        return "--pp-async-batch-depth exchanges the outputs before the launch"
    if get_disagg().disaggregation_mode != DisaggregationMode.NULL.value:
        return "a disaggregated launch runs another loop"
    return None


def set_send_behind_launch(scheduler: Scheduler, enabled: bool) -> None:
    """Switch it on or off, at launch or in a running engine. The stages need not
    switch in the same round: no message changes."""
    if scheduler._pp_send_behind is not None:
        scheduler._pp_send_behind.drain()
        scheduler._pp_send_behind = None
    if not enabled:
        logger.info("Send behind the launch: off")
        return
    refusal = send_behind_launch_refusal(scheduler)
    if refusal is not None:
        logger.warning(
            f"Send behind the launch: off, {SEND_BEHIND_LAUNCH_ENV} ignored ({refusal})"
        )
        return
    logger.info(
        "Send behind the launch: on, a verify round's rows leave before the stage "
        f"waits for the next output ({SEND_BEHIND_LAUNCH_ENV})"
    )
    if not scheduler.pp_group.is_last_rank:
        scheduler._pp_send_behind = SendBehindLaunch(scheduler)


class SendBehindLaunch:
    """The early sends of one stage while the switch is on."""

    def __init__(self, scheduler: Scheduler) -> None:
        self._scheduler = scheduler
        self._stream = None
        if str(scheduler.device).startswith("cuda"):
            streams = (
                scheduler.schedule_stream,
                scheduler.forward_stream,
                scheduler.copy_stream,
                scheduler.pp_comm_stream,
            )
            self._stream = allocate_distinct_stream(
                scheduler.device_module, [s for s in streams if s is not None]
            )
        # A window counts the send it opens.
        self._sends = PPSyncSendWindow(UNWAITED_SENDS + 1)
        # The launched round whose rows the next exchange sends, and the last one
        # whose rows left that way.
        self._due: Optional[GenerationBatchResult] = None
        self._sent: Optional[GenerationBatchResult] = None

    def note_launch(self, result: GenerationBatchResult) -> None:
        """Right behind a launch: a verify round's rows leave in this exchange."""
        self._due = result if result.spec_verify_ids is not None else None

    @property
    def rows_due(self) -> bool:
        return self._due is not None

    def has_sent(self, result: GenerationBatchResult) -> bool:
        return self._sent is result

    def send_rows(self) -> None:
        """Send the rows of the round just launched, if they are due."""
        result, self._due = self._due, None
        if result is None:
            return
        self._sent = result
        scheduler = self._scheduler
        with torch.profiler.record_function("send_proxy_dict_to_next_stage"):
            with scheduler.forward_stream_ctx:
                rows = _copy_rows(result.pp_hidden_states_proxy_tensors.tensors)
                ready = scheduler.device_module.Event()
                ready.record(scheduler.device_module.current_stream())
            rows["__msg_type__"] = "proxy"
            with self._stream_ctx():
                # The waits of older sends order this stream behind them, so what
                # they carried is not reused before it is read.
                self._sends.begin_round()
                scheduler.device_module.current_stream().wait_event(ready)
                if self._stream is not None:
                    for value in rows.values():
                        if isinstance(value, torch.Tensor) and not value.is_cpu:
                            value.record_stream(self._stream)
                self._sends.add(
                    scheduler.pp_group.send_tensor_dict(
                        tensor_dict=rows,
                        all_gather_group=scheduler.attn_tp_group,
                        async_send=True,
                    )
                )

    def _stream_ctx(self):
        if self._stream is None:
            return nullcontext()
        return self._scheduler.device_module.stream(self._stream)

    def drain(self) -> None:
        """Wait for every send, as the loop does without the switch."""
        with self._stream_ctx():
            for _ in range(UNWAITED_SENDS + 1):
                self._sends.begin_round()
