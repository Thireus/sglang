"""Even seating over the micro-batches of a pipeline (SGLANG_PP_EVEN_SEATING).

A pipeline serves its micro-batches in turn, and a waiting request joins the one
that is served when it is admitted, whatever the others hold: eight streams can
sit as 7+1+0. A stage's forward grows with the requests in it, so the largest
micro-batch paces the whole loop. With the switch on, a waiting request goes to
the micro-batch that holds the fewest requests: a round admits only as many of
the waiting requests as would land in the micro-batch it serves if they were
handed out one at a time. Requests that run never move.

Every stage decides alone and all of them must decide alike: a stage that seats a
request elsewhere runs its batch on another batch's rows. So the decision reads
what the stages share by construction: which requests sit in which micro-batch,
how many wait, the rounds. It never reads ``batch_is_full``, free memory or a
clock. Each stage logs a digest of its decisions: equal lines mean equal
decisions.

A request between two chunks is handed its seat before the waiting ones, whatever
chunk comes next. With --prefill-chunk-share-min-tokens that keeps a short prompt
out of the chunks it could share: one that waits alone gets no seat until the long
prompt is read. With SGLANG_PP_SEAT_CHUNK_SHARERS a chunk that cannot be the last
one reserves no seat, and the waiting requests are handed theirs.
"""

from __future__ import annotations

import logging
import zlib
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, List, Optional, Sequence

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)

EVEN_SEATING_ENV = "SGLANG_PP_EVEN_SEATING"
SEAT_CHUNK_SHARERS_ENV = "SGLANG_PP_SEAT_CHUNK_SHARERS"

# A request refused its seat waits at most this many passes over the
# micro-batches; the next round then admits as without the switch.
PATIENCE_PASSES = 2

# The digest is logged every this many decisions, and when the switch goes off.
LOG_EVERY_DECISIONS = 512

# The lists of the requests that hold a place in a micro-batch. A request that
# ended is in no list, a retracted one waits again, and one between two chunks
# joins the micro-batch that runs its last chunk.
_SEATED_KINDS = frozenset({ListKind.PREFILL_LAUNCHED, ListKind.DECODING})


def seats(counts: Sequence[int], slot: int, waiting: int, cap: int, hold: int) -> int:
    """How many of ``waiting`` requests the micro-batch ``slot`` may admit now.

    ``counts``: the requests each micro-batch holds. ``cap``: the most one may
    hold. ``hold``: the free places a micro-batch that is not empty needs before
    it admits anyone (MinFreeSlotsDelayer; 1 without a hold).

    The requests are handed out one at a time to the emptiest micro-batch that
    admits; on a tie the one being served wins, then the loop's order. With no
    other micro-batch to sit in, all of them may come: the rule without the
    switch, whose own limits still hold.
    """
    num_slots = len(counts)
    order = [(slot + i) % num_slots for i in range(num_slots)]
    held = {i: counts[i] for i in order if counts[i] == 0 or cap - counts[i] >= hold}
    if not held.keys() - {slot}:
        return waiting
    landed_here = 0
    for _ in range(waiting):
        emptiest = min(held, key=held.__getitem__)
        if held[emptiest] >= cap:
            break
        held[emptiest] += 1
        landed_here += emptiest == slot
    return landed_here


def _is_seated(req: Req) -> bool:
    return req.owner_list is not None and req.owner_list.kind in _SEATED_KINDS


def seated_counts(
    slot: int,
    running_batch: ScheduleBatch,
    running_mbs: Sequence[ScheduleBatch],
    launched: Sequence[Sequence[Optional[ScheduleBatch]]],
) -> List[int]:
    """The requests each micro-batch holds, in the round that serves ``slot``.

    ``running_batch``: the served micro-batch with its last prefill merged, which
    ``running_mbs[slot]`` gets only after the round. ``launched``: per micro-batch
    the batch in flight and the last one processed: a prefill's requests are in
    no running batch yet, except the one that has chunks to come.
    """
    counts = []
    for i, running in enumerate(running_mbs):
        if i == slot:
            seated = {id(req) for req in running_batch.reqs if _is_seated(req)}
        else:
            seated = {id(req) for req in running.reqs if _is_seated(req)}
            for batches in launched:
                batch = batches[i]
                if batch is not None and batch.forward_mode.is_extend():
                    seated.update(
                        id(req)
                        for req in batch.reqs
                        if req is not batch.chunked_req and _is_seated(req)
                    )
        counts.append(len(seated))
    return counts


def even_seating_refusal(scheduler: Scheduler) -> Optional[str]:
    """Why this launch cannot seat evenly, or None."""
    if get_parallel().pp_size <= 1:
        return "without a pipeline there is one running batch"
    if scheduler.require_mlp_sync:
        return "the ranks of data-parallel attention admit in step"
    if scheduler.is_mixed_chunk:
        return "--enable-mixed-chunk runs decoding requests inside prefill batches"
    if scheduler.disaggregation_mode != DisaggregationMode.NULL:
        return "a disaggregated launch runs another loop"
    if scheduler.enable_priority_preemption:
        return "a preempting request takes a place in the micro-batch being served"
    return None


def set_even_seating(scheduler: Scheduler, enabled: bool) -> None:
    """Switch the seating on or off, at launch or in a running engine."""
    if scheduler.even_seating is not None:
        scheduler.even_seating.log_digest()
        scheduler.even_seating = None
    if not enabled:
        logger.info("Even seating: off")
        return
    refusal = even_seating_refusal(scheduler)
    if refusal is not None:
        logger.warning(f"Even seating: off, {EVEN_SEATING_ENV} ignored ({refusal})")
        return
    logger.info(
        "Even seating: on, a waiting request joins the micro-batch that holds the "
        f"fewest ({EVEN_SEATING_ENV})"
    )
    scheduler.even_seating = EvenSeating()
    set_seat_chunk_sharers(scheduler, envs.SGLANG_PP_SEAT_CHUNK_SHARERS.get())


def seat_chunk_sharers_refusal(scheduler: Scheduler) -> Optional[str]:
    """Why no waiting request can be seated beside a chunk here, or None."""
    if scheduler.even_seating is None:
        return f"it changes {EVEN_SEATING_ENV}, which is off"
    if not scheduler.schedule_planner.shares_chunks:
        return "without --prefill-chunk-share-min-tokens a chunk is not shared"
    return None


def set_seat_chunk_sharers(scheduler: Scheduler, enabled: bool) -> None:
    """Switch the seats beside a chunk on or off, at launch or in a running engine.
    Switching the even seating on again takes the launch's value."""
    refusal = seat_chunk_sharers_refusal(scheduler) if enabled else None
    if scheduler.even_seating is not None:
        scheduler.even_seating.seat_chunk_sharers = enabled and refusal is None
    if refusal is not None:
        logger.warning(
            f"Seats beside a chunk: off, {SEAT_CHUNK_SHARERS_ENV} ignored ({refusal})"
        )
    elif enabled:
        logger.info(
            "Seats beside a chunk: on, a chunk that is not a prompt's last one "
            f"reserves no seat ({SEAT_CHUNK_SHARERS_ENV})"
        )
    else:
        logger.info("Seats beside a chunk: off")


def next_chunk_may_be_last(scheduler: Scheduler) -> bool:
    """Whether the request between two chunks may end its prompt this round.

    Memory and the requests that share the chunk only shorten it, so a prompt with
    more than a whole chunk left cannot end. What is left of the prompt is the same
    on every stage: the stages run the same chunks.
    """
    req = scheduler.chunked_req
    chunk = scheduler.chunked_prefill_size
    if (
        chunk is None
        or scheduler.dynamic_chunk_sizer is not None
        # prefix_len is behind until the verdict of an external load.
        or req.pp_linker_verdict_pending
    ):
        return True
    return len(req.full_untruncated_fill_ids) - req.prefix_len <= chunk


@dataclass(frozen=True)
class Seating:
    """What one round may do: how many waiting requests it admits, and whether
    the request between two chunks may run its last one and stay."""

    waiting: int
    last_chunk: bool


class EvenSeating:
    """The decisions of one stage while the switch is on."""

    def __init__(self) -> None:
        # SGLANG_PP_SEAT_CHUNK_SHARERS (set_seat_chunk_sharers).
        self.seat_chunk_sharers = False
        self._round = 0
        # Whether this round refused a seat, and the rounds that did since the
        # last prefill was launched.
        self._refused = False
        self._refused_in_a_row = 0
        # For the log and the tests.
        self.num_decisions = 0
        self.num_refused = 0
        self.num_past_patience = 0
        self.digest = 0

    def seat_round(self, scheduler: Scheduler, running_batch: ScheduleBatch) -> Seating:
        """``decide`` for the micro-batch the scheduler serves this round."""
        waiting = len(scheduler.waiting_queue)
        chunk_pending = scheduler.chunked_req is not None
        slot, counts = 0, []
        if waiting or chunk_pending:
            slot = next(
                i
                for i, batch in enumerate(scheduler.running_mbs)
                if batch is scheduler.running_batch
            )
            counts = seated_counts(
                slot,
                running_batch,
                scheduler.running_mbs,
                (scheduler.mbs, scheduler.last_mbs),
            )
        delayer = scheduler.min_free_slots_delayer
        return self.decide(
            slot=slot,
            counts=counts,
            waiting=waiting,
            chunk_pending=chunk_pending,
            cap=scheduler.get_admission_cap(),
            hold=1 if delayer is None else delayer.min_free_slots,
            chunk_needs_seat=(
                not self.seat_chunk_sharers
                or not chunk_pending
                or next_chunk_may_be_last(scheduler)
            ),
        )

    def decide(
        self,
        *,
        slot: int,
        counts: Sequence[int],
        waiting: int,
        chunk_pending: bool,
        cap: int,
        hold: int,
        chunk_needs_seat: bool = True,
    ) -> Seating:
        """The seating of this round. Called once a round that may prefill.

        ``chunk_pending``: a request is between two chunks. It is handed its seat
        before the waiting ones, and needs it only if its last chunk is next.
        ``chunk_needs_seat`` False: it is not, and the waiting ones are seated as if
        nobody were between two chunks.
        """
        self._round += 1
        self._refused = False
        if not waiting and not chunk_pending:
            self._refused_in_a_row = 0
            return Seating(waiting=0, last_chunk=True)
        if self._refused_in_a_row >= PATIENCE_PASSES * len(counts):
            # The emptiest micro-batch did not take them (no memory for them, for
            # one): admit as without the switch, until something is launched.
            self.num_past_patience += 1
            seating = Seating(waiting=waiting, last_chunk=True)
        else:
            last_chunk = not chunk_pending or seats(counts, slot, 1, cap, hold) > 0
            landed = seats(counts, slot, waiting + chunk_pending, cap, hold)
            seating = Seating(
                waiting=landed - (chunk_pending and last_chunk), last_chunk=last_chunk
            )
            # What waits behind a request between two chunks waits for it anyway.
            self._refused = not (last_chunk if chunk_pending else seating.waiting)
            self._refused_in_a_row += self._refused
            self.num_refused += self._refused
        if not chunk_needs_seat:
            # The pass does not ask the admission hold while a chunk is pending.
            held = counts[slot] > 0 and cap - counts[slot] < hold
            seating = replace(
                seating, waiting=0 if held else seats(counts, slot, waiting, cap, hold)
            )
        self._note(slot, counts, waiting, chunk_pending, seating)
        return seating

    def note_prefill(self) -> None:
        """This round launches a prefill batch. If it refused a seat, that was to a
        request whose next chunk was not its last: it needed none yet."""
        self.num_refused -= self._refused
        self._refused = False
        self._refused_in_a_row = 0

    def _note(self, slot, counts, waiting, chunk_pending, seating) -> None:
        self.num_decisions += 1
        decision = (
            self._round,
            slot,
            *counts,
            waiting,
            int(chunk_pending),
            seating.waiting,
            int(seating.last_chunk),
        )
        self.digest = zlib.crc32(repr(decision).encode(), self.digest)
        if self.num_decisions % LOG_EVERY_DECISIONS == 0:
            self.log_digest()

    def log_digest(self) -> None:
        """One line a stage: equal lines mean equal decisions."""
        logger.info(
            f"Even seating: {self.num_decisions} decisions in {self._round} rounds, "
            f"{self.num_refused} refused a seat, {self.num_past_patience} past the "
            f"patience, digest {self.digest:08x}"
        )
