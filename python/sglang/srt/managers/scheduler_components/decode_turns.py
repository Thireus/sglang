"""Decode turns between prefill batches (SGLANG_PREFILL_DECODE_TURN_TOKENS).

The scheduler runs prefill first: while a prompt is being prefilled chunk by
chunk, or while admissible prompts keep waiting, no running request decodes.
With a budget of N prefill tokens, a running batch that holds decoding requests
takes one scheduling round to decode once N prefill tokens were launched since
its last decode round. The prefill batch that round would have built is built
by the next round that prefills, unchanged: the budget moves when a chunk runs,
never what it holds.

Every input is scheduler state that the ranks of a TP group and the stages of
a pipeline share (the count of prefill tokens launched, which running batch a
round serves, whether it decodes), never a clock, so they all take the same
turns. Each of them logs its own count of the turns it took, so that their
logs can be held against one another.

/set_internal_state changes the budget of a running engine
(prefill_decode_turn_tokens, 0 = off): the request reaches every rank and stage
in the same round, before that round is scheduled.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)

DECODE_TURN_TOKENS_ENV = "SGLANG_PREFILL_DECODE_TURN_TOKENS"

# A prefill that goes on logs its count every this many turns.
LOG_EVERY_TURNS = 64


def read_decode_turn_tokens() -> int:
    """SGLANG_PREFILL_DECODE_TURN_TOKENS of the launch: 0 when unset (no decode
    turns), else the budget in prefill tokens.

    A value that is not a whole number of tokens stops the launch instead of
    leaving the switch off, so that a typo cannot go unnoticed.
    """
    try:
        budget_tokens = envs.SGLANG_PREFILL_DECODE_TURN_TOKENS.get() or 0
        if budget_tokens < 0:
            raise ValueError(f"{budget_tokens} is below 0")
    except ValueError as err:
        raise ValueError(
            f"{DECODE_TURN_TOKENS_ENV} is not a whole number of prefill tokens "
            f"({err}). Accepted values: unset or 0 (prefill first, no decode "
            "turns), or N >= 1 (a running batch decodes once N prefill tokens "
            "were launched since its last decode round)."
        ) from None
    return budget_tokens


def decode_turns_refusal(
    *,
    require_mlp_sync: bool,
    is_mixed_chunk: bool,
    disaggregated: bool,
    prefill_decode_interval: bool,
) -> Optional[str]:
    """Why this launch takes no decode turns although a budget is set, or None."""
    if require_mlp_sync:
        # A rank that defers its prefill alone would leave the collectives its
        # peers enter that round.
        return "the ranks of data-parallel attention schedule in step"
    if is_mixed_chunk:
        return "--enable-mixed-chunk already decodes inside prefill batches"
    if disaggregated:
        return "a prefill or decode server of a disaggregated launch runs one phase"
    if prefill_decode_interval:
        # Its deferred rounds are not asked for a turn: two cadences that do
        # not know of each other.
        return "--prefill-decode-interval already spaces the prefill batches"
    return None


def decode_turns_launch_facts(scheduler: Scheduler) -> Dict[str, bool]:
    """What decode_turns_refusal reads of a launch."""
    return dict(
        require_mlp_sync=scheduler.require_mlp_sync,
        is_mixed_chunk=scheduler.is_mixed_chunk,
        disaggregated=scheduler.disaggregation_mode != DisaggregationMode.NULL,
        prefill_decode_interval=scheduler.prefill_decode_interval > 0,
    )


def decode_turns_update_refusal(scheduler: Scheduler, value: Any) -> Optional[str]:
    """Why a running engine cannot take ``value`` as its budget, or None."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return f"{value!r} is not a whole number of prefill tokens"
    if value == 0:
        return None
    return decode_turns_refusal(**decode_turns_launch_facts(scheduler))


def set_decode_turns(scheduler: Scheduler, budget_tokens: int) -> None:
    """Change the budget of a running engine; 0 switches the turns off. The
    waits are counted anew from this round."""
    if scheduler.decode_turns is not None:
        scheduler.decode_turns.end_count(scheduler.processed_tokens_counter)
    scheduler.decode_turns = None
    if budget_tokens == 0:
        logger.info("Decode turns: off")
        return
    scheduler.decode_turns = build_decode_turns(
        budget_tokens, **decode_turns_launch_facts(scheduler)
    )


def build_decode_turns(
    budget_tokens: int,
    *,
    require_mlp_sync: bool,
    is_mixed_chunk: bool,
    disaggregated: bool,
    prefill_decode_interval: bool,
) -> Optional[PrefillDecodeTurns]:
    """The decode turns of a launch that set a budget, or None where it cannot
    take them; logs which rule is in force."""
    refusal = decode_turns_refusal(
        require_mlp_sync=require_mlp_sync,
        is_mixed_chunk=is_mixed_chunk,
        disaggregated=disaggregated,
        prefill_decode_interval=prefill_decode_interval,
    )
    if refusal is not None:
        logger.warning(
            f"Decode turns: off, {DECODE_TURN_TOKENS_ENV}={budget_tokens} "
            f"ignored ({refusal})"
        )
        return None
    logger.info(
        "Decode turns: a running batch decodes once "
        f"{budget_tokens} prefill tokens were launched since its last decode "
        f"round ({DECODE_TURN_TOKENS_ENV})"
    )
    return PrefillDecodeTurns(budget_tokens)


class PrefillDecodeTurns:
    """Which scheduling rounds decode instead of prefilling.

    One instance per scheduler. ``slot`` names the running batch a round serves:
    the micro-batch of a pipeline, 0 everywhere else. ``prefill_tokens`` is the
    scheduler's count of prefill tokens launched so far.
    """

    def __init__(self, budget_tokens: int):
        if budget_tokens < 1:
            raise ValueError(f"budget_tokens must be >= 1, got {budget_tokens}")
        self.budget_tokens = budget_tokens
        # Per slot: the prefill-token count when it last decoded or held nothing
        # that decodes.
        self._marks: Dict[int, int] = {}
        self._round = 0
        self._last_turn_round: Optional[int] = None
        # Rounds turned to decode so far, for the logs and the tests.
        self.num_turns = 0
        # The prefill being counted for the log, from the first round that saw
        # it pending: (round, prefill tokens, turns) at that round. Only the
        # log reads it.
        self._counted_from: Optional[Tuple[int, int, int]] = None

    def owed(self, slot: int, prefill_tokens: int) -> int:
        """Prefill tokens launched since the slot's last decode round."""
        return prefill_tokens - self._marks.get(slot, prefill_tokens)

    def due(
        self,
        slot: int,
        *,
        decodes: bool,
        prefill_pending: bool,
        prefill_tokens: int,
        num_slots: int = 1,
    ) -> bool:
        """Whether this round decodes the slot's running batch instead of
        building a prefill batch. Called once a scheduling round.

        ``decodes``: the slot's running batch holds requests that decode.
        ``prefill_pending``: a prompt is between two chunks or waits for
        admission, so there is a prefill to hold back.
        ``num_slots``: the running batches the rounds serve in turn.
        """
        self._round += 1
        self._count_for_the_log(prefill_pending, prefill_tokens)
        if not decodes:
            # Nobody waits here: what joins later has waited from now on.
            self._marks[slot] = prefill_tokens
            return False
        mark = self._marks.setdefault(slot, prefill_tokens)
        if not prefill_pending or prefill_tokens - mark < self.budget_tokens:
            return False
        if (
            self._last_turn_round is not None
            and self._round - self._last_turn_round <= num_slots
        ):
            # After a turn the next num_slots rounds take none. A pipeline then
            # holds one decode turn among its batches in flight: its stages
            # stay fed with chunks and the turn's result is back, behind them,
            # by the slot's next round. The round after those belongs to the
            # next slot, so slots that owe a turn together take theirs one
            # after the other and none takes two while another waits.
            return False
        self._last_turn_round = self._round
        # Spent now, whether or not the round finds a batch to decode.
        self._marks[slot] = prefill_tokens
        self.num_turns += 1
        if (self.num_turns - self._counted_from[2]) % LOG_EVERY_TURNS == 0:
            self._log_count(prefill_tokens, "the prefill goes on")
        return True

    def note_decode(self, slot: int, prefill_tokens: int) -> None:
        """The slot's running batch was scheduled to decode this round."""
        self._marks[slot] = prefill_tokens

    def _count_for_the_log(self, prefill_pending: bool, prefill_tokens: int) -> None:
        """Open the count at the first round that sees a prefill pending and
        log it at the first round that sees none, if turns were taken."""
        if self._counted_from is None:
            if prefill_pending:
                self._counted_from = (self._round, prefill_tokens, self.num_turns)
        elif not prefill_pending:
            if self.num_turns > self._counted_from[2]:
                self._log_count(prefill_tokens, "the prefill ended")
            self._counted_from = None

    def end_count(self, prefill_tokens: int) -> None:
        """Log the prefill being counted when the turns are changed under it."""
        if self._counted_from is not None and self.num_turns > self._counted_from[2]:
            self._log_count(prefill_tokens, "the turns were changed")
        self._counted_from = None

    def _log_count(self, prefill_tokens: int, state: str) -> None:
        """One line a rank or stage: equal lines mean equal turns."""
        first_round, first_tokens, first_turns = self._counted_from
        logger.info(
            f"Decode turns: {self.num_turns - first_turns} turns in "
            f"{self._round - first_round} rounds, "
            f"{prefill_tokens - first_tokens} prefill tokens launched "
            f"({state}); {self.num_turns} turns since the launch"
        )
