import os
import re
from typing import Mapping, Optional, Tuple

PP_DSPARK_MIN_FREE_SLOTS_ENV = "SGLANG_PP_DSPARK_MIN_FREE_SLOTS"


def resolve_min_free_slots(
    user_value: Optional[int],
    admission_cap: int,
    is_dflash_family: bool = False,
) -> Optional[int]:
    """Resolve the min-free-slots threshold (None = disabled).

    An explicit user value always wins, but one <= 1 or at or above
    admission_cap disables the delay. When unset, DFlash workloads fall back to
    the legacy formula over admission_cap, preserving the always-on behavior
    and disabled when the cap is < 8; other workloads stay disabled.
    """
    limit = max(0, int(admission_cap))
    if user_value is not None:
        # A threshold at or above the cap is never met while a request runs,
        # so every admission would wait for the running batch to drain.
        return user_value if 1 < user_value < limit else None
    if is_dflash_family and limit >= 8:
        return min(4, max(2, (limit + 5) // 6))
    return None


def resolve_pp_dflash_default(
    admission_cap: int,
    running_cap: Optional[int],
) -> Optional[int]:
    """The hold of a DFlash-family algorithm under pipeline parallelism when
    nothing sets it (None = no default of its own).

    The legacy formula over all running requests, counted against the free
    slots of one micro-batch: with 27 running and 9 a micro-batch, 4. Sized to
    the micro-batch alone (upstream's default) it is 2, and with DSpark on a
    3-stage pipeline the 25-stream agent load ran about 7 % slower: each
    admission is a target and a draft prefill pass, and the smaller hold
    admits about twice as often. A value at or above the micro-batch would
    never be met while a request runs, so it gives no default.
    """
    if running_cap is None:
        return None
    cap = max(0, int(admission_cap))
    total = max(0, int(running_cap))
    if total < 8:
        return None
    value = min(4, max(2, (total + 5) // 6))
    return value if 1 < value < cap else None


def resolve_min_free_slots_rule(
    user_value: Optional[int],
    admission_cap: int,
    is_dflash_family: bool = False,
    *,
    pp_size: int = 1,
    pp_value: Optional[int] = None,
    running_cap: Optional[int] = None,
) -> Tuple[Optional[int], str]:
    """The threshold the scheduler uses (None = no hold) and why, for its log.

    admission_cap is the scheduler's get_admission_cap(): under pipeline
    parallelism the micro-batch size (--pp-max-micro-batch-size). running_cap
    is the scheduler's limit on all running requests: given, a DFlash-family
    algorithm (DSpark) under pipeline parallelism holds by
    resolve_pp_dflash_default (4 free slots with 27 running and 9 a
    micro-batch); not given, by resolve_min_free_slots over the micro-batch (2).
    pp_value (SGLANG_PP_DSPARK_MIN_FREE_SLOTS) replaces that default under
    pipeline parallelism, where --min-free-slots-delay is refused: <= 1 turns
    the hold off, N >= 2 holds for N free slots (at most the cap). In any other
    launch the result is resolve_min_free_slots's.
    """
    cap = max(0, int(admission_cap))
    stock = resolve_min_free_slots(user_value, cap, is_dflash_family)
    if user_value is not None:
        why = f"--min-free-slots-delay {user_value}"
    elif stock is not None:
        why = f"the DFlash-family default min(4, max(2, ({cap} + 5) // 6))"
    else:
        why = "no --min-free-slots-delay and no DFlash-family default"
    if user_value is None and is_dflash_family and pp_size > 1:
        pp_default = resolve_pp_dflash_default(cap, running_cap)
        if pp_default is not None:
            stock = pp_default
            why = (
                "the DFlash-family default under pipeline parallelism "
                f"min(4, max(2, ({int(running_cap)} + 5) // 6)) over all running "
                f"requests (micro-batch of {cap})"
            )
    if pp_value is None:
        return stock, why
    if pp_size <= 1 or not is_dflash_family:
        return stock, (
            f"{why}; SGLANG_PP_DSPARK_MIN_FREE_SLOTS={pp_value} ignored "
            "(it applies to a DFlash-family algorithm under pipeline parallelism)"
        )
    threshold = min(int(pp_value), cap)
    stock_text = "off" if stock is None else str(stock)
    capped = "; capped at the micro-batch size" if int(pp_value) > cap else ""
    why = (
        f"SGLANG_PP_DSPARK_MIN_FREE_SLOTS={pp_value} under pipeline parallelism "
        f"(micro-batch of {cap}{capped}; stock: {stock_text})"
    )
    return (threshold if threshold > 1 else None), why


def read_pp_min_free_slots(
    environ: Optional[Mapping[str, str]] = None,
) -> Optional[int]:
    """SGLANG_PP_DSPARK_MIN_FREE_SLOTS from the launch environment (None = unset).

    A value that is not a whole number stops the launch instead of falling back
    to the default hold, so that a typo cannot go unnoticed.
    """
    raw = (os.environ if environ is None else environ).get(PP_DSPARK_MIN_FREE_SLOTS_ENV)
    if raw is None:
        return None
    if re.fullmatch(r"[+-]?[0-9]+", raw.strip()) is None:
        raise ValueError(
            f"{PP_DSPARK_MIN_FREE_SLOTS_ENV}={raw!r} is not a whole number. "
            "Accepted values: unset (the default hold), 1 or less (no hold), or "
            "N >= 2 (hold until N slots of the micro-batch are free, at most its "
            "size)."
        )
    return int(raw.strip())


# Scheduling rounds a prefill whose waiting requests all fit in the free slots
# is held, so that requests arriving under sustained load still coalesce, before
# it is admitted anyway. Rounds rather than wall time keep TP ranks in agreement.
MAX_FITTING_HOLD_ROUNDS = 8


def resolve_fitting_hold_rounds(
    is_dflash_family: bool, pp_size: int, pp_rounds: int
) -> Optional[int]:
    """Rounds a prefill whose waiting requests all fit in the free slots is held
    (None: until the slots are free).

    A DFlash-family algorithm under pipeline parallelism takes pp_rounds
    (SGLANG_PP_DSPARK_FITTING_HOLD_ROUNDS, negative = no bound): one scheduler
    serves the micro-batches in turn and counts one round per micro-batch, so
    MAX_FITTING_HOLD_ROUNDS passes in under three turns of a 3-stage pipeline
    and few admissions would still coalesce.
    """
    if pp_size <= 1 or not is_dflash_family:
        return MAX_FITTING_HOLD_ROUNDS
    return None if pp_rounds < 0 else pp_rounds


class MinFreeSlotsDelayer:
    """Delay fresh prefill admissions until at least ``min_free_slots`` running-
    request slots free up, batching them into one admission instead of one at a
    time. Useful when each admission is expensive (e.g. DFlash's draft prefill).
    When every waiting request already fits in the free slots, the prefill is
    held for at most ``max_fitting_hold_rounds`` rounds rather than until the
    running batch drains; None holds it until the slots are free.

    Per-rank local: running-batch slots are private to each DP rank, so a rank
    with free slots does not wait for a congested peer.
    """

    def __init__(
        self,
        min_free_slots: int,
        max_fitting_hold_rounds: Optional[int] = MAX_FITTING_HOLD_ROUNDS,
    ):
        self._min_free_slots = min_free_slots
        self._max_fitting_hold_rounds = max_fitting_hold_rounds
        self._fitting_hold_rounds = 0

    @property
    def min_free_slots(self) -> int:
        return self._min_free_slots

    def should_delay(
        self, *, running_bs: int, num_allocatable_reqs: int, num_waiting_reqs: int
    ) -> bool:
        if running_bs == 0 or num_allocatable_reqs >= self._min_free_slots:
            self._fitting_hold_rounds = 0
            return False
        if num_waiting_reqs > num_allocatable_reqs:
            self._fitting_hold_rounds = 0
            return True
        if (
            self._max_fitting_hold_rounds is None
            or self._fitting_hold_rounds < self._max_fitting_hold_rounds
        ):
            self._fitting_hold_rounds += 1
            return True
        self._fitting_hold_rounds = 0
        return False
