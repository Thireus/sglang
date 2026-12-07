"""SGLANG_PP_ROUND_TRACE: where a pipeline stage's loop spends its iterations.

Measurement only. Given a path prefix, each stage process writes
``<prefix>.pp<rank>.<pid>.jsonl``, one line an iteration of ``event_loop_pp``:

    {"i": 812, "mb": 0, "t0": <ns>, "ns": <ns>, "s": ["intake", <ns>, ...],
     "k": "v", "n": 1}

``t0`` is the iteration's start on the host's monotonic clock, ``ns`` its length and
``s`` the host time between the loop's named points, in the loop's order, a name
then its nanoseconds: a mark gives the time since the mark before it to its name,
so the spans of a line add up to ``ns``, every nanosecond between two iteration
starts belongs to exactly one span, and ``t0`` plus the spans up to a mark is the
time of that mark. ``k`` is what
the iteration launched (``v`` a verify round, ``p`` a plain one, ``x`` a prefill
batch) and ``n`` its requests. Iterations of an idle pipeline fold into one line,
``{"idle": <iterations>, "t0": ..., "ns": ...}``.

A launch also leaves ``{"dev": "verify", "i": 812, "mb": 0, "s": <ns>, "e": <ns>}``:
the start and the end of its work on the card, on the same host clock, read from
timing events once the card has passed them. The stage processes of one host share
that clock, so their files line up as one timeline of a round.

``{"clock": <monotonic ns>, "epoch": <wall ns>}`` lines place the file in wall
time. Off (the default) nothing is created and the loop tests one attribute a
point.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_FORMAT = 1
# How often the device clock takes a new anchor, the widest bracket a new anchor
# may have to replace a younger one, how old an anchor may get (a card reads the
# time between two events as a float of milliseconds), and how often the wall
# clock is written.
_ANCHOR_NS = 250_000_000
_ANCHOR_WIDTH_NS = 100_000
_ANCHOR_MAX_NS = 2_000_000_000
_CLOCK_NS = 1_000_000_000
_FLUSH_LINES = 512


class DeviceClock:
    """This process's card's timing events on the host's monotonic clock.

    An anchor is an event recorded on a stream of its own, which nothing else
    uses, and waited for at once: the card passed it between the two host
    readings around that wait. Any other event is the anchor's time plus the
    card's own reading of the time between the two. A card in the middle of a
    long kernel passes the anchor late, and the bracket around the wait says so:
    such an anchor does not replace one that is still young.
    """

    def __init__(self, device_module) -> None:
        self._module = device_module
        self._stream = device_module.Stream()
        self._anchor = None
        self._anchor_ns = 0
        self._tried_ns = 0
        self.width_ns = 0
        self.refresh()

    def record(self, stream=None):
        event = self._module.Event(enable_timing=True)
        event.record(stream)
        return event

    def refresh(self) -> None:
        event = self._module.Event(enable_timing=True)
        before = time.monotonic_ns()
        event.record(self._stream)
        event.synchronize()
        after = time.monotonic_ns()
        self._tried_ns = after
        if (
            self._anchor is not None
            and after - before > _ANCHOR_WIDTH_NS
            and after - self._anchor_ns < _ANCHOR_MAX_NS
        ):
            return
        self._anchor = event
        self._anchor_ns = (before + after) // 2
        self.width_ns = after - before

    def stale(self, now_ns: int) -> bool:
        return now_ns - self._tried_ns > _ANCHOR_NS

    def at(self, event) -> int:
        return self._anchor_ns + int(self._anchor.elapsed_time(event) * 1e6)


class PPRoundTrace:
    def __init__(
        self,
        path: str,
        *,
        rank: int,
        facts: Optional[Dict[str, Any]] = None,
        clock: Optional[DeviceClock] = None,
        max_bytes: int = 0,
    ) -> None:
        self.path = path
        self._clock = clock
        self._file = open(path, "w", buffering=1 << 20)
        self._max_bytes = max_bytes
        self._bytes = 0
        self._unflushed = 0
        self._full = False
        # The open iteration.
        self._iteration = -1
        self._mb = 0
        self._t0 = 0
        self._last = 0
        self._spans: List[Any] = []
        self._facts: Dict[str, Any] = {}
        self._kept = False
        # Quiet iterations not written yet: their count, start and length.
        self._idle = [0, 0, 0]
        # Launches whose events the card has not passed: (name, i, mb, start, end).
        self._device: List[Tuple[str, int, int, Any, Any]] = []
        self._clock_written_ns = 0
        now = time.monotonic_ns()
        self._write(
            {
                "trace": "pp_round",
                "format": _FORMAT,
                "rank": rank,
                "pid": os.getpid(),
                "device_clock": clock is not None,
                **(facts or {}),
            }
        )
        self._write_clock(now)

    @staticmethod
    def make_clock(device_module, device) -> Optional[DeviceClock]:
        """The card's clock, on a card."""
        import torch

        if torch.cuda.is_available() and str(device).startswith("cuda"):
            return DeviceClock(device_module)
        return None

    @classmethod
    def create(
        cls,
        *,
        rank: int,
        device_module=None,
        device="cpu",
        facts: Optional[Dict[str, Any]] = None,
    ) -> PPRoundTrace:
        """The trace of this stage's loop, at the switch's prefix."""
        path = f"{envs.SGLANG_PP_ROUND_TRACE.get()}.pp{rank}.{os.getpid()}.jsonl"
        trace = cls(
            path,
            rank=rank,
            facts=facts,
            clock=cls.make_clock(device_module, device),
            max_bytes=envs.SGLANG_PP_ROUND_TRACE_MAX_MB.get() << 20,
        )
        logger.info(
            "Pipeline stage %d writes its loop's host and device spans to %s "
            "(SGLANG_PP_ROUND_TRACE; measurement only).",
            rank,
            path,
        )
        return trace

    # ---- the loop's side ---------------------------------------------------------

    def begin(self, mb_id: int) -> None:
        """An iteration starts; the one before it is complete."""
        now = time.monotonic_ns()
        if self._iteration >= 0:
            self._close_iteration(now)
        self._iteration += 1
        self._mb = mb_id
        self._t0 = now
        self._spans = []
        self._facts = {}
        self._kept = False
        if self._device:
            self._read_device()
        if self._clock is not None and self._clock.stale(now):
            self._clock.refresh()
        if now - self._clock_written_ns > _CLOCK_NS and not self._idle[0]:
            self._write_clock(now)
        # What the trace itself took is a span like any other.
        self._last = now
        self.mark("trace")

    def mark(self, name: str) -> None:
        """The host time since the mark before this one is ``name``'s."""
        now = time.monotonic_ns()
        self._spans.append(name)
        self._spans.append(now - self._last)
        self._last = now

    def note(self, **facts) -> None:
        """What this iteration launched or processed; it is written whole."""
        self._facts.update(facts)
        self._kept = True

    def keep(self) -> None:
        """A micro-batch is in flight: this iteration is no idle turn."""
        self._kept = True

    def device_event(self, stream=None):
        """A timing event on the current stream, or on ``stream``."""
        if self._clock is None:
            return None
        return self._clock.record(stream)

    def device_span(self, name: str, start, end) -> None:
        """The card's work between two of this iteration's events."""
        if start is not None and end is not None:
            self._device.append((name, self._iteration, self._mb, start, end))

    def close(self) -> None:
        if self._file.closed:
            return
        now = time.monotonic_ns()
        if self._iteration >= 0:
            self._close_iteration(now)
            self._iteration = -1
        self._write_idle()
        self._file.close()

    # ---- the file ----------------------------------------------------------------

    def _close_iteration(self, now: int) -> None:
        self._spans.append("tail")
        self._spans.append(now - self._last)
        length = now - self._t0
        if not self._kept:
            idle = self._idle
            if not idle[0]:
                idle[1] = self._t0
                # A load has ended: what it wrote is on the disk for a reader.
                self._file.flush()
                self._unflushed = 0
            idle[0] += 1
            idle[2] += length
            return
        self._write_idle()
        self._write(
            {
                "i": self._iteration,
                "mb": self._mb,
                "t0": self._t0,
                "ns": length,
                "s": self._spans,
                **self._facts,
            }
        )

    def _write_idle(self) -> None:
        count, start, length = self._idle
        if count:
            self._write({"idle": count, "t0": start, "ns": length})
            self._idle = [0, 0, 0]

    def _write_clock(self, now: int) -> None:
        self._clock_written_ns = now
        line = {"clock": now, "epoch": time.time_ns()}
        if self._clock is not None:
            line["anchor_width"] = self._clock.width_ns
        self._write(line)

    def _read_device(self) -> None:
        waiting = []
        for span in self._device:
            name, iteration, mb_id, start, end = span
            if not end.query():
                waiting.append(span)
                continue
            self._write(
                {
                    "dev": name,
                    "i": iteration,
                    "mb": mb_id,
                    "s": self._clock.at(start),
                    "e": self._clock.at(end),
                }
            )
        self._device = waiting

    def _write(self, line: Dict[str, Any]) -> None:
        if self._full:
            return
        text = json.dumps(line, separators=(",", ":"))
        self._bytes += len(text) + 1
        if self._max_bytes and self._bytes > self._max_bytes:
            self._full = True
            text = json.dumps({"full": self._max_bytes})
            logger.warning(
                "%s reached SGLANG_PP_ROUND_TRACE_MAX_MB: nothing more is written.",
                self.path,
            )
        self._file.write(text)
        self._file.write("\n")
        self._unflushed += 1
        if self._unflushed >= _FLUSH_LINES or self._full:
            self._file.flush()
            self._unflushed = 0
