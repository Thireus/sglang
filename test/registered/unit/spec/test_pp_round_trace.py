"""SGLANG_PP_ROUND_TRACE on the toy ring of pp_dspark_toy_ring.py.

The trace is measurement only. With it on, every stage's file must tile the stage's
time: an iteration's spans add up to the iteration, the lines follow each other
without a gap, so the spans between two launches of a micro-batch add up to its
round; and the run must be the run without it, round for round. Unset, nothing is
created, and the changed files fold back to the program before the trace.
"""

import ast
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from pp_dspark_accept_first_fold import fold_accept_first_off
from pp_dspark_forced_fold import fold_forced_text_off
from pp_dspark_toy_ring import PP, ToyRing, plain_output
from pp_round_trace_fold import fold_trace_off
from test_pp_dspark_split_round import ToyCard, _facts, _requests, _with_stops

from sglang.srt.environ import envs
from sglang.srt.observability import pp_round_trace
from sglang.srt.observability.pp_round_trace import DeviceClock, PPRoundTrace
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

SOURCES = (
    "environ.py",
    "managers/scheduler_pp_dspark.py",
    "managers/scheduler_pp_mixin.py",
    "speculative/dspark_components/dspark_pp_round.py",
)


class ToyClock:
    """A card whose events are passed the moment they are recorded."""

    width_ns = 0

    def __init__(self):
        self.recorded = 0

    def record(self, stream=None):
        self.recorded += 1
        return SimpleNamespace(
            at=pp_round_trace.time.monotonic_ns(), query=lambda: True
        )

    def stale(self, now_ns):
        return False

    def refresh(self):
        pass

    def at(self, event):
        return event.at


def _read(path):
    with open(path) as file:
        return [json.loads(line) for line in file]


class _TraceCase(CustomTestCase):
    def setUp(self):
        scope = envs.SGLANG_ENABLE_PP_SPEC.override(True)
        scope.__enter__()
        self.addCleanup(scope.__exit__, None, None, None)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def _run(self, requests, *, trace, split=True, clock=False, **ring_kwargs):
        prefix = (
            str(self.folder / f"run{len(list(self.folder.iterdir()))}")
            if trace
            else None
        )
        make_clock = (
            (lambda module, device: ToyClock()) if clock else PPRoundTrace.make_clock
        )
        with (
            envs.SGLANG_PP_ROUND_TRACE.override(prefix),
            envs.SGLANG_PP_DSPARK_SPLIT_ROUND.override(split),
            envs.SGLANG_PP_DSPARK_LAUNCH_FIRST.override(True),
            mock.patch.object(PPRoundTrace, "make_clock", staticmethod(make_clock)),
        ):
            ring = ToyRing(requests, **ring_kwargs)
            if split:
                ToyCard(ring, "mixed")
            ring.run(timeout=240)
        files = {}
        for stage in ring.stages:
            stage_trace = stage._pp_round_trace
            if stage_trace is not None:
                stage_trace.close()
                files[stage.rank] = _read(stage_trace.path)
        return ring, files

    def _assert_tiles(self, lines, label):
        """Every line starts where the one before it ended, and an iteration's spans
        are the iteration."""
        timed = [line for line in lines if "t0" in line]
        self.assertGreater(len(timed), 3, label)
        for before, after in zip(timed, timed[1:]):
            self.assertEqual(before["t0"] + before["ns"], after["t0"], label)
        for line in timed:
            if "s" in line:
                self.assertEqual(sum(line["s"][1::2]), line["ns"], label)
                self.assertTrue(all(ns >= 0 for ns in line["s"][1::2]), label)
                self.assertEqual(line["s"][-2], "tail", label)
        return timed


class TestTraceOff(_TraceCase):
    def test_unset_nothing_is_created(self):
        requests = _requests(2, max_new=20)
        ring, files = self._run(requests, trace=False)
        self.assertEqual(files, {})
        self.assertTrue(all(stage._pp_round_trace is None for stage in ring.stages))
        self.assertIsNone(ring.last_stage.trace)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_the_fold_removes_the_trace_from_a_loop(self):
        before = """
def loop(self):
    self.ingest()
    batch = self.schedule()
    if batch:
        result = self.launch(batch)
    self.exchange()
"""
        after = """
def loop(self):
    trace = self._pp_round_trace
    if trace is not None:
        trace.begin(0)
    self.ingest()
    if trace is not None:
        trace.mark("intake")
    batch = self.schedule()
    if batch:
        if trace is not None:
            device_start = trace.device_event()
        result = self.launch(batch)
        if trace is not None:
            trace.mark("launch")
            trace.device_span("forward", device_start, trace.device_event())
    self.exchange()
    if trace is not None and (self.pending is not None or any(self.mbs)):
        trace.keep()
"""
        folded = ast.dump(fold_trace_off(ast.parse(after)))
        self.assertEqual(folded, ast.dump(ast.parse(before)))
        # A statement that is not the trace's stays.
        other = after.replace("self.exchange()", "self.exchange(); self.extra()")
        self.assertNotEqual(
            ast.dump(fold_trace_off(ast.parse(other))), ast.dump(ast.parse(before))
        )


@unittest.skipUnless(
    os.environ.get("SGLANG_TEST_PP_ROUND_TRACE_BASE_TREE"),
    "needs SGLANG_TEST_PP_ROUND_TRACE_BASE_TREE, the tree the trace was cut from",
)
class TestUnsetIsTheBaseProgram(CustomTestCase):
    def test_every_source_file_folds_to_the_base(self):
        base_root = (
            Path(os.environ["SGLANG_TEST_PP_ROUND_TRACE_BASE_TREE"])
            / "python/sglang/srt"
        )
        here = Path(__file__).resolve().parents[4] / "python/sglang/srt"
        for rel in SOURCES:
            with self.subTest(file=rel):
                base = ast.parse((base_root / rel).read_text())
                patched = ast.parse((here / rel).read_text())
                self.assertNotEqual(ast.dump(base), ast.dump(patched))
                # SGLANG_PP_DSPARK_ACCEPT_FIRST and SGLANG_PP_DSPARK_FORCED_TEXT
                # came after the trace: off first.
                patched = fold_accept_first_off(fold_forced_text_off(patched))
                patched = fold_trace_off(patched)
                self.assertEqual(ast.dump(base), ast.dump(patched))


class TestTraceTilesTheRound(_TraceCase):
    def test_one_stream_the_spans_add_up_to_the_round(self):
        """One request, a right draft: every stage launches one verify a round, and
        the spans between two launches are the time between them."""
        requests = _requests(1, max_new=120)
        for split in (False, True):
            with self.subTest(split=split):
                ring, files = self._run(
                    requests, trace=True, split=split, accuracy=1.0, seed=4
                )
                self.assertEqual(sorted(files), list(range(PP)))
                for rank, lines in files.items():
                    head = lines[0]
                    self.assertEqual(head["trace"], "pp_round")
                    self.assertEqual(head["rank"], rank)
                    self.assertEqual(head["loop_size"], PP)
                    self.assertEqual(head["split_round"], split and rank == PP - 1)
                    self.assertIn("clock", lines[1])
                    timed = self._assert_tiles(lines, f"stage {rank}")
                    launches = [l for l in timed if l.get("k") == "v"]
                    self.assertGreater(len(launches), 10)
                    self.assertTrue(all(l["n"] == 1 for l in launches))
                    for before, after in zip(launches, launches[1:]):
                        self.assertEqual(before["mb"], after["mb"])
                        between = [
                            l for l in timed if before["t0"] <= l["t0"] < after["t0"]
                        ]
                        self.assertEqual(
                            sum(l["ns"] for l in between), after["t0"] - before["t0"]
                        )
                        spans = sum(sum(l["s"][1::2]) for l in between if "s" in l)
                        idle = sum(l["ns"] for l in between if "idle" in l)
                        self.assertEqual(spans + idle, after["t0"] - before["t0"])
                    names = set().union(*(l["s"][0::2] for l in timed if "s" in l))
                    wanted = {
                        "intake",
                        "schedule",
                        "launch",
                        "exchange",
                        "result",
                        "tail",
                    }
                    if rank < PP - 1:
                        wanted |= {
                            "pass_reqs",
                            "verify_window",
                            "verify_prepare",
                            "verify_forward",
                            "send_proxy",
                            "recv_out",
                            "prep_result",
                        }
                    else:
                        wanted |= {
                            "verify_window",
                            "verify_forward",
                            "accept_launch",
                            "commit_launch",
                            "draft_prepare",
                            "draft_propose",
                            "rows_wait",
                            "send_out",
                        }
                        if split:
                            wanted |= {
                                "card_wait",
                                "accept_read",
                                "draft_pack",
                                "finish_post",
                            }
                    if rank > 0:
                        wanted.add("recv_proxy")
                    self.assertLessEqual(
                        wanted, names, f"stage {rank}: {wanted - names}"
                    )

    def test_the_run_is_the_run_without_the_trace(self):
        scenarios = {
            "one stream": (
                lambda: _requests(1, max_new=60),
                dict(accuracy=0.8, seed=2),
            ),
            "five requests": (lambda: _requests(5, arrival_gap=4), dict(accuracy=0.8)),
            "stops and finishes": (
                lambda: _with_stops(_requests(8, arrival_gap=2, max_new=20), 5),
                dict(accuracy=0.7, seed=3, max_micro_batch=3),
            ),
            "chunked prefill, auto": (
                lambda: _requests(3, arrival_gap=6, max_new=30, prompt_len=20),
                dict(accuracy=0.5, chunk=4, seed=5, mode="auto"),
            ),
        }
        for label, (make, ring_kwargs) in scenarios.items():
            for split in (False, True):
                with self.subTest(scenario=label, split=split):
                    requests = make()
                    off, _ = self._run(
                        requests, trace=False, split=split, **ring_kwargs
                    )
                    on, files = self._run(
                        requests, trace=True, split=split, clock=True, **ring_kwargs
                    )
                    want, got = _facts(off), _facts(on)
                    for key in want:
                        self.assertEqual(got[key], want[key], f"{label}: {key}")
                    for stage in on.stages:
                        for r in requests:
                            self.assertEqual(
                                stage.finished_rids[r["rid"]],
                                plain_output(r["prompt"], r["max_new"], r.get("stop")),
                            )
                    for rank, lines in files.items():
                        self._assert_tiles(lines, f"{label}, stage {rank}")

    def test_device_spans_name_their_launch(self):
        requests = _requests(2, max_new=40)
        for split in (False, True):
            with self.subTest(split=split):
                ring, files = self._run(
                    requests, trace=True, split=split, clock=True, accuracy=0.9
                )
                for rank, lines in files.items():
                    self.assertTrue(lines[0]["device_clock"])
                    launched = {l["i"]: l for l in lines if "k" in l}
                    device = [l for l in lines if "dev" in l]
                    kinds = {l["dev"] for l in device}
                    if rank == PP - 1 and split:
                        self.assertEqual(kinds, {"forward", "verify", "draft"})
                    else:
                        self.assertEqual(kinds, {"forward"})
                    self.assertGreater(len(device), 10)
                    for l in device:
                        self.assertLessEqual(l["s"], l["e"])
                        if l["dev"] != "draft":
                            # A launch's span belongs to the iteration that launched.
                            self.assertIn(l["i"], launched)
                            line = launched[l["i"]]
                            self.assertEqual(l["mb"], line["mb"])
                            self.assertLessEqual(line["t0"], l["s"])
                            self.assertLessEqual(l["e"], line["t0"] + line["ns"])
                    verifies = sum(l.get("k") == "v" for l in lines)
                    spans = sum(l["dev"] in ("verify", "forward") for l in device)
                    self.assertGreaterEqual(spans, verifies - 1)

    def test_idle_turns_fold_into_one_line(self):
        requests = [
            {"rid": "a", "prompt": [5, 6, 7], "max_new": 6, "arrival": 0},
            {"rid": "b", "prompt": [8, 9], "max_new": 6, "arrival": 300},
        ]
        ring, files = self._run(requests, trace=True, split=True)
        for rank, lines in files.items():
            timed = self._assert_tiles(lines, f"stage {rank}")
            idle = [l for l in timed if "idle" in l]
            self.assertTrue(idle)
            self.assertGreater(max(l["idle"] for l in idle), 10)
            # Far fewer lines than iterations.
            self.assertLess(len(timed), ring.stages[rank].iterations)


class TestTraceFile(CustomTestCase):
    def test_a_full_file_stops(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "t.jsonl")
            trace = PPRoundTrace(path, rank=0, max_bytes=2000)
            for i in range(200):
                trace.begin(i % 3)
                trace.mark("intake")
                trace.note(k="v", n=1)
            trace.close()
            lines = _read(path)
            self.assertEqual(lines[-1], {"full": 2000})
            self.assertLess(os.path.getsize(path), 2400)

    def test_the_device_clock_places_an_event_on_the_host_clock(self):
        """A card whose own clock runs 5 ms ahead of the host's and reads its events
        in milliseconds: an event 3 ms after the anchor is 3 ms after it on the
        host's clock."""
        now = [1_000_000_000]
        wait = [20_000]
        card_ms = lambda: now[0] / 1e6 + 5.0

        class Event:
            def __init__(self, enable_timing=False):
                assert enable_timing
                self.stamp = None

            def record(self, stream=None):
                self.stamp = card_ms()

            def synchronize(self):
                now[0] += wait[0]

            def query(self):
                return True

            def elapsed_time(self, end):
                return end.stamp - self.stamp

        module = SimpleNamespace(Event=Event, Stream=lambda: object())
        with mock.patch.object(pp_round_trace.time, "monotonic_ns", lambda: now[0]):
            clock = DeviceClock(module)
            self.assertEqual(clock.width_ns, 20_000)
            now[0] += 3_000_000
            event = clock.record()
            # The anchor is taken for the middle of its wait: half a width late.
            self.assertAlmostEqual(clock.at(event), now[0] + 10_000, delta=2)
            self.assertFalse(clock.stale(now[0]))
            now[0] += 400_000_000
            self.assertTrue(clock.stale(now[0]))
            clock.refresh()
            self.assertFalse(clock.stale(now[0]))
            # An event from before the new anchor keeps its place.
            self.assertAlmostEqual(clock.at(event), 1_003_030_000, delta=2)
            # A card that passes an anchor late (a long kernel) keeps the one it
            # has while that one is young, and takes the late one when it is old.
            width = clock.width_ns
            wait[0] = 900_000
            now[0] += 400_000_000
            clock.refresh()
            self.assertEqual(clock.width_ns, width)
            self.assertFalse(clock.stale(now[0]))
            self.assertAlmostEqual(clock.at(event), 1_003_030_000, delta=2)
            now[0] += 2_000_000_000
            clock.refresh()
            self.assertEqual(clock.width_ns, 900_000)


if __name__ == "__main__":
    unittest.main()
