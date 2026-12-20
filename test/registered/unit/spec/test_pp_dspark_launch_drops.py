"""DSpark under pipeline parallelism: what a launch releases, the forward was told.

A round's work is queued on the forward stream and runs after the scheduler has gone
on. A batch tensor the scheduler replaces at the launch is released there and then,
and a CUDA caching allocator gives its block to the next tensor of the stream that
allocated it, unless the tensor was recorded on the forward stream
(test_pp_dspark_last_stage_lens plays that allocator for the lengths). The lengths
were one such tensor; this test holds the rule for every tensor of the batch, so a
later statement that replaces another one at a launch fails here.

It drives the real launch statements of ``scheduler_pp_dspark`` on a batch whose
tensors say they are on a device. The round itself is a stand-in: whatever a round
rebinds, it rebinds inside the forward isolation, which puts the scheduler's fields
back, so only the statements around it can release a tensor. After a launch:

- on the last stage every released tensor was recorded on the forward stream (today
  the lengths alone are released);
- on an earlier stage nothing is released: its batch keeps what the forward reads
  until the round's output comes back round the ring, which is after that forward.

A tensor counts as released when nothing holds its Python object any more.
"""

import gc
import unittest
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock

import torch

from sglang.srt.managers import scheduler_pp_dspark
from sglang.srt.speculative.dspark_components.dspark_pp_relay import (
    DSparkPPRelayInput,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

LENGTHS = [420, 312, 312, 312, 312]
ROWS = [18, 3, 7, 9, 11]
WIDTH = 6


class _Device(torch.Tensor):
    """A tensor on a device as far as the scheduler can tell, which notes the
    streams it is recorded on."""

    @property
    def is_cuda(self):
        return True

    def record_stream(self, stream):
        self.__dict__.setdefault("_recorded", []).append(stream)


def _device(values, dtype=torch.int64) -> torch.Tensor:
    return torch.Tensor._make_subclass(_Device, torch.tensor(values, dtype=dtype))


@dataclass
class _Batch:
    reqs: List[Any] = field(default_factory=list)
    req_pool_indices: Optional[torch.Tensor] = None
    seq_lens: Optional[torch.Tensor] = None
    orig_seq_lens: Optional[torch.Tensor] = None
    seq_lens_cpu: Optional[torch.Tensor] = None
    seq_lens_sum: Optional[int] = None
    # None between rounds: a round's ids come from the relayed rows.
    input_ids: Optional[torch.Tensor] = None
    out_cache_loc: Optional[torch.Tensor] = None
    forward_mode: Any = None
    return_logprob: bool = False
    spec_info: Any = None

    def batch_size(self) -> int:
        return len(self.reqs)


def _batch() -> _Batch:
    rids = [f"r{i}" for i in range(len(LENGTHS))]
    relay = DSparkPPRelayInput(
        rids=rids,
        tokens=_device([[5] * WIDTH] * len(rids)),
        has_chain=[False] * len(rids),
        verify_lens=_device([WIDTH] * len(rids)),
    )
    return _Batch(
        reqs=[SimpleNamespace(rid=rid) for rid in rids],
        req_pool_indices=_device(ROWS),
        seq_lens=_device(LENGTHS),
        orig_seq_lens=_device([311] * len(rids), dtype=torch.int32),
        seq_lens_cpu=torch.tensor(LENGTHS, dtype=torch.int64),
        spec_info=relay,
    )


Watched = Dict[str, Tuple[weakref.ref, list]]


def _watch(batch: _Batch) -> Watched:
    """Every device tensor the batch and its relayed rows hold at the launch."""
    held = dict(vars(batch))
    held["spec_info.tokens"] = batch.spec_info.tokens
    held["spec_info.verify_lens"] = batch.spec_info.verify_lens
    return {
        name: (weakref.ref(value), value.__dict__.setdefault("_recorded", []))
        for name, value in held.items()
        if isinstance(value, _Device)
    }


def _released(watched: Watched) -> List[str]:
    gc.collect()
    return sorted(name for name, (ref, _) in watched.items() if ref() is None)


def _released_unrecorded(watched: Watched, stream) -> List[str]:
    gc.collect()
    return sorted(
        name
        for name, (ref, recorded) in watched.items()
        if ref() is None and stream not in recorded
    )


class _Round:
    """A last stage's round as the scheduler sees it: it rebinds the batch's fields
    inside the isolation and returns the round's new lengths."""

    def forward_round(self, batch, relay, *, plain, **_):
        self._rebind(batch)
        return SimpleNamespace(new_seq_lens=_device([n + 1 for n in LENGTHS]))

    def begin_round(self, batch, relay, **_):
        self._rebind(batch)
        return SimpleNamespace(relay=relay)

    def finish_round(self, batch, half, on_accept=None):
        self._rebind(batch)
        new = [n + 1 for n in LENGTHS]
        return SimpleNamespace(new_seq_lens=_device(new)), torch.tensor(new)

    @staticmethod
    def _rebind(batch) -> None:
        batch.seq_lens = None
        batch.orig_seq_lens = None
        batch.req_pool_indices = None
        batch.input_ids = None
        batch.out_cache_loc = None
        batch.spec_info = None


def _stage(batch: _Batch, *, last: bool) -> SimpleNamespace:
    @contextmanager
    def isolation(b, *, overlap):
        saved = dict(b.__dict__)
        try:
            yield
        finally:
            b.__dict__.update(saved)

    def plan_uniform_extend(*, req_pool_indices, seq_lens, seq_lens_cpu, width):
        return SimpleNamespace(write_virtual=_device([0] * seq_lens.numel()))

    target = SimpleNamespace(
        model_runner=SimpleNamespace(
            runner_ids=SimpleNamespace(plan_uniform_extend=plan_uniform_extend)
        ),
        forward_batch_generation=lambda batch, pp_proxy_tensors=None: SimpleNamespace(),
    )
    return SimpleNamespace(
        mbs=[batch],
        running_mbs=[batch],
        forward_stream=object(),
        pp_group=SimpleNamespace(is_last_rank=last),
        _forward_isolation=isolation,
        _pp_round_trace=None,
        tp_worker=target,
        model_worker=SimpleNamespace(pp_last_stage=_Round()),
        update_cache_from_scheduler=lambda batch, result: None,
    )


class TestALaunchRecordsWhatItReleases(CustomTestCase):
    def test_last_stage_whole_round(self):
        for plain in (True, False):
            with self.subTest(plain=plain):
                batch = _batch()
                stage = _stage(batch, last=True)
                watched = _watch(batch)
                scheduler_pp_dspark._run_last_stage(
                    stage, batch, batch.spec_info, plain, pp_proxy_tensors=None
                )
                self.assertEqual(_released(watched), ["seq_lens"])
                self.assertEqual(
                    _released_unrecorded(watched, stage.forward_stream), []
                )

    def test_last_stage_round_in_two_halves(self):
        batch = _batch()
        stage = _stage(batch, last=True)
        watched = _watch(batch)
        pending = scheduler_pp_dspark.begin_last_stage_round(
            stage, batch, pp_proxy_tensors=None
        )
        # Between the halves the scheduler's batch is whole.
        self.assertEqual(_released(watched), [])
        scheduler_pp_dspark.finish_last_stage_round(stage, pending)
        del pending
        self.assertEqual(_released(watched), ["seq_lens"])
        self.assertEqual(_released_unrecorded(watched, stage.forward_stream), [])

    def test_earlier_stage_releases_nothing(self):
        batch = _batch()
        stage = _stage(batch, last=False)
        watched = _watch(batch)
        scheduler_pp_dspark.run_pp_dspark_decode_round(stage, batch, None)
        self.assertEqual(_released(watched), [])
        self.assertEqual(batch.seq_lens.tolist(), LENGTHS)

    def test_the_check_sees_an_unrecorded_release(self):
        """Without the record at the launch, the lengths are what it names."""
        batch = _batch()
        stage = _stage(batch, last=True)
        watched = _watch(batch)
        with mock.patch.object(
            scheduler_pp_dspark, "_forward_reads_lengths", lambda self, batch: None
        ):
            scheduler_pp_dspark._run_last_stage(
                stage, batch, batch.spec_info, True, pp_proxy_tensors=None
            )
        self.assertEqual(
            _released_unrecorded(watched, stage.forward_stream), ["seq_lens"]
        )


if __name__ == "__main__":
    unittest.main()
