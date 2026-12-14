"""DSpark under pipeline parallelism: the last stage's round keeps the lengths it reads.

The last stage computes a round's new lengths on the forward stream at the round's
end, from ``batch.seq_lens`` (a plain round's ``prefix_lens + 1``, a verify's
accept), and the scheduler replaces ``batch.seq_lens`` with them as soon as the
round is launched. The lengths it replaces can be another stream's tensor: the
relayed lengths of the previous round, a recomposition, a merge's or a filter's. A
CUDA caching allocator hands a released block to the next tensor of the stream that
allocated it at once, unless the tensor was recorded on the stream that still reads
it. The round then adds one to that tensor's bytes, and its new lengths go round the
ring to every stage.

The test plays that allocator for one block of lengths and drives the real
``scheduler_pp_dspark`` round of the last stage: the forward stream runs its reads
when synchronized, and the block's stream allocates an int32 pair (311, 311) next:
read as one int64 and plus one, that is (311 << 32) + 312, the wild start offset the
first stage read in the crash (311 is the length of the prefix-hit prefills that had
joined that batch). Without the record the round's first new length is that value;
with it, the request's length plus one.
"""

import unittest
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, List, Optional

import torch

from sglang.srt.managers import scheduler_pp_dspark
from sglang.srt.speculative.dspark_components.dspark_pp_relay import (
    DSparkPPRelayInput,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

LENGTHS = [420, 312, 312, 312, 312]
PREFILL_LENGTH = 311
WILD = (PREFILL_LENGTH << 32) + PREFILL_LENGTH + 1


class _Stream:
    """A stream whose work runs when the test synchronizes it."""

    def __init__(self):
        self.work = []

    def enqueue(self, fn) -> None:
        self.work.append(fn)

    def synchronize(self) -> None:
        work, self.work = self.work, []
        for fn in work:
            fn()


class _DeviceLengths(torch.Tensor):
    """Lengths in the block, on a device as far as the scheduler can tell."""

    @property
    def is_cuda(self):
        return True

    def record_stream(self, stream):
        self._recorded.append(stream)


class _Block:
    """One block of a stream-ordered caching allocator. Released, it goes to its
    stream's next tensor at once, or once the recorded streams' work so far has
    run."""

    def __init__(self):
        self.raw = torch.zeros(64, dtype=torch.int64)
        self.busy = False

    def lengths(self, values: List[int]) -> torch.Tensor:
        assert not self.busy
        self.busy = True
        view = self.raw[: len(values)]
        view.copy_(torch.tensor(values, dtype=torch.int64))
        tensor = torch.Tensor._make_subclass(_DeviceLengths, view)
        recorded = []
        tensor._recorded = recorded
        weakref.finalize(tensor, self._release, recorded)
        return tensor

    def _release(self, recorded) -> None:
        if not recorded:
            self.busy = False
            return
        for stream in recorded:
            stream.enqueue(lambda: setattr(self, "busy", False))

    def next_int32_pair(self, pair) -> bool:
        """The block's stream allocates its next tensor (8 bytes) and writes it."""
        if self.busy:
            return False
        self.raw[:1].view(torch.int32).copy_(torch.tensor(pair, dtype=torch.int32))
        return True

    def read(self, n: int) -> torch.Tensor:
        """What a kernel given the lengths' address reads: the memory, not a
        tensor that keeps it."""
        return self.raw[:n].clone()


@dataclass
class _Batch:
    reqs: List[Any] = field(default_factory=list)
    seq_lens: Optional[torch.Tensor] = None
    seq_lens_cpu: Optional[torch.Tensor] = None
    seq_lens_sum: Optional[int] = None
    input_ids: Optional[torch.Tensor] = None
    spec_info: Any = None

    def batch_size(self) -> int:
        return len(self.reqs)


class _LastStage:
    """The round's device work of DSparkPPLastStage: the new lengths are the read
    lengths plus the committed rows, computed on the forward stream at the end."""

    def __init__(self, block: _Block, stream: _Stream):
        self.block = block
        self.stream = stream

    def _new_lengths(self, n: int, commit: int) -> torch.Tensor:
        new = torch.empty(n, dtype=torch.int64)
        self.stream.enqueue(lambda: new.copy_(self.block.read(n) + commit))
        return new

    def forward_round(self, batch, relay, *, plain, **_):
        n = batch.seq_lens.numel()
        # As prepare_plain_round does inside the isolation.
        batch.seq_lens = None
        return SimpleNamespace(new_seq_lens=self._new_lengths(n, 1))

    def begin_round(self, batch, relay, **_):
        return SimpleNamespace(relay=relay, n=batch.seq_lens.numel())

    def finish_round(self, batch, half, on_accept=None):
        new = self._new_lengths(half.n, 1)
        return SimpleNamespace(new_seq_lens=new), torch.tensor(LENGTHS) + 1


def _stage(batch: _Batch, block: _Block) -> SimpleNamespace:
    stream = _Stream()

    @contextmanager
    def isolation(b, *, overlap):
        saved = dict(b.__dict__)
        try:
            yield
        finally:
            b.__dict__.update(saved)

    return SimpleNamespace(
        mbs=[batch],
        running_mbs=[batch],
        forward_stream=stream,
        _forward_isolation=isolation,
        model_worker=SimpleNamespace(pp_last_stage=_LastStage(block, stream)),
        update_cache_from_scheduler=lambda batch, result: None,
    )


def _batch(block: _Block) -> _Batch:
    rids = [f"r{i}" for i in range(len(LENGTHS))]
    return _Batch(
        reqs=[SimpleNamespace(rid=rid) for rid in rids],
        seq_lens=block.lengths(LENGTHS),
        seq_lens_cpu=torch.tensor(LENGTHS, dtype=torch.int64),
        spec_info=DSparkPPRelayInput.degenerate(
            rids=rids,
            bonus_tokens=torch.ones(len(rids), dtype=torch.int64),
            num_draft_tokens=6,
        ),
    )


class TestLastStageKeepsTheLengthsItReads(CustomTestCase):
    def _check(self, batch: _Batch, stage, block: _Block):
        # The block's stream allocates its next tensor, then the forward stream
        # runs the round's reads.
        reused = block.next_int32_pair([PREFILL_LENGTH, PREFILL_LENGTH])
        stage.forward_stream.synchronize()
        self.assertEqual(batch.seq_lens.tolist(), [n + 1 for n in LENGTHS])
        self.assertFalse(reused, "the lengths' memory went to another tensor")
        self.assertEqual(batch.seq_lens_cpu.tolist(), [n + 1 for n in LENGTHS])

    def test_whole_round(self):
        """A plain round, and a verify round when the round is not split."""
        block = _Block()
        batch = _batch(block)
        stage = _stage(batch, block)
        scheduler_pp_dspark._run_last_stage(
            stage, batch, batch.spec_info, True, pp_proxy_tensors=None
        )
        self._check(batch, stage, block)

    def test_split_round(self):
        """SGLANG_PP_DSPARK_SPLIT_ROUND: the lengths go when the second half ends."""
        block = _Block()
        batch = _batch(block)
        stage = _stage(batch, block)
        pending = scheduler_pp_dspark.begin_last_stage_round(
            stage, batch, pp_proxy_tensors=None
        )
        scheduler_pp_dspark.finish_last_stage_round(stage, pending)
        del pending
        self._check(batch, stage, block)

    def test_the_crash_value(self):
        """The allocator of the test, without the record: the first new length is
        the start offset the crashed stage read."""
        block = _Block()
        batch = _batch(block)
        stream = _Stream()
        last = _LastStage(block, stream)
        new = last._new_lengths(len(LENGTHS), 1)
        batch.seq_lens = new
        self.assertTrue(block.next_int32_pair([PREFILL_LENGTH, PREFILL_LENGTH]))
        stream.synchronize()
        self.assertEqual(new.tolist(), [WILD] + [n + 1 for n in LENGTHS[1:]])
        self.assertEqual(WILD, 1335734829368)


if __name__ == "__main__":
    unittest.main()
