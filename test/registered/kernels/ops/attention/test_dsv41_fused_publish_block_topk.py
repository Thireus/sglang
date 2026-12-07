"""The candidate source's block top-k in prefill through the fused kernels.

SGLANG_OPT_DSV41_FUSED_PUBLISH_BLOCK_TOPK sends a long request's rows on SM12x
through amax8_varlen + top-k v2 (index-ordered ties) instead of masked_fill +
torch.topk. The published block ids must be those of select_candidate_block_ids:
the same blocks in the same order by maximum, torch.topk's choice among equal
maxima at the last place included, so that a consumer selects what it selected.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.srt.layers.attention.dsv4.v41_indexer import (
    TopKSelector,
    dense_blocks,
    scoring,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

SWITCH = envs.SGLANG_OPT_DSV41_FUSED_PUBLISH_BLOCK_TOPK
# sgl-kernel's selections, the default --dsa-topk-backend (no device buffer)
SELECTOR = TopKSelector(DSATopKBackend.SGL_KERNEL)
TOPK, TOPK_BLOCKS, BLOCK = 512, 2048, 8


def _is_sm12x() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12


class TestFusedPublishBlockTopkGate(CustomTestCase):
    def _backend(
        self, *, sm120=True, topk_blocks=TOPK_BLOCKS, block=BLOCK, sgl=True, **flags
    ):
        platform = SimpleNamespace(is_sm120=sm120)
        selector = SimpleNamespace(backend=SimpleNamespace(is_sgl_kernel=lambda: sgl))
        with patch.object(dense_blocks, "get_platform", lambda: platform):
            return dense_blocks.DenseBlocksBackend(
                token_to_kv_pool=Mock(),
                req_to_token=torch.zeros(1, dtype=torch.int32),
                candidate_topk_blocks=topk_blocks,
                candidate_block_size=block,
                use_deep_gemm_publish=True,
                use_deep_gemm_consume=True,
                selector=selector,
                **flags,
            )

    def test_off_by_default(self):
        self.assertFalse(SWITCH.is_set())
        self.assertFalse(self._backend().use_fused_publish_block_topk)

    def test_on_takes_the_sm12x_dense_publisher_only(self):
        with SWITCH.override(True):
            self.assertTrue(self._backend().use_fused_publish_block_topk)
            self.assertFalse(self._backend(sm120=False).use_fused_publish_block_topk)
            # FlashInfer's selections keep their own top-k (--dsa-topk-backend)
            self.assertFalse(self._backend(sgl=False).use_fused_publish_block_topk)
            self.assertFalse(
                self._backend(
                    use_sm90_deep_gemm_consume=True
                ).use_fused_publish_block_topk
            )
            # top-k v2 selects at most 2048 keys; the block maximum is of 8
            self.assertFalse(
                self._backend(topk_blocks=4096).use_fused_publish_block_topk
            )
            self.assertFalse(self._backend(block=16).use_fused_publish_block_topk)


def _data(requests):
    """Requests of (rows, visible positions at the newest row), ratio 1."""
    rows = sum(n for n, _ in requests)
    lens, starts, start = [], [], 0
    for n, lc in requests:
        lens.append(torch.arange(lc - n + 1, lc + 1, dtype=torch.int32))
        starts.extend([start] * n)
        start += lc
    return scoring.DeepGEMMPrefillData(
        k_slots=torch.arange(start, device="cuda"),
        request_starts=torch.tensor(starts, dtype=torch.int32, device="cuda"),
        lens_per_request=[lc for _, lc in requests],
        rows_per_request=[n for n, _ in requests],
        compress_lens=torch.cat(lens).cuda(),
        q_fp4=torch.empty((rows, 1, 1), dtype=torch.int8, device="cuda"),
        q_sf=torch.empty((rows, 1), dtype=torch.int32, device="cuda"),
        weights=torch.empty((rows, 1), device="cuda"),
    )


def _tile(data, seed, grid=0):
    """One fp32 score tile of the whole chunk, garbage past each row's length."""
    width = -(-max(data.lens_per_request) // 64) * 64
    g = torch.Generator(device="cuda").manual_seed(seed)
    tile = torch.randn((data.num_rows, width), generator=g, device="cuda")
    if grid:
        # scores on a grid: many blocks share a maximum
        tile.mul_(grid).round_().div_(grid)
    return tile


def _one_tile(tile):
    def score_tiles(data, kv):
        yield slice(0, data.num_rows), tile.clone()

    return score_tiles


def _publish(data, tile, fused):
    with patch.object(dense_blocks, "score_tiles", _one_tile(tile)):
        _, blocks = dense_blocks._publish_prefill_blocks(
            data=data,
            kv=None,
            topk=TOPK,
            topk_blocks=TOPK_BLOCKS,
            block_size=BLOCK,
            selector=SELECTOR,
            fused_block_topk=fused,
        )
    return blocks


def _consume(data, tile, blocks):
    with patch.object(dense_blocks, "score_tiles", _one_tile(tile)):
        return dense_blocks._consume_prefill_blocks(
            data=data,
            kv=None,
            topk=TOPK,
            blocks=blocks,
            block_size=BLOCK,
            topk_op=SELECTOR.dense,
        )


def _maxima_of(data, tile, blocks):
    """The block maximum of every published id, the newest block +inf, -inf at -1."""
    lens = data.compress_lens
    width = tile.shape[1]
    scores = tile.masked_fill(
        torch.arange(width, device="cuda")[None, :] >= lens[:, None], -torch.inf
    )
    maxima = scores.unflatten(-1, (-1, BLOCK)).amax(-1)
    maxima.scatter_(1, ((lens - 1) // BLOCK).long()[:, None], torch.inf)
    picked = maxima.gather(1, blocks.clamp_min(0).long())
    return picked.masked_fill(blocks < 0, -torch.inf)


def _as_sets(blocks):
    return blocks.masked_fill(blocks < 0, torch.iinfo(torch.int32).max).sort(-1).values


@unittest.skipIf(not _is_sm12x(), "the fused publisher block top-k is SM12x's")
class TestFusedPublishBlockTopk(CustomTestCase):
    def _check_same_blocks(self, data, tile, rows=slice(None)):
        """``rows``: the rows the fused kernels take."""
        with patch.object(
            dense_blocks,
            "_fused_request_block_ids",
            wraps=dense_blocks._fused_request_block_ids,
        ) as fused_calls:
            fused = _publish(data, tile, fused=True)
        plain = _publish(data, tile, fused=False)
        self.assertEqual(fused.shape, plain.shape)
        # the same blocks, torch.topk's choice among equal maxima included
        self.assertTrue(torch.equal(_as_sets(fused), _as_sets(plain)))
        # in the same order by maximum
        fused_maxima = _maxima_of(data, tile, fused)
        self.assertTrue(torch.equal(fused_maxima, _maxima_of(data, tile, plain)))
        fused_maxima = fused_maxima[rows]
        # the smaller id first among equal maxima
        equal = (fused_maxima[:, :-1] == fused_maxima[:, 1:]) & (
            fused[rows][:, 1:] >= 0
        )
        self.assertTrue((fused[rows][:, :-1] < fused[rows][:, 1:])[equal].all())
        return fused, plain, fused_calls.call_count

    def test_long_request_publishes_the_same_blocks(self):
        data = _data([(1024, 65536)])
        tile = _tile(data, seed=20)
        fused, plain, calls = self._check_same_blocks(data, tile)
        self.assertEqual(calls, 1)
        # a consumer selects what it selected
        scores = _tile(data, seed=21)
        self.assertTrue(
            torch.equal(_consume(data, scores, fused), _consume(data, scores, plain))
        )

    def test_equal_maxima_keep_torch_topk_choice(self):
        data = _data([(256, 262144)])
        for grid in (4, 64, 4096):
            tile = _tile(data, seed=grid, grid=grid)
            _, _, calls = self._check_same_blocks(data, tile)
            self.assertEqual(calls, 1)

    def test_same_blocks_on_every_launch(self):
        data = _data([(256, 262144)])
        tile = _tile(data, seed=7, grid=64)
        first = _publish(data, tile, fused=True)
        for _ in range(2):
            self.assertTrue(torch.equal(_publish(data, tile, fused=True), first))

    def test_short_rows_keep_the_torch_order(self):
        # a new request (its first rows see at most index_topk positions, where a
        # consumer keeps the candidate order) next to a long append in one tile
        data = _data([(600, 600), (512, 131072)])
        tile = _tile(data, seed=22)
        fused, plain, calls = self._check_same_blocks(data, tile, slice(600, None))
        self.assertEqual(calls, 1)
        self.assertTrue(torch.equal(fused[:600], plain[:600]))
        scores = _tile(data, seed=23)
        self.assertTrue(
            torch.equal(_consume(data, scores, fused), _consume(data, scores, plain))
        )

    def test_small_and_early_requests_stay_on_torch(self):
        for requests in ([(256, 16384)], [(2048, 2048)], [(1024, 1400)]):
            data = _data(requests)
            tile = _tile(data, seed=len(requests[0]) + requests[0][1])
            with patch.object(dense_blocks, "_fused_request_block_ids") as fused_calls:
                fused = _publish(data, tile, fused=True)
            self.assertEqual(fused_calls.call_count, 0, requests)
            self.assertTrue(
                torch.equal(fused, _publish(data, tile, fused=False)), requests
            )

    def test_prewarm_builds_the_kernels(self):
        dense_blocks._prewarm_fused_block_topk(torch.device("cuda"))


if __name__ == "__main__":
    unittest.main()
