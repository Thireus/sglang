import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    select_candidate_block_ids,
    topk_among_blocks,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.srt.layers.attention.dsv4 import v41_indexer
from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Indexer
from sglang.srt.layers.attention.dsv4.v41_indexer import scoring
from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import (
    BlockIds,
    DenseBlocksBackend,
)
from sglang.srt.layers.attention.dsv4.v41_indexer.types import get_tail_row_indices
from sglang.srt.layers.deep_gemm_wrapper import configurer
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


def id_sets(blocks: torch.Tensor) -> list:
    return [set(row.tolist()) - {-1} for row in blocks]


def masked_topk(scores, lens, blocks, k, block_size):
    """The reference: -inf outside the chosen blocks and past each row's length,
    then a plain top-k; -1 where fewer than k candidates are finite."""
    rows, width = scores.shape
    keep = torch.zeros(rows, width, dtype=torch.bool)
    for r in range(rows):
        for b in blocks[r].tolist():
            if b >= 0:
                keep[r, b * block_size : (b + 1) * block_size] = True
    keep &= torch.arange(width)[None, :] < lens[:, None]
    masked = scores.masked_fill(~keep, -torch.inf)
    top = masked.topk(min(k, width), dim=-1)
    return [
        {c for c, v in zip(ci.tolist(), vi.tolist()) if v > -torch.inf}
        for ci, vi in zip(top.indices, top.values)
    ]


class TestCandidateBlockIds(CustomTestCase):
    def test_underfilled_candidates_keep_every_block(self):
        for width in (0, 1, 7, 8, 9):
            with self.subTest(width=width):
                blocks = select_candidate_block_ids(
                    logits=torch.zeros((2, width)),
                    compress_lens=width,
                    topk_blocks=2048,
                    block_size=8,
                )
                expected = set(range((width + 7) // 8))
                self.assertEqual(id_sets(blocks), [expected, expected])


class TestTopkAmongBlocks(CustomTestCase):
    def test_matches_masked_topk(self):
        """Gathering the chosen blocks and taking the top-k picks the same
        positions as masking everything else to -inf, including causal cuts,
        -1 padded blocks and rows with fewer than k candidates."""
        g = torch.Generator().manual_seed(0)
        for rows, width, topk_blocks, k in (
            (7, 100, 3, 16),
            (5, 1000, 20, 64),
            (3, 13, 4, 32),
            (2, 8, 1, 4),
        ):
            with self.subTest(width=width, k=k):
                scores = torch.randn(rows, width, generator=g)
                lens = torch.randint(0, width + 1, (rows,), generator=g)
                visible = scores.masked_fill(
                    torch.arange(width)[None, :] >= lens[:, None], -torch.inf
                )
                blocks = select_candidate_block_ids(
                    visible, lens[:, None], topk_blocks=topk_blocks, block_size=8
                )
                picked = topk_among_blocks(scores, lens, blocks, k, block_size=8)
                self.assertEqual(tuple(picked.shape), (rows, k))
                self.assertEqual(
                    id_sets(picked), masked_topk(scores, lens, blocks, k, 8)
                )

    def test_no_candidate_selects_nothing(self):
        scores = torch.randn(2, 16)
        blocks = torch.full((2, 2), -1, dtype=torch.int32)
        picked = topk_among_blocks(scores, torch.tensor([16, 0]), blocks, 4, 8)
        self.assertTrue((picked == -1).all())


def candidate_roles(candidate_topk_blocks: int) -> dict:
    """(is_candidate_source, uses_candidates) of index layers 16, 20, 24 and 36."""
    config = SimpleNamespace(
        index_n_heads=2,
        index_head_dim=16,
        qk_rope_head_dim=8,
        index_topk=512,
        kv_source_layer_ids=[],
        candidate_source_layer_id=20,
        candidate_topk_blocks=candidate_topk_blocks,
        candidate_block_size=8,
        q_lora_rank=32,
        hidden_size=32,
        rms_norm_eps=1e-6,
    )
    roles = {}
    for layer_id in (16, 20, 24, 36):
        indexer = DeepseekV41Indexer(config, layer_id, 32, None, prefix="")
        roles[layer_id] = (indexer.is_candidate_source, indexer.uses_candidates)
    return roles


class TestCandidateRoles(CustomTestCase):
    def test_source_publishes_for_later_index_layers(self):
        """With candidate blocks, layer 20 publishes them and only the index layers
        after it consume them."""
        self.assertEqual(
            candidate_roles(2048),
            {
                16: (False, False),
                20: (True, False),
                24: (False, True),
                36: (False, True),
            },
        )

    def test_no_candidate_blocks_turn_the_scheme_off(self):
        """#49779: with candidate_topk_blocks 0, layer 20 stayed the candidate source
        and published no block, so every consumer row in layers 24+ selected nothing.
        Without candidate blocks every index layer takes the full top-k."""
        for topk_blocks in (0, -1):
            with self.subTest(candidate_topk_blocks=topk_blocks):
                self.assertEqual(
                    candidate_roles(topk_blocks),
                    dict.fromkeys((16, 20, 24, 36), (False, False)),
                )


class TestBlockIdsTail(CustomTestCase):
    def test_tail_keeps_each_requests_last_rows(self):
        blocks = torch.arange(16, dtype=torch.int32).view(8, 2)
        ids = BlockIds(blocks=blocks, rows_per_request=[5, 0, 3])
        tail = ids.tail([2, 0, 0])
        torch.testing.assert_close(tail.blocks, blocks[3:5])
        self.assertEqual(tail.rows_per_request, [2, 0, 0])
        self.assertEqual(
            get_tail_row_indices(
                full_rows_per_request=[5, 0, 3],
                tail_rows_per_request=[2, 0, 3],
                device="cpu",
            ).tolist(),
            [3, 4, 5, 6, 7],
        )


class TestCandidateIndexerGating(CustomTestCase):
    """SM12x has no DeepGEMM paged sparse MQA logits; backend init must give it
    the dense-blocks scheme, not fail, while SM100 without them still fails."""

    def _make_without_sparse_logits(self, **platform):
        with (
            patch.object(v41_indexer, "is_sm100", return_value=True),
            patch.object(v41_indexer, "_use_deep_gemm_prefill", return_value=True),
            patch.object(configurer, "DEEPGEMM_PAGED_SPARSE_MQA_LOGITS", False),
            override_platform(**platform),
        ):
            return v41_indexer.make_candidate_indexer(
                token_to_kv_pool=None,
                req_to_token=None,
                page_size=64,
                candidate_topk_blocks=4,
                candidate_block_size=8,
                # upstream #50651: the --dsa-topk-backend selections (sgl-kernel default)
                selector=v41_indexer.TopKSelector(DSATopKBackend.SGL_KERNEL),
            )

    def test_sm12x_takes_dense_blocks(self):
        prefill, decode = self._make_without_sparse_logits(is_sm120=True)
        self.assertIsInstance(decode, DenseBlocksBackend)
        self.assertIs(prefill, decode)

    def test_sm100_still_requires_sparse_logits(self):
        with self.assertRaisesRegex(RuntimeError, "paged sparse MQA logits"):
            self._make_without_sparse_logits(is_sm120=False)


class TestDecodeScoresPagedOnSm12x(CustomTestCase):
    """Decode scores take the Triton paged scorer on SM12x, as on Hopper; any
    other device keeps the per-position scorer."""

    def _decode_scores(self, **platform):
        calls = []

        # rows_per_request rides as a keyword since upstream's verify K reuse.
        def paged(
            q, weights, req, req_to_token, lens, table, pages, lmax, *rest, **kwargs
        ):
            calls.append("paged")
            self.paged_kwargs = kwargs
            return torch.zeros(req.shape[0], lmax)

        def per_position(q, weights, slots, lens, table, pages):
            calls.append("per_position")
            return torch.zeros(slots.shape)

        bs = 2
        indexer = SimpleNamespace(
            queries=lambda q_lora, freqs: torch.zeros(q_lora.shape[0], 4, 8),
            head_weights=lambda x: torch.zeros(x.shape[0], 4),
        )
        inputs = SimpleNamespace(
            compress_ratio=1,
            indexer=indexer,
            req_rows=torch.tensor([0, 1]),
            positions=torch.tensor([5, 9]),
            paged_metadata=SimpleNamespace(max_compressed_seq_len=16),
            q_lora=torch.zeros(bs, 8),
            freqs_cis=torch.zeros(32, 4),
            x=torch.zeros(bs, 8),
            layer_id=0,
            reset_outputs=lambda: None,
            is_verify=False,
        )
        pool = SimpleNamespace(
            get_index_k_with_scale_buffer=lambda layer_id: torch.zeros(
                4, 68 * 64, dtype=torch.uint8
            )
        )
        with (
            patch.object(scoring, "fp4_index_logits_paged", paged),
            patch.object(scoring, "fp4_index_logits_decode", per_position),
            patch.object(scoring, "plan_topk_v2", lambda lens: torch.zeros(1)),
            override_platform(**platform),
        ):
            d = scoring.decode_scores(
                inputs=inputs,
                token_to_kv_pool=pool,
                req_to_token=torch.arange(64).view(2, 32),
            )
        return calls, d

    def test_sm12x_scores_paged(self):
        calls, d = self._decode_scores(is_sm90=False, is_sm120=True)
        self.assertEqual(calls, ["paged"])
        self.assertIsInstance(d, scoring.PagedDecodeScores)
        self.assertIsNotNone(d.plan)

    def test_sm12x_passes_the_empty_tile_switch(self):
        # Off by default: the masked scorers keep the balanced kernel.
        switch = envs.SGLANG_OPT_DSV41_INDEXER_SKIP_EMPTY_TILES
        self._decode_scores(is_sm90=False, is_sm120=True)
        self.assertIs(self.paged_kwargs["skip_masked_tiles"], False)
        with switch.override(True):
            self._decode_scores(is_sm90=False, is_sm120=True)
        self.assertIs(self.paged_kwargs["skip_masked_tiles"], True)
        self.assertEqual(self.paged_kwargs["rows_per_request"], 1)

    def test_other_devices_score_per_position(self):
        calls, d = self._decode_scores(is_sm90=False, is_sm120=False)
        self.assertEqual(calls, ["per_position"])
        self.assertIsInstance(d, scoring.DecodeScores)


if __name__ == "__main__":
    unittest.main()
