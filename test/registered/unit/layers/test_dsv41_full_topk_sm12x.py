import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention import deepseek_v4_backend
from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.srt.layers.attention.dsv4 import v41_indexer
from sglang.srt.layers.attention.dsv4.metadata import (
    PagedIndexerMetadata,
    sm120_needs_deep_gemm_schedule,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _arch(major):
    return SimpleNamespace(
        is_sm=lambda m, minor=None: m == major,
        is_sm_at_least=lambda m, minor=0: major >= m,
    )


class TestFullTopKRouting(CustomTestCase):
    """The ratio-1/2 index layers' full top-k: DeepGEMM's FP4 paged logits decode on
    SM100 only (patch 017), while prefill keeps DeepGEMM's flattened-K logits on
    SM100 and SM12x alike (upstream's is_sm100_or_newer)."""

    def _make(self, major):
        v41_indexer.is_sm100_or_newer.cache_clear()
        v41_indexer._use_deep_gemm_prefill.cache_clear()
        try:
            with (
                patch.object(v41_indexer, "current_arch", return_value=_arch(major)),
                patch.object(v41_indexer, "is_sm100", return_value=major == 10),
                patch.object(v41_indexer, "has_dense_fp4_indexer", return_value=True),
            ):
                return v41_indexer.make_full_topk_indexer(
                    token_to_kv_pool=None,
                    req_to_token=None,
                    index_heads=64,
                    index_topk=512,
                    # upstream #50651: the --dsa-topk-backend selections (sgl-kernel default)
                    selector=v41_indexer.TopKSelector(DSATopKBackend.SGL_KERNEL),
                )
        finally:
            v41_indexer.is_sm100_or_newer.cache_clear()
            v41_indexer._use_deep_gemm_prefill.cache_clear()

    def test_sm12x_decodes_without_deep_gemm(self):
        indexer = self._make(12)
        self.assertFalse(indexer.use_deep_gemm_decode)
        # Prefill keeps DeepGEMM's flattened-K logits, which SM12x has.
        self.assertTrue(indexer.use_deep_gemm_prefill)

    def test_sm100_keeps_deep_gemm(self):
        indexer = self._make(10)
        self.assertTrue(indexer.use_deep_gemm_decode)
        self.assertTrue(indexer.use_deep_gemm_prefill)

    def test_hopper_takes_torch_both_ways(self):
        indexer = self._make(9)
        self.assertFalse(indexer.use_deep_gemm_decode)
        self.assertFalse(indexer.use_deep_gemm_prefill)

    def test_sm12x_topk_decode_takes_torch_path(self):
        indexer = self._make(12)
        with (
            patch.object(indexer, "_torch_decode") as torch_decode,
            patch.object(indexer, "_deep_gemm_decode") as deep_gemm_decode,
        ):
            indexer.topk_decode(object())
        torch_decode.assert_called_once()
        deep_gemm_decode.assert_not_called()


class TestSm12xPagedSchedule(CustomTestCase):
    """SM12x paged indexer metadata carries DeepGEMM's schedule only for a reader:
    the fp4 indexer, or a ratio-1/2 full top-k that decodes with DeepGEMM. The
    Triton paged decode reads none, so none is built into its graphs."""

    def test_condition(self):
        cases = [
            # ratio, sm120, fp4 indexer, DeepGEMM decode, forced
            (1, True, False, False, False),
            (2, True, False, False, False),
            (4, True, False, False, False),
            (1, True, False, True, True),
            (2, True, False, True, True),
            (4, True, False, True, False),
            (1, True, True, False, True),
            (2, True, True, False, True),
            (4, True, True, False, True),
            (1, False, True, True, False),
            (2, False, False, True, False),
            (4, False, True, False, False),
        ]
        for ratio, sm120, fp4, deep_gemm_decode, forced in cases:
            with self.subTest(ratio=ratio, sm120=sm120, fp4=fp4, dg=deep_gemm_decode):
                self.assertEqual(
                    sm120_needs_deep_gemm_schedule(
                        compress_ratio=ratio,
                        is_sm120=sm120,
                        fp4_indexer=fp4,
                        deep_gemm_decode=deep_gemm_decode,
                    ),
                    forced,
                )

    def _forced(self, *, ratio, sm120=True, fp4=False, deep_gemm_decode=False):
        lens = torch.ones(6, dtype=torch.int32)
        backend = SimpleNamespace(
            page_size=256,
            token_to_kv_pool=SimpleNamespace(get_index_k_page_size=lambda ratio: 64),
            dsa_topk_backend=SimpleNamespace(should_use_topk_v2=lambda: False),
            low_ratio_topk_backend=SimpleNamespace(should_use_topk_v2=lambda: False),
            enable_deepseek_v4_fp4_indexer=fp4,
            full_topk_indexer=SimpleNamespace(use_deep_gemm_decode=deep_gemm_decode),
        )
        core = SimpleNamespace(
            page_table=torch.zeros((6, 2), dtype=torch.int32),
            c4_topk_lengths_raw=lens,
            c1_topk_lengths_clamp1=lens,
            c2_topk_lengths_clamp1=lens,
        )
        with (
            patch.object(
                deepseek_v4_backend,
                "get_platform",
                return_value=SimpleNamespace(is_sm120=sm120),
            ),
            patch.object(
                deepseek_v4_backend, "deep_gemm_paged_varlen", return_value=False
            ),
            patch.object(deepseek_v4_backend, "PagedIndexerMetadata") as built,
        ):
            DeepseekV4AttnBackend.init_forward_metadata_indexer(
                backend, core, compress_ratio=ratio, rows_per_request=6
            )
        kwargs = built.call_args.kwargs
        self.assertEqual(kwargs["compress_ratio"], ratio)
        self.assertEqual(kwargs["rows_per_request"], 6)
        return kwargs["force_deep_gemm_metadata"]

    def test_sm12x_triton_decode_builds_no_schedule(self):
        for ratio in (1, 2, 4):
            with self.subTest(ratio=ratio):
                self.assertFalse(self._forced(ratio=ratio))

    def test_schedule_stays_for_its_readers(self):
        # A DeepGEMM decode of the ratio-1/2 full top-k reads it; ratio 4 has its flag.
        self.assertTrue(self._forced(ratio=1, deep_gemm_decode=True))
        self.assertTrue(self._forced(ratio=2, deep_gemm_decode=True))
        self.assertFalse(self._forced(ratio=4, deep_gemm_decode=True))
        for ratio in (1, 2, 4):
            with self.subTest(ratio=ratio):
                self.assertTrue(self._forced(ratio=ratio, fp4=True))
                self.assertFalse(
                    self._forced(
                        ratio=ratio, sm120=False, fp4=True, deep_gemm_decode=True
                    )
                )

    def test_unforced_metadata_keeps_what_the_triton_decode_reads(self):
        # decode_scores reads the page table's width and the rows of a request.
        table = torch.arange(24, dtype=torch.int32).view(6, 4)
        lens = torch.tensor([65, 66, 66, 67, 67, 68], dtype=torch.int32)
        with envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.override(True):
            metadata = PagedIndexerMetadata(
                page_size=256,
                compressed_page_size=64,
                page_table=table,
                compressed_seq_lens=lens,
                use_topk_v2=False,
                force_deep_gemm_metadata=False,
                compress_ratio=2,
                rows_per_request=6,
            )
        self.assertIsNone(metadata.deep_gemm_metadata)
        self.assertIsNone(metadata.deep_gemm_indices)
        self.assertIsNone(metadata.rows_per_chunk)
        self.assertIs(metadata.page_table, table)
        self.assertIs(metadata.compressed_seq_lens, lens)
        self.assertEqual(metadata.max_compressed_seq_len, 4 * 64)
        self.assertEqual(metadata.rows_per_request, 6)


if __name__ == "__main__":
    unittest.main()
