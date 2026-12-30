# SPDX-License-Identifier: Apache-2.0
"""CPU checks of when the EAGLE draft worker binds the target's embedding and lm_head:
before the scheduler sizes the KV pool (so the draft's own copies are freed first), with
or without embedding replication, and only once."""

import ast
import inspect
import textwrap
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.environ import envs
from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _run(replicate: bool) -> list:
    """The order of the draft worker's calls from the end of ``__init__`` through
    ``alloc_memory_pool``."""
    calls = []
    worker = EAGLEWorkerV2.__new__(EAGLEWorkerV2)
    # alloc_memory_pool checks the draft pool's branch tail copy, a no-op at topk 1
    worker.draft_runner = MagicMock()
    worker.speculative_algorithm = None
    worker.topk = 1
    with (
        envs.SGLANG_ENABLE_EMBED_REPLICATION.override(replicate),
        patch(
            "sglang.srt.speculative.eagle_worker_v2.init_draft_token_map",
            lambda algorithm: calls.append("token_map"),
        ),
        patch(
            "sglang.srt.speculative.eagle_worker_v2.alloc_draft_runner_memory_pool",
            lambda runner, **_: calls.append("draft_pool"),
        ),
        patch.object(
            EAGLEWorkerV2, "init_lm_head", lambda self: calls.append("lm_head")
        ),
        patch.object(
            EAGLEWorkerV2, "_init_draft_probs_vocab_scatter", lambda self: None
        ),
        patch(
            "sglang.srt.speculative.eagle_worker_v2.get_spec",
            return_value=SimpleNamespace(speculative_use_rejection_sampling=False),
        ),
        patch(
            "sglang.srt.speculative.eagle_worker_v2.get_schedule",
            return_value=SimpleNamespace(page_size=1),
        ),
    ):
        worker.target_embed_and_head_shared = False
        worker._maybe_share_embed_before_pool_sizing()
        calls.append("target_pool")
        worker.alloc_memory_pool()
    return calls


class TestEagleDraftEmbedShare(CustomTestCase):
    def test_replicated_embedding_is_shared_before_the_pool_is_sized(self):
        self.assertEqual(
            _run(True), ["token_map", "lm_head", "target_pool", "draft_pool"]
        )

    def test_unreplicated_embedding_is_also_shared_before_the_pool_is_sized(self):
        self.assertEqual(
            _run(False), ["token_map", "lm_head", "target_pool", "draft_pool"]
        )

    def test_init_shares_once_after_the_draft_runner_exists(self):
        # The tests above call the early share directly, since running __init__ needs
        # a GPU and a model. This guards the call site: __init__ must still make the
        # call, once, after the draft model is built. Its exact position is free.
        tree = ast.parse(textwrap.dedent(inspect.getsource(EAGLEWorkerV2.__init__)))
        # the draft is built inside the branch of the stage that hosts it
        order = sorted(
            (n for n in ast.walk(tree) if isinstance(n, ast.stmt)),
            key=lambda n: n.lineno,
        )
        body = [ast.unparse(n) for n in order]
        share = [
            i
            for i, s in enumerate(body)
            if s == "self._maybe_share_embed_before_pool_sizing()"
        ]
        runner = [
            i
            for i, s in enumerate(body)
            if s.startswith("self.draft_runner = build_draft_model_runner(")
        ]
        self.assertEqual(len(share), 1, "__init__ must call the early share once")
        self.assertEqual(len(runner), 1, "__init__ must set self.draft_runner once")
        self.assertGreater(share[0], runner[0])


if __name__ == "__main__":
    unittest.main()
