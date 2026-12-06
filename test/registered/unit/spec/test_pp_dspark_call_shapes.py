"""The pipeline's DSpark round calls upstream's objects through attributes
(``worker.model_runner.ngram_embedding_manager.update_after_verify(...)``), which no
import check sees, and the toy ring answers them with stubs. A keyword upstream
renames then passes every toy test and raises on the first verify round of a real
launch (``update_after_verify(commit_lens=)`` after upstream's rename to
``accept_lens``).

Here every such call in the round's sources is bound to the real method's signature,
and every stub of the toy ring is held to the real method's parameters.
"""

import ast
import inspect
import unittest

import pp_dspark_toy_ring as toy_ring

from sglang.srt.managers import scheduler_pp_dspark
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.model_executor.model_runner_components.ngram_embedding_manager import (
    NgramEmbeddingManager,
)
from sglang.srt.sampling.sampling_pipeline import SamplingPipeline, VerifyStep
from sglang.srt.speculative.dspark_components import dspark_pp_round
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockProposer
from sglang.srt.speculative.dspark_components.dspark_kv_inject import (
    TargetHiddenKvInjector,
)
from sglang.srt.speculative.dspark_components.dspark_verify import TargetVerifyExecutor
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# The method each attribute call of the round's sources lands on in a real launch.
CALLEES = {
    "update_after_verify": NgramEmbeddingManager,
    "run_non_compact": TargetVerifyExecutor,
    "accept_and_finalize": TargetVerifyExecutor,
    "commit_hidden": TargetVerifyExecutor,
    "begin_simulated_step": TargetVerifyExecutor,
    "inject_target_hidden": TargetHiddenKvInjector,
    "ids_for": TargetHiddenKvInjector,
    "propose": DraftBlockProposer,
    "bind_verify": SamplingPipeline,
    "adjust": VerifyStep,
    "commit": VerifyStep,
    "forward_batch_generation": TpModelWorker,
}

# The toy ring's stubs and the methods they stand for.
STUBS = [
    (toy_ring.ToyEngram, "update_after_verify", NgramEmbeddingManager),
    (toy_ring.ToyInjector, "inject_target_hidden", TargetHiddenKvInjector),
    (toy_ring.ToyInjector, "ids_for", TargetHiddenKvInjector),
    (toy_ring.ToyProposer, "propose", DraftBlockProposer),
    (toy_ring.ToyTargetWorker, "forward_batch_generation", TpModelWorker),
    (toy_ring.ToyRunnerIds, "plan_uniform_extend", RunnerIds),
]


def _attribute_calls(module):
    tree = ast.parse(inspect.getsource(module))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in CALLEES:
                yield node


def _named_params(func):
    return {
        name
        for name, p in inspect.signature(func).parameters.items()
        if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD) and name != "self"
    }


class TestPPDsparkCallShapes(CustomTestCase):
    def test_round_calls_bind_to_the_real_signatures(self):
        seen = set()
        for module in (dspark_pp_round, scheduler_pp_dspark):
            for call in _attribute_calls(module):
                name = call.func.attr
                method = getattr(CALLEES[name], name)
                keywords = {k.arg: None for k in call.keywords if k.arg}
                args = [None] * (1 + len(call.args))  # self first
                with self.subTest(module=module.__name__, line=call.lineno, call=name):
                    try:
                        inspect.signature(method).bind(*args, **keywords)
                    except TypeError as e:
                        self.fail(
                            f"{module.__name__}:{call.lineno} {name}(): {e}; "
                            f"{CALLEES[name].__name__}.{name}"
                            f"{inspect.signature(method)}"
                        )
                seen.add(name)
        # Each of them is called: a rename in the round must come here too.
        self.assertEqual(seen, set(CALLEES))

    def test_toy_stubs_take_no_keyword_the_real_methods_refuse(self):
        for stub_cls, name, real_cls in STUBS:
            with self.subTest(stub=f"{stub_cls.__name__}.{name}"):
                extra = _named_params(getattr(stub_cls, name)) - _named_params(
                    getattr(real_cls, name)
                )
                self.assertEqual(
                    extra,
                    set(),
                    f"{stub_cls.__name__}.{name} accepts {sorted(extra)}, which "
                    f"{real_cls.__name__}.{name} does not",
                )


if __name__ == "__main__":
    unittest.main()
