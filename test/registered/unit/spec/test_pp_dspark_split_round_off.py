"""With SGLANG_PP_DSPARK_SPLIT_ROUND off, the program is the program before the split.

Given the tree the split was cut from (SGLANG_TEST_SPLIT_ROUND_BASE_TREE), the proof by
construction, as test_pp_dspark_flag_off.py gives it for the relay: fold the switch
being off through this tree's syntax, and what is left must be that tree's program,
file by file and statement for statement. Only the split's own names are folded; the
relay stays on. Imports are left out of the comparison: the split adds names for its
own code. A leftover names the file and the function.
"""

import ast
import os
import unittest
from pathlib import Path

from pp_dspark_accept_first_fold import fold_accept_first_off
from pp_dspark_forced_fold import fold_forced_text_off
from pp_round_trace_fold import fold_trace_off

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

SOURCES = (
    "environ.py",
    "managers/scheduler_pp_dspark.py",
    "managers/scheduler_pp_mixin.py",
    "speculative/dspark_components/dspark_pp_launch.py",
    "speculative/dspark_components/dspark_pp_round.py",
)
# What the split added. Off, none of it is reached: the attributes hold these values
# (no round is ever between its halves) and the loop's flag is False.
OFF_ATTRIBUTES = {
    "_pp_dspark_split_round": False,
    "_pp_dspark_pending_round": None,
    "_held_finished": None,
}
OFF_NAMES = {"round_begun": False}
NEW_FUNCTIONS = {
    "_pp_dspark_splits",
    "_pp_dspark_begin_round",
    "_pp_dspark_finish_round",
    "_pp_dspark_recv_outputs",
    "_pp_dspark_run_batch_begin",
    "_pp_dspark_run_batch_finish",
    "pp_dspark_round_splits",
    "_field_values",
    "begin_last_stage_round",
    "finish_last_stage_round",
    "run_batch_begin",
    "run_batch_finish",
    "begin_round",
    "finish_round",
    "split_round_refusal",
}
NEW_CLASSES = {"PendingRound", "PendingLastStageRound"}
# Module-level names of the new code, by file.
NEW_ASSIGNED = {
    "environ.py": {"SGLANG_PP_DSPARK_SPLIT_ROUND"},
    "managers/scheduler_pp_dspark.py": {"logger"},
}


class _SplitOff(ast.NodeTransformer):
    """Partial evaluation of the switch being off, and of nothing else."""

    def __init__(self, path):
        self.new_assigned = NEW_ASSIGNED.get(path, set())

    # -- values --------------------------------------------------------------
    def visit_Attribute(self, node):
        node = self.generic_visit(node)
        if (
            isinstance(node.value, ast.Name)
            and node.value.id == "self"
            and node.attr in OFF_ATTRIBUTES
            and isinstance(node.ctx, ast.Load)
        ):
            return ast.Constant(OFF_ATTRIBUTES[node.attr])
        return node

    def visit_Name(self, node):
        if node.id in OFF_NAMES and isinstance(node.ctx, ast.Load):
            return ast.Constant(OFF_NAMES[node.id])
        return node

    def visit_Call(self, node):
        node = self.generic_visit(node)
        if ast.unparse(node.func) == "envs.SGLANG_PP_DSPARK_SPLIT_ROUND.get":
            return ast.Constant(False)
        return node

    def visit_BoolOp(self, node):
        node = self.generic_visit(node)
        values = []
        is_and = isinstance(node.op, ast.And)
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, bool):
                if v.value is (not is_and):
                    return ast.Constant(not is_and)
                continue
            values.append(v)
        if not values:
            return ast.Constant(is_and)
        if len(values) == 1:
            return values[0]
        node.values = values
        return node

    def visit_UnaryOp(self, node):
        node = self.generic_visit(node)
        if isinstance(node.op, ast.Not) and isinstance(node.operand, ast.Constant):
            return ast.Constant(not node.operand.value)
        return node

    def visit_Compare(self, node):
        node = self.generic_visit(node)
        if len(node.ops) == 1 and isinstance(node.left, ast.Constant):
            right = node.comparators[0]
            if isinstance(right, ast.Constant):
                if isinstance(node.ops[0], ast.IsNot):
                    return ast.Constant(node.left.value is not right.value)
                if isinstance(node.ops[0], ast.Is):
                    return ast.Constant(node.left.value is right.value)
        return node

    # -- statements ----------------------------------------------------------
    def visit_If(self, node):
        node = self.generic_visit(node)
        if isinstance(node.test, ast.Constant):
            return (node.body if node.test.value else node.orelse) or None
        if not node.body:
            node.body = [ast.Pass()]
        return node

    def visit_Assign(self, node):
        target = ast.unparse(node.targets[0])
        if target in OFF_NAMES or target in self.new_assigned:
            return None
        if target.startswith("self.") and target[5:] in OFF_ATTRIBUTES:
            return None
        return self.generic_visit(node)

    def visit_AnnAssign(self, node):
        if ast.unparse(node.target) in OFF_ATTRIBUTES:
            return None
        return self.generic_visit(node)

    def visit_Import(self, node):
        return None

    def visit_ImportFrom(self, node):
        return None

    def visit_FunctionDef(self, node):
        if node.name in NEW_FUNCTIONS:
            return None
        return self.generic_visit(node)

    def visit_ClassDef(self, node):
        if node.name in NEW_CLASSES:
            return None
        return self.generic_visit(node)


def _folded(source, path):
    # SGLANG_PP_ROUND_TRACE, SGLANG_PP_DSPARK_ACCEPT_FIRST and
    # SGLANG_PP_DSPARK_FORCED_TEXT came after the split: off first
    # (pp_round_trace_fold.py, pp_dspark_accept_first_fold.py,
    # pp_dspark_forced_fold.py).
    tree = fold_forced_text_off(ast.parse(source))
    tree = fold_trace_off(fold_accept_first_off(tree))
    return _SplitOff(path).visit(tree)


def _first_difference(base, patched):
    """The functions and classes whose syntax differs."""

    def defs(tree):
        return {
            n.name: n
            for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.ClassDef))
        }

    base_defs, patched_defs = defs(base), defs(patched)
    out = sorted(set(base_defs) ^ set(patched_defs))
    for name in sorted(set(base_defs) & set(patched_defs)):
        if isinstance(base_defs[name], ast.FunctionDef) and ast.dump(
            base_defs[name]
        ) != ast.dump(patched_defs[name]):
            out.append(name)
    return out


class TestTheFold(CustomTestCase):
    def test_the_loop_folds_to_the_loop_before(self):
        """The fold on the loop's own three branch points."""
        before = """
def loop(self):
    next_mb_id = 1
    self.ingest()
    cur_batch = self.mbs[0]
    if cur_batch:
        proxy = self.recv()
    self.commit()
    if cur_batch:
        result = self.launch(cur_batch)
    if not exchange_first:
        outputs = self.exchange()
"""
        after = """
def loop(self):
    next_mb_id = 1
    if self._pp_dspark_pending_round is not None:
        self._pp_dspark_finish_round(only_if_done=True)
    self.ingest()
    cur_batch = self.mbs[0]
    if self._pp_dspark_pending_round is not None:
        self._pp_dspark_finish_round()
    if cur_batch:
        proxy = self.recv()
    self.commit()
    round_begun = self._pp_dspark_split_round and self._pp_dspark_splits(cur_batch)
    if round_begun:
        self._pp_dspark_begin_round(0, cur_batch, proxy)
        outputs = self._pp_dspark_recv_outputs(0, 1)
    elif cur_batch:
        result = self.launch(cur_batch)
    if not exchange_first and not round_begun:
        outputs = self.exchange()
"""
        self.assertEqual(
            ast.dump(_folded(after, "x.py")), ast.dump(_folded(before, "x.py"))
        )
        # A change that is not the split's is not folded away.
        other = after.replace("self.commit()", "self.commit(); self.extra()")
        self.assertNotEqual(
            ast.dump(_folded(other, "x.py")), ast.dump(_folded(before, "x.py"))
        )
        self.assertEqual(
            _first_difference(_folded(before, "x.py"), _folded(other, "x.py")),
            ["loop"],
        )


@unittest.skipUnless(
    os.environ.get("SGLANG_TEST_SPLIT_ROUND_BASE_TREE"),
    "needs SGLANG_TEST_SPLIT_ROUND_BASE_TREE, the tree the split was cut from",
)
class TestSwitchOffIsTheBaseProgram(CustomTestCase):
    def test_every_source_file_folds_to_the_base(self):
        base_root = (
            Path(os.environ["SGLANG_TEST_SPLIT_ROUND_BASE_TREE"]) / "python/sglang/srt"
        )
        here = Path(__file__).resolve().parents[4] / "python/sglang/srt"
        for rel in SOURCES:
            with self.subTest(file=rel):
                base = _folded((base_root / rel).read_text(), rel)
                patched = _folded((here / rel).read_text(), rel)
                self.assertEqual(
                    ast.dump(base),
                    ast.dump(patched),
                    f"{rel}: differs in {_first_difference(base, patched)}",
                )

    def test_the_fold_removes_something(self):
        """The patched files do differ from the base before the fold."""
        base_root = (
            Path(os.environ["SGLANG_TEST_SPLIT_ROUND_BASE_TREE"]) / "python/sglang/srt"
        )
        here = Path(__file__).resolve().parents[4] / "python/sglang/srt"
        for rel in SOURCES:
            with self.subTest(file=rel):
                self.assertNotEqual(
                    ast.dump(ast.parse((base_root / rel).read_text())),
                    ast.dump(ast.parse((here / rel).read_text())),
                )


if __name__ == "__main__":
    unittest.main()
