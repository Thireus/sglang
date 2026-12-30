"""SGLANG_PP_DSPARK_FORCED_TEXT folded off, for the proofs by construction.

The switch is reached through one value, the last stage's ``forced``, which is None
with the switch unset, and through the launch check's own read of it. Folding those
through a file's syntax must leave the program without the switch.
test_pp_dspark_forced_text.py compares the result with the tree the switch was cut
from; the folds of the older switches apply this one first.
"""

import ast

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(
    est_time=0, suite="base-a-test-cpu", disabled="PP DSpark forced-text test helpers"
)

OFF = ("self.forced", "self.pp_last_stage.forced")
SETTING = "SGLANG_PP_DSPARK_FORCED_TEXT"


class ForcedTextOff(ast.NodeTransformer):
    """Partial evaluation of the switch being unset, and of nothing else."""

    def _is_off(self, test) -> bool:
        if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
            return any(self._is_off(value) for value in test.values)
        return ast.unparse(test) in (
            *(f"{name} is not None" for name in OFF),
            f"envs.{SETTING}.get()",
        )

    def visit_If(self, node):
        if self._is_off(node.test):
            assert not node.orelse, "an else of the switch is not folded"
            return None
        return self.generic_visit(node)

    def visit_Assign(self, node):
        if ast.unparse(node.targets[0]) in ("forced", SETTING):
            return None
        return node


def fold_forced_text_off(tree: ast.AST) -> ast.AST:
    return ForcedTextOff().visit(tree)
