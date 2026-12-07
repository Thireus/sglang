"""SGLANG_PP_ROUND_TRACE folded off, for the proofs by construction.

The trace is reached through one value, which is None with the switch unset: the
loop's ``self._pp_round_trace``, the last stage's ``self.trace`` and the local name
``trace`` that holds either. Folding that None through a file's syntax must leave
the program without the trace. test_pp_round_trace.py compares the result with the
tree the trace was cut from; the folds of the older switches
(test_pp_dspark_flag_off.py, test_pp_dspark_split_round_off.py) apply this one first.
"""

import ast

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0, suite="base-a-test-cpu", disabled="PP trace test helpers")

OFF_ATTRIBUTES = {"_pp_round_trace", "trace"}
OFF_NAMES = {"trace"}
# Names only the trace's own statements assign.
TRACE_NAMES = {"trace", "device_start", "last_stage"}
NEW_FUNCTIONS = {"_pp_trace_launch_kind"}
NEW_SETTINGS = ("SGLANG_PP_ROUND_TRACE",)
NEW_MODULE = "pp_round_trace"


class TraceOff(ast.NodeTransformer):
    """Partial evaluation of the trace being None, and of nothing else."""

    def visit_Attribute(self, node):
        node = self.generic_visit(node)
        if (
            isinstance(node.value, ast.Name)
            and node.value.id == "self"
            and node.attr in OFF_ATTRIBUTES
            and isinstance(node.ctx, ast.Load)
        ):
            return ast.Constant(None)
        return node

    def visit_Name(self, node):
        if node.id in OFF_NAMES and isinstance(node.ctx, ast.Load):
            return ast.Constant(None)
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

    def visit_BoolOp(self, node):
        node = self.generic_visit(node)
        is_and = isinstance(node.op, ast.And)
        values = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, bool):
                if value.value is (not is_and):
                    return ast.Constant(not is_and)
                continue
            values.append(value)
        if not values:
            return ast.Constant(is_and)
        if len(values) == 1:
            return values[0]
        node.values = values
        return node

    def visit_Call(self, node):
        node = self.generic_visit(node)
        if ast.unparse(node.func) == "envs.SGLANG_PP_ROUND_TRACE.get":
            return ast.Constant(None)
        return node

    def visit_If(self, node):
        node = self.generic_visit(node)
        if isinstance(node.test, ast.Constant) and node.test.value in (
            None,
            True,
            False,
        ):
            return (node.body if node.test.value else node.orelse) or None
        if not node.body:
            node.body = [ast.Pass()]
        return node

    def visit_Assign(self, node):
        target = ast.unparse(node.targets[0])
        if target in TRACE_NAMES or target.startswith(NEW_SETTINGS):
            return None
        if target.startswith("self.") and target[5:] in OFF_ATTRIBUTES:
            return None
        return self.generic_visit(node)

    def visit_AnnAssign(self, node):
        if ast.unparse(node.target) in OFF_ATTRIBUTES:
            return None
        return self.generic_visit(node)

    def visit_ImportFrom(self, node):
        if node.module and NEW_MODULE in node.module:
            return None
        return node

    def visit_FunctionDef(self, node):
        if node.name in NEW_FUNCTIONS:
            return None
        return self.generic_visit(node)


def fold_trace_off(tree: ast.AST) -> ast.AST:
    return TraceOff().visit(tree)
