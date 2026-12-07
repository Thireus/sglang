"""SGLANG_PP_DSPARK_ACCEPT_FIRST folded off, for the proofs by construction.

Off, the loop's flag is False, no round's accept is ahead of its chain, and nothing
gives a round an ``on_accept``. Folding those values through a file's syntax must
leave the program without the switch. test_pp_dspark_accept_first.py compares the
result with the tree the switch was cut from; the folds of the older switches apply
this one first.
"""

import ast

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(
    est_time=0, suite="base-a-test-cpu", disabled="PP DSpark accept-first test helpers"
)

OFF_ATTRIBUTES = {
    "_pp_dspark_accept_first": False,
    "_pp_dspark_accept_first_slots": 0,
    "_pp_dspark_chain_due": None,
}
OFF_NAMES = {"on_accept": None}
NEW_FIELDS = {
    "_pp_dspark_accept_first",
    "_pp_dspark_accept_first_slots",
    "_pp_dspark_chain_due",
    "on_accept",
    "accept_keys",
}
NEW_ASSIGNED = ("_PP_DSPARK_CHAIN_FOLLOWS", "SGLANG_PP_DSPARK_ACCEPT_FIRST")
NEW_FUNCTIONS = {
    "_pp_dspark_send_accept",
    "_pp_dspark_send_chain",
    "_pp_dspark_recv_chain",
    "_accept_result",
}
NEW_PARAMETER = "on_accept"


class AcceptFirstOff(ast.NodeTransformer):
    """Partial evaluation of the switch being off, and of nothing else."""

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
        if ast.unparse(node.func) == "envs.SGLANG_PP_DSPARK_ACCEPT_FIRST.get":
            return ast.Constant(False)
        node.keywords = [k for k in node.keywords if k.arg != NEW_PARAMETER]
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

    def visit_If(self, node):
        node = self.generic_visit(node)
        if isinstance(node.test, ast.Constant) and isinstance(node.test.value, bool):
            return (node.body if node.test.value else node.orelse) or None
        if not node.body:
            node.body = [ast.Pass()]
        return node

    def visit_Assign(self, node):
        target = ast.unparse(node.targets[0])
        if target.startswith(NEW_ASSIGNED):
            return None
        if target.startswith("self.") and target[5:] in OFF_ATTRIBUTES:
            return None
        return self.generic_visit(node)

    def visit_AnnAssign(self, node):
        if ast.unparse(node.target) in NEW_FIELDS:
            return None
        return self.generic_visit(node)

    def visit_FunctionDef(self, node):
        if node.name in NEW_FUNCTIONS:
            return None
        args = node.args
        # The new parameter is the last one, with a default.
        if args.args and args.args[-1].arg == NEW_PARAMETER:
            args.args.pop()
            args.defaults.pop()
        return self.generic_visit(node)


def fold_accept_first_off(tree: ast.AST) -> ast.AST:
    return AcceptFirstOff().visit(tree)
