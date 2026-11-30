"""Mutation testing for self-written tests.

A 1.5B proposer writes 3-8 asserts per problem. "Reference passes, `return None` stub fails" is a
weak bar: tests can be so loose that wrong code passes them, and that wrong code then becomes
"verified" training data. Here we plant small bugs (mutants) in the reference and require the tests
to catch a share of them. Mutation score = killed / generated. Some mutants are equivalent to the
original (no test could kill them), so the threshold should stay well below 1.0.

Standard library only (ast). Mutants are deterministic given the seed.
"""
import ast
import copy
import random

_CMP_SWAP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt,
             ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.In: ast.NotIn, ast.NotIn: ast.In}
_BIN_SWAP = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.FloorDiv, ast.FloorDiv: ast.Mult,
             ast.Div: ast.Mult, ast.Mod: ast.FloorDiv}
_BOOL_SWAP = {ast.And: ast.Or, ast.Or: ast.And}


def _sites(tree):
    """Every (node, kind) that a single-point mutation can change."""
    sites = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            sites += [(node, "cmp", i) for i, op in enumerate(node.ops) if type(op) in _CMP_SWAP]
        elif isinstance(node, (ast.BinOp, ast.AugAssign)) and type(node.op) in _BIN_SWAP:
            sites.append((node, "bin", 0))
        elif isinstance(node, ast.BoolOp) and type(node.op) in _BOOL_SWAP:
            sites.append((node, "bool", 0))
        elif isinstance(node, ast.Constant) and isinstance(node.value, bool):
            sites.append((node, "boolconst", 0))
        elif isinstance(node, ast.Constant) and isinstance(node.value, int):
            sites.append((node, "int", 0))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            sites.append((node, "not", 0))
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.UnaryOp) \
                and isinstance(node.slice.op, ast.USub):
            sites.append((node, "negidx", 0))
    return sites


def _apply(node, kind, i):
    if kind == "cmp":
        node.ops[i] = _CMP_SWAP[type(node.ops[i])]()
    elif kind == "bin":
        node.op = _BIN_SWAP[type(node.op)]()
    elif kind == "bool":
        node.op = _BOOL_SWAP[type(node.op)]()
    elif kind == "boolconst":
        node.value = not node.value
    elif kind == "int":
        node.value = node.value + 1
    elif kind == "not":  # `not x` -> `x`, done by turning it into unary plus of a bool()
        node.op = ast.UAdd()
        node.operand = ast.Call(func=ast.Name("bool", ast.Load()), args=[node.operand], keywords=[])
    elif kind == "negidx":
        node.slice.operand = ast.Constant(node.slice.operand.value + 1) \
            if isinstance(node.slice.operand, ast.Constant) and isinstance(node.slice.operand.value, int) \
            else node.slice.operand


def mutants(code, n, seed=0):
    """Up to n distinct single-point mutants of `code` (source strings), each different from it."""
    try:
        tree = ast.parse(code)
        original = ast.unparse(tree)
    except (SyntaxError, ValueError, RecursionError):
        return []
    n_sites = len(_sites(tree))
    order = list(range(n_sites))
    random.Random(seed).shuffle(order)
    out, seen = [], {original}
    for idx in order:
        if len(out) >= n:
            break
        t = copy.deepcopy(tree)
        node, kind, i = _sites(t)[idx]   # same walk order on the copy
        _apply(node, kind, i)
        try:
            src = ast.unparse(ast.fix_missing_locations(t))
            compile(src, "<mutant>", "exec")
        except (SyntaxError, ValueError, TypeError, RecursionError):
            continue
        if src not in seen:
            seen.add(src)
            out.append(src)
    return out
