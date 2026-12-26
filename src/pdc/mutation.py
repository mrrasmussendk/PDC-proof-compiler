"""Contract strength: break the code on purpose and see whether the proof notices.

A proof is only as good as its contract. A small bug that still proves is either harmless,
which is then proved too, or it shows that the contract does not say what the code does.
"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterator

import z3

from .module import Function, Module
from .prover import Prover, Report, State, is_docstring, loop_marker

_OPERATORS: dict[type[ast.AST], type[ast.AST]] = {
    ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Add, ast.FloorDiv: ast.Mult, ast.Mod: ast.FloorDiv,
    ast.BitAnd: ast.BitOr, ast.BitOr: ast.BitAnd, ast.BitXor: ast.BitOr,
    ast.LShift: ast.RShift, ast.RShift: ast.LShift,
    ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,
    ast.And: ast.Or, ast.Or: ast.And, ast.USub: ast.Invert,
}


@dataclass(frozen=True)
class Survivor:
    line: int
    message: str


@dataclass
class Strength:
    name: str
    line: int
    caught: int = 0
    harmless: int = 0
    invalid: int = 0
    ambiguity: str | None = None  # set when the contract allows more than one result
    survivors: list[Survivor] = field(default_factory=list)


def code_nodes(node: ast.AST) -> Iterator[ast.AST]:
    """Code that runs: not contracts, invariants, asserts, docstrings or annotations."""
    if isinstance(node, ast.stmt) and (loop_marker(node) or is_docstring(node) or isinstance(node, ast.Assert)):
        return
    yield node
    for name, value in ast.iter_fields(node):
        if name in ("annotation", "returns", "decorator_list", "args") and not isinstance(node, ast.Call):
            continue
        for child in value if isinstance(value, list) else [value]:
            if isinstance(child, ast.AST):
                yield from code_nodes(child)


def _edits(node: ast.AST) -> list[Callable[[Any], None]]:
    """In-place changes, each applied to its own copy of node."""
    def set_op(n: Any) -> None:
        n.op = _OPERATORS[type(n.op)]()

    def set_compare(i: int) -> Callable[[Any], None]:
        def edit(n: Any) -> None:
            n.ops[i] = _OPERATORS[type(n.ops[i])]()
        return edit

    def drop_not(n: Any) -> None:
        n.operand = ast.copy_location(ast.UnaryOp(ast.Not(), n.operand), n.operand)

    def set_constant(n: Any) -> None:
        n.value = not n.value if isinstance(n.value, bool) else n.value + 1

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return [drop_not]
    if isinstance(node, (ast.BinOp, ast.AugAssign, ast.BoolOp, ast.UnaryOp)) and type(node.op) in _OPERATORS:
        return [set_op]
    if isinstance(node, ast.Compare):
        return [set_compare(i) for i, op in enumerate(node.ops) if type(op) in _OPERATORS]
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return [set_constant]
    return []


def mutants(fn: Function) -> Iterator[tuple[int, str, Function]]:
    for index, node in enumerate(code_nodes(fn.node)):
        for edit in _edits(node):
            changed = copy.deepcopy(fn.node)
            target = next(n for i, n in enumerate(code_nodes(changed)) if i == index)
            edit(target)
            yield (getattr(node, "lineno", fn.node.lineno),
                   f"'{ast.unparse(node)}' became '{ast.unparse(target)}'", replace(fn, node=changed))


def ambiguity(module: Module, fn: Function, timeout_ms: int, proof: Report | None = None) -> str | None:
    """None when the contract allows only one result per input, else an example of two."""
    p = Prover(module, fn, timeout_ms)
    st = State({}, [])
    p.entry = {k: p.fresh(st, k, t) for k, t in fn.params.items()}
    for lam in fn.requires:
        st.facts.append(p.contract(st, lam, p.entry, assume=True))
    results = [p.fresh(st, "result", fn.returns) for _ in range(2)]
    for r in results:
        for lam in fn.ensures:
            st.facts.append(p.contract(st, lam, {**p.entry, "result": r}, assume=True))
    different = z3.Not(p.equal(*results))
    solver = p.solver(st.facts, different)
    answer = solver.check()
    if answer == z3.unsat:
        if proof:
            p.export("not: the requirements allow only one result per input", *st.facts, different)
            proof.proved += 1
            proof.queries += p.report.queries
        return None
    if answer != z3.sat:
        return "the solver could not tell whether the contract fixes the result"
    model = p.small_example(solver)
    first, second = (p.show(model, r) for r in results)
    return f"for {p.inputs(model)} the contract allows both {first} and {second}"


def dependence(module: Module, fn: Function, timeout_ms: int) -> tuple[bool | None, str]:
    """Can the result differ when only the secrets differ? None when the solver cannot tell."""
    p = Prover(module, fn, timeout_ms)
    st = State({}, [])
    one = {k: p.fresh(st, k, t) for k, t in fn.params.items()}
    two = {k: p.fresh(st, k, fn.params[k]) if k in fn.secrets else v for k, v in one.items()}
    results = []
    for inputs in (one, two):
        for lam in fn.requires:
            st.facts.append(p.contract(st, lam, inputs, assume=True))
        results.append(p.fresh(st, "result", fn.returns))
        for lam in fn.ensures:
            st.facts.append(p.contract(st, lam, {**inputs, "result": results[-1]}, assume=True))
    p.entry = {**one, **{f"other {k}": two[k] for k in fn.params if k in fn.secrets}}
    solver = p.solver(st.facts, z3.Not(p.equal(*results)))
    answer = solver.check()
    if answer != z3.sat:
        return False if answer == z3.unsat else None, ""
    model = p.small_example(solver)
    return True, f"for {p.inputs(model)} the results are {p.show(model, results[0])} and {p.show(model, results[1])}"


def difference(before: Prover, after: Prover) -> str | None:
    """Compare every pair of paths of two loop-free, call-free versions.

    Returns "" when they always agree, an example when they do not, None when unknown.
    """
    if any(st.abstracted for p in (before, after) for st, _ in p.returns):
        return None
    for st1, r1 in before.returns:
        for st2, r2 in after.returns:
            # Without loops and calls the only symbols are the parameters, named alike in both.
            solver = before.solver([*st1.facts, *st2.facts], z3.Not(before.equal(r1, r2)))
            answer = solver.check()
            if answer == z3.sat:
                m = before.small_example(solver)
                return (f"for {before.inputs(m)} it returns {before.show(m, r2)} instead of "
                        f"{before.show(m, r1)}, and the contract accepts both")
            if answer != z3.unsat:
                return None
    return ""


def strength(module: Module, fn: Function, timeout_ms: int) -> Strength:
    """fn must already be proved."""
    out = Strength(fn.name, fn.node.lineno)
    if not fn.ensures:
        out.survivors.append(Survivor(out.line, "has no ensures, so nothing says what it should return"))
        return out
    original = Prover(module, fn, timeout_ms)
    original.run()
    unclear = out.ambiguity = ambiguity(module, fn, timeout_ms)
    for line, what, mutant in mutants(fn):
        prover = Prover(module, mutant, timeout_ms, stop_at_first=True)
        failures = prover.run().failures
        if failures:
            if failures[0].rule == "unsupported":
                out.invalid += 1
            else:
                out.caught += 1
            continue
        example = "" if unclear is None else difference(original, prover)
        if example == "":
            out.harmless += 1
        else:
            out.survivors.append(Survivor(line, f"{what} and it still proves: {example or unclear}"))
    return out
