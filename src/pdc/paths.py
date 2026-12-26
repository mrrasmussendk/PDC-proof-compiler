"""Every path through the system, and exactly the unit tests that those paths require.

A path is the set of branch directions one call takes, through every function it calls. A loop
counts as skipped or entered, not per round. The solver looks for an input for each path; the
input is then really run and the path it takes is recorded, so no path is claimed on theory.

The solver's view of loops allows too much, never too little. So if it finds no input for a
branch direction there is none, and that code is dead.
"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass, field
from typing import Any

import z3

from .emit import Eraser
from .module import Case, Function, Literal, Module
from .mutation import code_nodes
from .prover import Prover, State

MAX_PATHS = 100
MAX_TRIES = 300
MAX_ROUNDS = 20_000
_BRANCHES = (ast.If, ast.IfExp, ast.While, ast.For)
Path = frozenset[str]


class _TooLong(Exception):
    pass


@dataclass
class Test:
    path: Path
    args: list[Literal]
    result: Literal
    line: int | None  # of the @case it comes from; None when PDC made it


@dataclass
class Entry:
    name: str
    line: int
    tests: list[Test] = field(default_factory=list)  # one per path
    unneeded: list[Case] = field(default_factory=list)  # cases on a path that already has one
    complete: bool = False  # proved that there are no other paths


@dataclass
class Paths:
    entries: list[Entry] = field(default_factory=list)
    dead: list[tuple[int, str]] = field(default_factory=list)
    unresolved: list[tuple[int, str]] = field(default_factory=list)


def _branches(module: Module) -> dict[int, tuple[str, str, ast.AST]]:
    """id(node) -> (name, function, node)"""
    found: dict[int, tuple[str, str, ast.AST]] = {}
    for fn in module.functions.values():
        nodes = [n for n in code_nodes(fn.node) if isinstance(n, _BRANCHES)]
        for i, n in enumerate(nodes):
            found[id(n)] = (f"{fn.name}:{n.lineno}:{i}", fn.name, n)
    return found


def describe(name: str, node: ast.AST) -> str:
    way = name[-1] == "+"
    if isinstance(node, (ast.If, ast.IfExp)):
        return f"line {node.lineno}: {ast.unparse(node.test)} is {'true' if way else 'false'}"
    return f"line {getattr(node, 'lineno', 0)}: loop is {'entered' if way else 'skipped'}"


class _Tracer:
    """Runs proved functions, which are pure and stay in bounds, and records the way they go."""

    def __init__(self, module: Module, branches: dict[int, tuple[str, str, ast.AST]]):
        self.path: set[str] = set()
        self.rounds = 0
        self.scope: dict[str, Any] = {**module.constants, "_pdc_way": self.way, "_pdc_round": self.round,
                                      "_pdc_skip": self.skip}
        self.waiting: set[str] = set()
        body: list[ast.stmt] = []
        for fn in module.functions.values():
            node = copy.deepcopy(fn.node)
            names = [branches[id(n)][0] for n in code_nodes(fn.node) if id(n) in branches]
            for name, n in zip(names, [n for n in code_nodes(node) if isinstance(n, _BRANCHES)]):
                self.instrument(name, n)
            node.decorator_list, node.returns = [], None
            for p in node.args.args:
                p.annotation = None
            node.body = [r for s in node.body if (r := Eraser().visit(s)) is not None]
            _Loops().generic_visit(node)
            body.append(node)
        tree = ast.fix_missing_locations(ast.Module(body, []))
        exec(compile(tree, "<paths>", "exec"), self.scope)  # noqa: S102  # pdc: allow[S101] only functions already proved pure

    @staticmethod
    def call(function: str, *args: ast.expr) -> ast.Call:
        return ast.Call(ast.Name(function, ast.Load()), list(args), [])

    def instrument(self, name: str, n: Any) -> None:
        label = ast.Constant(name)
        if isinstance(n, (ast.If, ast.IfExp)):
            n.test = self.call("_pdc_way", label, n.test)
        else:
            n.body.insert(0, ast.Expr(self.call("_pdc_round", label)))
            n.pdc_name = name

    def way(self, name: str, value: Any) -> Any:
        self.path.add(name + ("+" if value else "-"))
        return value

    def round(self, name: str) -> None:
        self.rounds += 1
        if self.rounds > MAX_ROUNDS:
            raise _TooLong
        self.path.add(name + "+")
        self.waiting.discard(name)

    def skip(self, name: str, before: bool) -> None:
        if before:
            self.waiting.add(name)
        elif name in self.waiting:
            self.waiting.discard(name)
            self.path.add(name + "-")

    def run(self, name: str, args: list[Literal]) -> tuple[Path, Literal] | None:
        self.path, self.rounds, self.waiting = set(), 0, set()
        try:
            result = self.scope[name](*args)
        except _TooLong:
            return None
        return frozenset(self.path), result


class _Loops(ast.NodeTransformer):
    """Puts a loop between two calls, so that not entering it can be seen."""

    def visit_stmt(self, node: Any) -> Any:
        self.generic_visit(node)
        name = ast.Constant(node.pdc_name)
        return [ast.Expr(_Tracer.call("_pdc_skip", name, ast.Constant(True))), node,
                ast.Expr(_Tracer.call("_pdc_skip", name, ast.Constant(False)))]

    visit_For = visit_While = visit_stmt


def _value(p: Prover, model: Any, v: Any) -> Literal:
    return ast.literal_eval(p.show(model, v))


def _accepts(module: Module, fn: Function, args: list[Literal]) -> bool:
    p = Prover(module, fn, 1000)
    st = State({}, [])
    env = {k: p.literal(st, a) for k, a in zip(fn.params, args)}
    goals = [p.contract(st, lam, env, assume=True) for lam in fn.requires]
    return p.solver(st.facts, z3.Not(z3.And(*goals))).check() == z3.unsat


def _explore(module: Module, fn: Function, branches: dict[int, tuple[str, str, ast.AST]],
             timeout_ms: int) -> tuple[Prover, list[State]]:
    p = Prover(module, fn, timeout_ms)
    p.explore = {i: name for i, (name, _, _) in branches.items()}
    p.assuming = 1  # everything has been proved already
    p.declare()
    st = State({}, [])
    p.entry = {k: p.fresh(st, k, t) for k, t in fn.params.items()}
    for lam in fn.requires:
        st.facts.append(p.contract(st, lam, p.entry))
    marks = {f"#{name}{way}": z3.BoolVal(False) for name, _, _ in branches.values() for way in "+-"}
    p.block(State({**p.entry, **marks}, st.facts), fn.node.body)
    return p, [end for end, _ in p.returns]


def analyse(module: Module, entries: list[str], timeout_ms: int = 2000) -> Paths:
    """All functions must be proved. entries are the functions that callers can use."""
    branches = _branches(module)
    tracer = _Tracer(module, branches)
    out = Paths()
    seen: set[str] = set()
    possible: set[str] = set()
    for name in entries:
        fn = module.functions[name]
        entry = Entry(name, fn.node.lineno)
        out.entries.append(entry)
        found: dict[Path, Test] = {}
        for c in fn.cases:
            ran = tracer.run(name, c.args)
            if ran is None:
                continue  # too long to trace; the gate still runs it
            if ran[0] in found:
                entry.unneeded.append(c)
            else:
                found[ran[0]] = Test(ran[0], c.args, c.result, c.line)

        p, ends = _explore(module, fn, branches, timeout_ms)
        marks = sorted(k for k in (ends[0].env if ends else {}) if k[0] == "#")
        tried: set[Path] = set(found)
        exhausted = False
        for _ in range(MAX_TRIES):
            if len(found) > MAX_PATHS:
                break
            progress = gave_up = False
            for end in ends:
                block = [z3.Or(*(z3.Not(end.env[k]) if k[1:] in path else end.env[k] for k in marks))
                         for path in tried]
                solver = p.solver(end.facts, *block)
                answer = solver.check()
                if answer == z3.unknown:
                    gave_up = True
                elif answer == z3.sat:
                    model = p.small_example(solver)
                    tried.add(frozenset(k[1:] for k in marks
                                        if z3.is_true(model.eval(end.env[k], model_completion=True))))
                    progress = True
                    try:
                        args = [_value(p, model, p.entry[k]) for k in fn.params]
                    except (ValueError, SyntaxError):
                        continue  # only a huge buffer would do
                    if not _accepts(module, fn, args) or (ran := tracer.run(name, args)) is None:
                        continue
                    tried.add(ran[0])
                    found.setdefault(ran[0], Test(ran[0], args, ran[1], None))
            if not progress:
                exhausted = not gave_up
                break
        entry.complete = exhausted and tried == set(found)
        entry.tests = list(found.values())
        seen |= set().union(*found) if found else set()
        for k in marks:
            if k[1:] not in seen and any(p.solver(end.facts, end.env[k]).check() != z3.unsat for end in ends):
                possible.add(k[1:])
        if len(found) > MAX_PATHS:
            out.unresolved.append((entry.line, f"{name} has more than {MAX_PATHS} paths; split it"))

    for branch, function, node in branches.values():
        for way in "+-":
            if branch + way in seen:
                continue
            line, text = getattr(node, "lineno", 0), f"{function}, {describe(branch + way, node)}"
            if branch + way in possible:
                out.unresolved.append((line, f"no test input found for {text}"))
            else:
                out.dead.append((line, f"no input can ever reach {text}"))
    return out


def explain(module: Module, path: Path) -> str:
    known = {name: (function, node) for name, function, node in _branches(module).values()}
    steps = sorted(path, key=lambda x: (known[x[:-1]][0], known[x[:-1]][1].lineno))  # type: ignore[attr-defined]
    return "; ".join(f"{known[x[:-1]][0]} {describe(x, known[x[:-1]][1])}" for x in steps) or "straight through"


def test_file(modules: dict[str, tuple[Module, Paths]], ids: dict[tuple[str, str], str]) -> str:
    """A pytest file with one test per path and nothing else. modules is by dotted import name."""
    out = ['"""Written by `pdc paths`: one test per path through the system. Do not edit."""\n']
    out += ["import pytest\n"] + [f"import {name}" for name in sorted(modules)]
    for name, (module, paths) in sorted(modules.items()):
        for entry in paths.entries:
            if not entry.tests:
                continue
            rows = [f"    ({tuple(t.args)!r}, {t.result!r}),  # {explain(module, t.path)}" for t in entry.tests]
            why = ids.get((name, entry.name), "")
            out.append('\n\n@pytest.mark.parametrize("args, want", [\n' + "\n".join(rows) + "\n])\n"
                       f"def test_{name.replace('.', '_')}_{entry.name}(args, want):\n"
                       + (f'    """{why}"""\n' if why else "")
                       + f"    assert {name}.{entry.name}(*args) == want")
    return "\n".join(out) + "\n"
