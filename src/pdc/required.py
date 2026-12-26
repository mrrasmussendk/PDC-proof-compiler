"""The unit tests that the code requires, and no others.

A test is required only if it is the only one that checks something:

- a condition being true, or being false;
- an ordering comparison one below, exactly at, or one above its boundary;
- a loop running not at all, once, or more often;
- a planted bug that changes the result.

Every function is tested on its own. The functions it calls are represented by their proved
contracts, so tests add up along a call chain instead of multiplying. Only where a contract is
too loose to find an input does the search walk through the call.

The solver suggests inputs and is never believed: each input is run, and only what that run
really did counts. Its view of loops and calls allows too much, never too little, so what it
finds impossible is impossible. A condition that no entry point can make true (or false) is
dead code.
"""

from __future__ import annotations

import ast
import copy
import random
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterator

import z3

from . import values as V
from .emit import Eraser
from .module import Case, Function, Literal, Module, Unsupported
from .mutation import ambiguity, code_nodes, difference, mutants
from .prover import Prover, State
from .values import INT_TYPES

MAX_ROUNDS = 20_000  # loop rounds of one test, over all loops
MAX_CALLS = 2_000  # calls walked through when looking for dead code
POOL = 150
MAX_SHRINK = 300
_ORDER = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}
_SIDES = {-1: "below", 0: "equal", 1: "above"}
Outcome = tuple[str, object]


class _TooMuch(Exception):
    pass


@dataclass
class Test:
    args: list[Literal]
    result: Literal
    case: Case | None  # None when PDC made it
    checks: frozenset[str]
    adds: list[str] = field(default_factory=list)  # what no earlier test checks, in words


@dataclass
class Unit:
    """One function and its tests."""
    name: str
    line: int
    tests: list[Test] = field(default_factory=list)
    unneeded: list[Case] = field(default_factory=list)
    judged: int = 0  # cases not written by the owner of the specification
    caught: int = 0  # planted bugs
    harmless: int = 0
    missed: list[tuple[int, str]] = field(default_factory=list)
    unconfirmed: list[str] = field(default_factory=list)  # maybe impossible: no input found, no proof either


@dataclass
class Required:
    units: list[Unit] = field(default_factory=list)
    dead: list[tuple[int, str]] = field(default_factory=list)
    untested: list[tuple[int, str]] = field(default_factory=list)
    not_searched: list[str] = field(default_factory=list)  # entry points too large to search for dead code


def double_coverage(units: list[Unit]) -> float:
    """Share of the judged tests that can go without losing anything that is checked."""
    judged = sum(u.judged for u in units)
    return sum(len(u.unneeded) for u in units) / judged if judged else 0.0


# -- what there is to check ------------------------------------------------------


def _name_nodes(fn: Function) -> dict[str, ast.AST]:
    """Give every condition and loop a name, which copies of the node keep."""
    found: list[ast.AST] = []

    def condition(e: ast.expr) -> None:
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Not):
            condition(e.operand)
        elif not isinstance(e, ast.Constant) and not any(e is x for x in found):
            found.append(e)
            for v in e.values if isinstance(e, ast.BoolOp) else []:
                condition(v)

    for n in code_nodes(fn.node):
        if isinstance(n, (ast.While, ast.For)):
            found.append(n)
        if isinstance(n, (ast.If, ast.IfExp, ast.While)):
            condition(n.test)
        if isinstance(n, (ast.Compare, ast.BoolOp)):
            condition(n)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
            condition(n.operand)
    names = {f"{fn.name}:{i}": n for i, n in enumerate(found)}
    for name, n in names.items():
        n.pdc_name = name  # type: ignore[attr-defined]
    return names


def _checks(names: dict[str, ast.AST]) -> list[str]:
    out = []
    for name, n in names.items():
        ways = ["none", "once", "more"] if isinstance(n, (ast.While, ast.For)) else ["true", "false"]
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in _ORDER:
            ways += _SIDES.values()
        out += [f"{name}|{way}" for way in ways]
    return out


def describe(check: str, names: dict[str, ast.AST]) -> str:
    name, way = check.split("|")
    n = names[name]
    if isinstance(n, ast.For):
        text = f"'for {ast.unparse(n.target)} in {ast.unparse(n.iter)}'"
    elif isinstance(n, ast.While):
        text = f"'while {ast.unparse(n.test)}'"
    else:
        text = f"'{ast.unparse(n)}'"
    return text + {"true": " is true", "false": " is false", "below": ": left side 1 below the right",
                   "equal": ": both sides equal", "above": ": left side 1 above the right",
                   "none": " runs zero times", "once": " runs once", "more": " runs more than once"}[way]


# -- running ---------------------------------------------------------------------


def _call(function: str, *args: ast.expr) -> ast.Call:
    return ast.Call(ast.Name(function, ast.Load()), list(args), [])


class _Instrument(ast.NodeTransformer):
    def visit(self, node: ast.AST) -> Any:
        name = getattr(node, "pdc_name", None)
        self.generic_visit(node)
        if isinstance(node, (ast.For, ast.While)):
            node.body.insert(0, ast.Expr(_call("_pdc_round", ast.Constant(name))))
            return [ast.Expr(_call("_pdc_enter", ast.Constant(name))), node]
        if isinstance(node, ast.AugAssign) and isinstance(node.op, (ast.LShift, ast.Mult)):
            current = copy.deepcopy(node.target)
            current.ctx = ast.Load()
            return ast.Assign([node.target], self.limited(node.op, current, node.value))
        out: Any = node
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.LShift, ast.Mult)):
            out = self.limited(node.op, node.left, node.right)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("bytes", "bytearray"):
            out = _call("_pdc_buffer", node.func, *node.args)
        elif name and isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _ORDER:
            return _call("_pdc_order", ast.Constant(name), ast.Constant(_ORDER[type(node.ops[0])]),
                         node.left, node.comparators[0])
        return _call("_pdc_truth", ast.Constant(name), out) if name else out

    @staticmethod
    def limited(op: ast.operator, left: ast.expr, right: ast.expr) -> ast.expr:
        return _call("_pdc_shift" if isinstance(op, ast.LShift) else "_pdc_multiply", left, right)


class Tracer:
    """Runs functions that are proved, or a planted bug away from it, with limits on time and memory."""

    def __init__(self, module: Module):
        self.hits: set[str] = set()
        self.counts: dict[str, int] = {}
        self.rounds, self.limit = 0, MAX_ROUNDS
        self.scope: dict[str, Any] = {
            **module.constants, "_pdc_truth": self.truth, "_pdc_order": self.order, "_pdc_enter": self.enter,
            "_pdc_round": self.round, "_pdc_shift": self.shift, "_pdc_multiply": self.multiply,
            "_pdc_buffer": self.buffer}
        for fn in module.functions.values():
            self.define(fn, self.scope)

    @staticmethod
    def define(fn: Function, scope: dict[str, Any]) -> None:
        node = copy.deepcopy(fn.node)
        node.decorator_list, node.returns = [], None
        for p in node.args.args:
            p.annotation = None
        node = Eraser().visit(node)
        _Instrument().generic_visit(node)
        tree = ast.fix_missing_locations(ast.Module([node], []))
        exec(compile(tree, "<required>", "exec"), scope)  # noqa: S102  # pdc: allow[S101] only the pure subset, with limits

    def with_bug(self, mutant: Function) -> Callable[..., Any]:
        scope = dict(self.scope)
        self.define(mutant, scope)
        return scope[mutant.name]  # type: ignore[no-any-return]

    def truth(self, name: str, value: Any) -> Any:
        self.hits.add(f"{name}|{'true' if value else 'false'}")
        return value

    def order(self, name: str, op: str, a: int, b: int) -> bool:
        if -1 <= a - b <= 1:
            self.hits.add(f"{name}|{_SIDES[a - b]}")
        return self.truth(name, {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[op])  # type: ignore[no-any-return]

    def close(self, name: str) -> None:
        if (n := self.counts.pop(name, None)) is not None:
            self.hits.add(f"{name}|{('none', 'once', 'more')[min(n, 2)]}")

    def enter(self, name: str) -> None:
        self.close(name)
        self.counts[name] = 0

    def round(self, name: str) -> None:
        self.counts[name] += 1
        self.spend(1)

    def spend(self, rounds: int) -> None:
        self.rounds += rounds
        if self.rounds > self.limit:
            raise _TooMuch

    def shift(self, a: int, b: int) -> int:
        if b > V.MAX_WIDTH:
            raise _TooMuch
        return self.multiply(a << b, 1)

    def multiply(self, a: int, b: int) -> int:
        if a.bit_length() + b.bit_length() > 4 * V.MAX_WIDTH:
            raise _TooMuch
        return a * b

    def buffer(self, make: Callable[[Any], Any], source: Any) -> Any:
        self.spend((source if isinstance(source, int) else len(source)) >> 12)
        return make(source)

    def run(self, function: str | Callable[..., Any], args: list[Literal], limit: int = MAX_ROUNDS) -> Outcome:
        self.hits, self.counts, self.rounds, self.limit = set(), {}, 0, limit
        try:
            result = (self.scope[function] if isinstance(function, str) else function)(*args)
        except _TooMuch:
            return "too much", None
        except Exception as e:  # only a planted bug can raise
            return "raises", type(e).__name__
        for name in list(self.counts):
            self.close(name)
        return type(result).__name__, result


# -- planted bugs ----------------------------------------------------------------


def bugs(fn: Function) -> Iterator[tuple[int, str, Function]]:
    """Those of `pdc mutate`, and functions that ignore their input, a condition or a step."""
    yield from mutants(fn)
    fixed: list[Literal] = {"bool": [True, False], "bytes": [b""]}.get(fn.returns, [0, 1])  # type: ignore[assignment]
    for value in fixed:
        node = copy.deepcopy(fn.node)
        node.body = [ast.copy_location(ast.Return(ast.copy_location(ast.Constant(value), fn.node)), fn.node)]
        yield fn.node.lineno, f"always returns {value!r}", replace(fn, node=node)
    for i, n in enumerate(code_nodes(fn.node)):
        changes: list[tuple[str, int, bool]] = []  # description, which part, its new value
        if isinstance(n, ast.BoolOp):  # shows that each part matters, not just that it was evaluated
            changes = [(f"'{ast.unparse(v)}' was dropped from '{ast.unparse(n)}'", k, isinstance(n.op, ast.And))
                       for k, v in enumerate(n.values)]
        elif isinstance(n, (ast.If, ast.IfExp)):
            changes = [(f"'{ast.unparse(n.test)}' was always {value}", -1, value) for value in (True, False)]
        for what, part, value in changes:
            node = copy.deepcopy(fn.node)
            target: Any = next(x for j, x in enumerate(code_nodes(node)) if j == i)
            if part < 0:
                target.test = ast.copy_location(ast.Constant(value), target.test)
            else:
                target.values[part] = ast.copy_location(ast.Constant(value), target.values[part])
            yield getattr(n, "lineno", fn.node.lineno), what, replace(fn, node=node)
    steps = [i for i, n in enumerate(ast.walk(fn.node))
             if isinstance(n, ast.AugAssign) or isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Subscript)]
    for i in steps:
        node = copy.deepcopy(fn.node)
        step: Any = list(ast.walk(node))[i]
        what = f"'{ast.unparse(step)}' was removed"
        step.__class__ = ast.Pass
        step._fields = ()
        yield step.lineno, what, replace(fn, node=node)


# -- searching -------------------------------------------------------------------


def _explore(module: Module, fn: Function, checks: list[str], inline: bool, timeout_ms: int) -> tuple[Prover, list[State]]:
    p = Prover(module, fn, timeout_ms)
    p.explore = MAX_CALLS if inline else 0
    p.assuming = 1  # everything has been proved already
    p.declare()
    st = State({}, [])
    p.entry = {k: p.fresh(st, k, t) for k, t in fn.params.items()}
    for lam in fn.requires:
        st.facts.append(p.contract(st, lam, p.entry))
    p.block(State({**p.entry, **{f"#{c}": z3.BoolVal(False) for c in checks}}, st.facts), fn.node.body)
    return p, [end for end, _ in p.returns]


def _find(p: Prover, ends: list[State], check: str) -> tuple[bool, list[Literal] | None]:
    """(whether it is proved impossible, an input that might do it)"""
    impossible = True
    for end in ends:
        solver = p.solver(end.facts, end.env[f"#{check}"])
        answer = solver.check()
        if answer == z3.sat:
            return False, _literals(p.shown_inputs(p.small_example(solver)))
        impossible &= answer == z3.unsat
    return impossible, None


def _literals(shown: list[str] | None) -> list[Literal] | None:
    try:
        return None if shown is None else [ast.literal_eval(x) for x in shown]
    except (ValueError, SyntaxError):
        return None  # only a huge buffer would do


def _accepts(module: Module, fn: Function, args: list[Literal]) -> bool:
    if not fn.requires:
        return True
    p = Prover(module, fn, 1000)
    st = State({}, [])
    try:
        env = {k: p.literal(st, a) for k, a in zip(fn.params, args)}
        goals = [p.contract(st, lam, env, assume=True) for lam in fn.requires]
    except Unsupported:
        return False
    return p.solver(st.facts, z3.Not(z3.And(*goals))).check() == z3.unsat


def _pool(module: Module, fn: Function) -> Iterator[list[Literal]]:
    """Plain inputs to try where the solver's view is too rough. Always the same ones for the same code."""
    rng = random.Random(fn.name)
    used = {n.value for n in ast.walk(fn.node) if isinstance(n, ast.Constant) and type(n.value) is int}
    used |= {x for x in module.constants.values() if type(x) is int}
    near = {x + d for x in used for d in (-1, 0, 1)}

    def options(type_: str) -> list[Literal]:
        if type_ == "bool":
            return [False, True]
        small = sorted((x for x in near if 0 <= x < 256))
        if type_ == "bytes":
            return [b"", b"\0", b"\1", b"\1\2", b"\1\2\3", b"\3\2\1\0", bytes(range(1, 9)), b"\xff" * 5,
                    *(bytes([rng.choice([*small, 0, 1, 255]) for _ in range(rng.randrange(9))]) for _ in range(12))]
        lo, hi = INT_TYPES[type_]
        wanted = [0, 1, 2, 3, 7, 64, -1, -2, *sorted(near), hi, hi - 1, lo, lo + 1, hi // 2, hi // 2 + 1]
        return [x for x in dict.fromkeys(wanted) if lo <= x <= hi]

    choices = [options(t) for t in fn.params.values()]
    seen = set()
    for i in range(POOL):
        args = [c[i % len(c)] if i < 8 else rng.choice(c) for c in choices]
        if repr(args) not in seen:
            seen.add(repr(args))
            yield args


def _simpler(x: Literal) -> Iterator[Literal]:
    """Plainer values than x, the plainest first. Every chain ends."""
    if isinstance(x, bytes):
        # Not zeros: those look like bytes that were never written, or were copied from the wrong place.
        n = len(x)
        plain = bytes(i % 251 + 1 for i in range(n))
        for start in (0, 16):
            if x[start:] != plain[start:]:
                yield x[:start] + plain[start:]
        yield from (x[:m] for m in dict.fromkeys((0, n // 2, n - n // 4, n - n // 16, n - n // 64, n - 1)) if 0 <= m < n)
        yield from (x[:i] + plain[i:i + 1] + x[i + 1:] for i in range(min(n, 16)) if x[i] != plain[i])
    elif x is not False and x != 0:
        if isinstance(x, bool):
            yield False
        else:
            size = abs(x)
            yield from (n if x > 0 else -n for n in dict.fromkeys((0, 1, 2, size // 2, size - 1)) if n < size)
            if x < 0:
                yield size


def _reachable(module: Module, entries: list[str]) -> list[str]:
    out, todo = [], list(entries)
    while todo:
        name = todo.pop(0)
        if name in module.functions and name not in out:
            out.append(name)
            todo += [n.func.id for n in ast.walk(module.functions[name].node)
                     if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    return out


def _spare(tests: list[Test], fixed: list[Test]) -> list[Test]:
    """Tests that can all go, the last first, without losing a check."""
    kept, out = list(tests), []
    for t in reversed(tests):
        others = frozenset().union(*(x.checks for x in (*fixed, *kept) if x is not t))
        if t.checks <= others:
            kept = [x for x in kept if x is not t]
            out.append(t)
    return out[::-1]


class _Search:
    def __init__(self, module: Module, fn: Function, tracer: Tracer, names: dict[str, ast.AST], timeout_ms: int):
        self.module, self.fn, self.tracer, self.names, self.timeout_ms = module, fn, tracer, names, timeout_ms
        self.bugs = [(f"bug {i}", line, what, mutant, tracer.with_bug(mutant))
                     for i, (line, what, mutant) in enumerate(bugs(fn))]
        self.made: list[Test] = []

    def test(self, args: list[Literal], case: Case | None = None) -> Test | None:
        """Run it, and record all it checks. None when it takes too long."""
        kind, result = outcome = self.tracer.run(self.fn.name, args)
        if kind in ("too much", "raises"):
            return None
        checks = {h for h in self.tracer.hits if h.split(":")[0] == self.fn.name}
        limit = 1000 + 20 * self.tracer.rounds
        checks |= {id_ for id_, _, _, _, run in self.bugs if self.tracer.run(run, args, limit) != outcome}
        return Test(args, result, case, frozenset(checks))  # type: ignore[arg-type]

    def attempt(self, args: list[Literal] | None, wanted: set[str]) -> None:
        """Keep the test if it really checks something wanted."""
        if args is not None and _accepts(self.module, self.fn, args) and (t := self.test(args)) and t.checks & wanted:
            t = self.test(self.shrink(args, t.checks & wanted)) or t
            self.made.append(t)
            wanted -= t.checks

    def shrink(self, args: list[Literal], goals: frozenset[str]) -> list[Literal]:
        """A plainer input that still checks goals: easier to read, and less at the solver's whim."""
        def good(candidate: list[Literal]) -> bool:
            outcome = self.tracer.run(self.fn.name, candidate)
            if outcome[0] in ("too much", "raises") or not {g for g in goals if "|" in g} <= self.tracer.hits:
                return False
            limit = 1000 + 20 * self.tracer.rounds
            return all(self.tracer.run(run, candidate, limit) != outcome for id_, _, _, _, run in self.bugs if id_ in goals
                       ) and _accepts(self.module, self.fn, candidate)

        tries, again = 0, True
        while again:
            again = False
            for i, value in enumerate(args):
                for simpler in _simpler(value):
                    tries += 1
                    if tries > MAX_SHRINK:
                        return args
                    if good(candidate := [*args[:i], simpler, *args[i + 1:]]):
                        args, again = candidate, True
                        break
        return args

    def run(self, unit: Unit, owner: set[int]) -> set[str]:
        """Fill in unit. Returns the conditions that are impossible whatever the caller does."""
        fn = self.fn
        cases = [(c, self.test(c.args, c)) for c in fn.cases]
        # A case that is wrong or too long to follow is left to the gate, which runs all of them.
        known = [t for c, t in cases if t and (type(t.result), t.result) == (type(c.result), c.result)]
        fixed = [t for t in known if id(t.case) in owner]
        judged = [t for t in known if id(t.case) not in owner]
        spare = _spare(judged, fixed)
        unit.judged = len(judged)
        unit.unneeded = [t.case for t in spare if t.case]
        kept = [t for t in known if not any(t is s for s in spare)]

        checks = _checks(self.names)
        wanted = set(checks) - frozenset().union(*(t.checks for t in kept))
        impossible = self.solve(checks, wanted, False)
        done = frozenset().union(*(t.checks for t in (*kept, *self.made)))
        wanted |= {b[0] for b in self.bugs} - done
        if wanted:
            for args in _pool(self.module, fn):
                self.attempt(args, wanted)
        if len(_reachable(self.module, [fn.name])) > 1:  # perhaps a contract is too loose to find the input
            try:
                impossible |= self.solve(checks, wanted, True)
            except Unsupported:
                pass  # too many calls; what is left is reported as unconfirmed
        self.judge_bugs(unit, wanted)
        spare = _spare(self.made, kept)
        unit.tests = [*kept, *(t for t in self.made if not any(t is s for s in spare))]
        unit.unconfirmed = sorted(wanted & set(checks), key=checks.index)

        seen: frozenset[str] = frozenset()
        texts = {b[0]: f"catches: {b[2]}" for b in self.bugs}
        order = [*checks, *texts]
        for t in unit.tests:
            new = sorted(t.checks - seen, key=order.index)
            t.adds = [texts.get(x) or describe(x, self.names) for x in new]
            seen |= t.checks
        unit.caught = len(seen & texts.keys())
        return impossible

    def solve(self, checks: list[str], wanted: set[str], inline: bool) -> set[str]:
        """Ask the solver for an input for each wanted check. Returns the impossible ones."""
        impossible: set[str] = set()
        if wanted.isdisjoint(checks):
            return impossible
        p, ends = _explore(self.module, self.fn, checks, inline, self.timeout_ms)
        for check in checks:
            if check in wanted:
                never, args = _find(p, ends, check)
                if never:
                    impossible.add(check)
                    wanted.discard(check)
                self.attempt(args, wanted)
        return impossible

    def judge_bugs(self, unit: Unit, wanted: set[str]) -> None:
        """The proof knows whether a bug that no test caught matters, and often for which input."""
        fn, exact, original = self.fn, None, None
        for id_, line, what, mutant, _ in self.bugs:
            if id_ not in wanted:
                continue
            p = Prover(self.module, mutant, self.timeout_ms, stop_at_first=True)
            failures = p.run().failures
            if failures and failures[0].rule == "unsupported":
                continue
            if failures:
                self.attempt(_literals(p.example), wanted)
                harmless, why = False, "no input found that shows it, and no proof that it is harmless"
            else:
                if original is None:
                    original = Prover(self.module, fn, self.timeout_ms)
                    original.run()
                    exact = bool(fn.ensures) and ambiguity(self.module, fn, self.timeout_ms) is None
                why = "the contract does not say whether it matters; tighten the contract"
                harmless = exact or difference(original, p) == ""
            if harmless:
                unit.harmless += 1
            elif id_ in wanted:
                unit.missed.append((line, f"{what} ({why})"))


def analyse(module: Module, entries: list[str], owner: set[int] | None = None, timeout_ms: int = 2000) -> Required:
    """All functions must be proved. entries can be called from outside; owner holds the id() of
    cases that belong to the specification, which are never judged."""
    names = {name: _name_nodes(module.functions[name]) for name in _reachable(module, entries)}
    everything = {k: n for group in names.values() for k, n in group.items()}
    tracer = Tracer(module)
    out = Required()
    impossible: set[str] = set()
    seen: set[str] = set()
    for name in names:
        fn = module.functions[name]
        unit = Unit(name, fn.node.lineno)
        out.units.append(unit)
        impossible |= _Search(module, fn, tracer, names[name], timeout_ms).run(unit, owner or set())
        if name in entries:
            for t in unit.tests:
                tracer.run(name, t.args)
                seen |= tracer.hits

    # Whether a condition can go both ways depends on who calls, so this search walks through the calls.
    all_checks = _checks(everything)
    open_ = [c for c in all_checks if c not in seen and c.split("|")[1] in ("true", "false", "once", "more")]
    unproved = {c for c in open_ if c not in impossible}
    for name in entries if unproved else []:
        try:
            p, ends = _explore(module, module.functions[name], all_checks, True, timeout_ms)
        except Unsupported:
            out.not_searched.append(name)
            unproved = set()
            break
        unproved = {c for c in unproved if _find(p, ends, c)[0]}
    dead = {c for c in open_ if c in impossible | unproved}
    for check in open_:
        node, way = everything[check.split("|")[0]], check.split("|")[1]
        line, function = getattr(node, "lineno", 0), check.split(":")[0]
        if way == "more" or way == "once" and check[:-4] + "more" not in dead:
            continue  # a loop is dead only if it can never be entered
        if check in dead:
            what = describe(check, everything) if way != "once" else f"the body of {describe(check, everything)[:-10]}"
            out.dead.append((line, f"{function}: no input can ever make this happen: {what}"))
    for unit in out.units:
        for check in unit.unconfirmed:
            if check.split("|")[1] in ("true", "false") and check not in dead:
                line = getattr(everything[check.split("|")[0]], "lineno", unit.line)
                out.untested.append((line, f"{unit.name}: no input found for {describe(check, everything)}; "
                                           "add a @case that does it"))
        unit.unconfirmed = [describe(c, everything) for c in unit.unconfirmed if c not in dead]
    return out


def reason(test: Test) -> str:
    if not test.adds:
        return "an example from the specification"
    return "; ".join(test.adds[:3]) + (f"; and {len(test.adds) - 3} more" if len(test.adds) > 3 else "")


def test_file(modules: dict[str, tuple[Module, Required]], ids: dict[tuple[str, str], str]) -> str:
    """A pytest file with the required tests and nothing else. modules is by dotted import name."""
    out = ['"""Written by `pdc tests`: exactly the tests that the code requires. Do not edit."""\n']
    out += ["import pytest\n"] + [f"import {name}" for name in sorted(modules)]
    for name, (_, required) in sorted(modules.items()):
        for unit in required.units:
            if not unit.tests:
                continue
            rows = [f"    ({tuple(t.args)!r}, {t.result!r}),  # {reason(t)}" for t in unit.tests]
            why = ids.get((name, unit.name), "")
            out.append('\n\n@pytest.mark.parametrize("args, want", [\n' + "\n".join(rows) + "\n])\n"
                       f"def test_{name.replace('.', '_')}_{unit.name}(args, want):\n"
                       + (f'    """{why}"""\n' if why else "")
                       + f"    assert {name}.{unit.name}(*args) == want")
    return "\n".join(out) + "\n"
