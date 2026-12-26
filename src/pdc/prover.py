"""Forward symbolic execution that turns a function into proof obligations for Z3.

Branches are merged, loops are cut at their invariants, and calls are replaced by the
callee's contract. Anything not modelled raises Unsupported, which fails the gate.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field, replace
from typing import Any, Callable

import z3

from . import values as V
from .diagnostics import Unsupported
from .module import BUFFERS, LOOP_MARKERS, Function, Literal, Module, type_name
from .values import INT_TYPES, BytesV, IntV

Value = Any  # IntV, BytesV, or a z3 Bool
MAX_ALLOCATION = 1 << 24

_BINOPS: dict[type, Callable[[IntV, IntV], IntV]] = {
    ast.Add: V.add, ast.Sub: V.sub, ast.Mult: V.mul, ast.BitAnd: V.bit_and,
    ast.BitOr: V.bit_or, ast.BitXor: V.bit_xor, ast.LShift: V.shift_left,
    ast.RShift: V.shift_right, ast.FloorDiv: V.floor_div, ast.Mod: V.modulo,
}
COST = "$cost"  # in State.env: the work done so far, when the function has a @cost
_COMPARE = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!="}


@dataclass
class Failure:
    line: int
    rule: str
    message: str


@dataclass
class Report:
    name: str
    line: int
    proved: int = 0
    failures: list[Failure] = field(default_factory=list)
    queries: list[tuple[str, str, str]] = field(default_factory=list)  # (title, logic, SMT-LIB)


@dataclass
class State:
    env: dict[str, Value]
    facts: list[Any]
    # True once a loop or call was abstracted: counterexamples may then be unreachable.
    abstracted: bool = False

    def fork(self, fact: Any) -> State:
        return State(dict(self.env), [*self.facts, fact], self.abstracted)


def _written(body: list[ast.stmt]) -> set[str]:
    """Buffers of which the content changes."""
    return {n.value.id for s in body for n in ast.walk(s) if isinstance(n, ast.Subscript)
            and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name)}


def _assigned(body: list[ast.stmt]) -> set[str]:
    return {n.id for s in body for n in ast.walk(s)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


def kind(v: Value) -> str:
    if isinstance(v, IntV):
        return "integer"
    if isinstance(v, BytesV):
        return "bytearray" if v.mutable else "bytes"
    return "bool"


def is_docstring(s: ast.stmt) -> bool:
    return isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str)


def loop_marker(s: ast.stmt) -> str | None:
    if (isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
            and isinstance(s.value.func, ast.Name) and s.value.func.id in LOOP_MARKERS):
        return s.value.func.id
    return None


def solver_for(logic: str) -> Any:
    # With quantifiers the general solver is the one that instantiates them.
    return z3.Solver() if logic == "ABV" else z3.SolverFor(logic)


class _Stop(Exception):
    pass


@dataclass
class Names:
    """What provers that exchange facts must share: symbol numbering, and the logic the facts are in."""
    used: int = 0
    logic: str = "QF_BV"


class Prover:
    def __init__(self, module: Module, fn: Function, timeout_ms: int, stop_at_first: bool = False,
                 names: Names | None = None):
        self.module, self.fn, self.timeout_ms, self.stop_at_first = module, fn, timeout_ms, stop_at_first
        self.returns: list[tuple[State, Value]] = []
        # Set by required.py: how many calls to walk through before giving up. 0 relies on contracts instead.
        self.explore: int | None = None
        self.example: list[str] | None = None  # inputs of the last counterexample
        self.report = Report(fn.name, fn.node.lineno)
        self.types: dict[str, str] = dict(fn.params)
        self.entry: dict[str, Value] = {}
        self.assuming = 0  # >0 while evaluating something already known to hold
        self.in_contract = 0
        self.line = fn.node.lineno
        self.names = names or Names()
        self.guarding = False  # evaluating a requires, of a function with a @cost
        self.loop_depth = 0

    # -- obligations ---------------------------------------------------------

    def fail(self, rule: str, message: str) -> None:
        failure = Failure(self.line, rule, message)
        if failure not in self.report.failures:
            self.report.failures.append(failure)
        if self.stop_at_first:
            raise _Stop

    def solver(self, facts: list[Any], *more: Any) -> Any:
        solver = solver_for(self.names.logic)
        solver.set("timeout", self.timeout_ms)
        solver.add(*facts, *more)
        return solver

    def small_example(self, solver: Any) -> Any:
        """A model of a satisfiable solver, with short buffers when there is one."""
        model = solver.model()
        lengths = [v.length for v in self.entry.values() if isinstance(v, BytesV)]
        for limit in (4, 16, 64, 512) if lengths else ():
            solver.push()
            solver.add(*(V.compare("<=", n, V.const(limit)) for n in lengths))
            if solver.check() == z3.sat:
                return solver.model()
            solver.pop()
        return model

    def prove(self, st: State, goal: Any, rule: str, message: str) -> None:
        if not self.assuming:
            solver = self.solver(st.facts, z3.Not(goal))
            answer = solver.check()
            if answer == z3.unsat:
                self.report.proved += 1
                self.export(f"line {self.line} [{rule}] not: {message}", *st.facts, z3.Not(goal))
            elif answer == z3.sat:
                model = self.small_example(solver)
                self.example = self.shown_inputs(model)
                self.fail(rule, message + self.counterexample(model, st))
            else:
                self.fail(rule, f"{message}: undecided ({solver.reason_unknown()}); "
                                "simplify the contract or raise --timeout")
        st.facts.append(goal)  # report each root cause once

    def export(self, title: str, *assertions: Any) -> None:
        # From an unused solver: checking rewrites z3's state into a private dialect.
        original = z3.Solver()
        original.add(*assertions)
        self.report.queries.append((title, self.names.logic, original.sexpr()))

    @staticmethod
    def show(model: Any, v: Value, longest: int = 64) -> str:
        if isinstance(v, IntV):
            return str(model.eval(v.expr, model_completion=True).as_signed_long())
        if isinstance(v, BytesV):
            length = model.eval(v.length.expr, model_completion=True).as_signed_long()
            shown = bytes(model.eval(v.read(V.const(i)).expr, model_completion=True).as_long()
                          for i in range(max(0, min(length, longest))))
            return repr(shown) if length <= longest else f"<{length} bytes starting {shown[:8]!r}>"
        return str(z3.is_true(model.eval(v, model_completion=True)))

    def shown_inputs(self, model: Any) -> list[str]:
        return [self.show(model, v, 512) for v in self.entry.values()]

    def inputs(self, model: Any) -> str:
        return ", ".join(f"{k}={self.show(model, v)}" for k, v in self.entry.items()) or "any call"

    def counterexample(self, model: Any, st: State) -> str:
        shown = {**(st.env if st.abstracted else {}), **self.entry}
        text = ", ".join(f"{k}={self.show(model, v)}" for k, v in shown.items())
        if not text:
            return ""
        if st.abstracted:
            return f"; possible counterexample (or a loop invariant/callee contract is too weak): {text}"
        return f"; counterexample: {text}"

    # -- values --------------------------------------------------------------

    def unused(self, name: str) -> str:
        # Numbered per function rather than by z3, so that proof files are reproducible.
        # Not "a!1": z3 prints its own abbreviations that way, and they would capture ours.
        self.names.used += 1
        return f"{name}.{self.names.used}"

    def fresh(self, st: State, name: str, type_: str) -> Value:
        if type_ == "bool":
            return z3.Bool(self.unused(name))
        if type_ == "bytes":
            self.use("QF_ABV")
            length, constraint = V.fresh(self.unused(f"len.{name}"), 0, V.MAX_LEN)
            st.facts.append(constraint)
            return BytesV(V.buffer(self.unused(name)), V.const(0), length)
        v, constraint = V.fresh(self.unused(name), *INT_TYPES[type_])
        st.facts.append(constraint)
        return v

    def use(self, logic: str) -> None:
        order = ["QF_BV", "QF_ABV", "ABV"]
        self.names.logic = max(self.names.logic, logic, key=order.index)

    def literal(self, st: State, value: Literal) -> Value:
        if isinstance(value, bool):
            return z3.BoolVal(value)
        if isinstance(value, int):
            return V.const(value)
        if len(value) > 256:
            raise Unsupported(None, "bytes literals are limited to 256 bytes")
        # Named by content: the same name always means the same bytes.
        self.use("QF_ABV")
        v = BytesV(V.buffer(f"bytes.{value.hex()}"), V.const(0), V.const(len(value)))
        st.facts += [V.compare("==", v.read(V.const(i)), V.const(b)) for i, b in enumerate(value)]
        return v

    def equal(self, a: Value, b: Value) -> Any:
        """Both of the same kind."""
        if isinstance(a, IntV):
            return V.compare("==", a, b)
        if not isinstance(a, BytesV):
            return a == b
        same_length = V.compare("==", a.length, b.length)
        known = min(a.length.hi, b.length.hi)
        if self.explore is not None and known > 64:
            return z3.And(same_length, z3.Bool(self.unused("same")))
        if known <= 64:
            return z3.And(same_length, *(z3.Implies(
                V.compare("<", V.const(i), a.length),
                V.compare("==", a.read(V.const(i)), b.read(V.const(i)))) for i in range(known)))
        index, inside = self.any_index(V.const(0), a.length)
        return z3.And(same_length, z3.ForAll([index.expr], z3.Implies(
            inside, V.compare("==", a.read(index), b.read(index)))))

    def any_index(self, start: IntV, stop: IntV) -> tuple[IntV, Any]:
        """A variable to quantify over, and the condition that it is in range(start, stop)."""
        self.use("ABV")
        # Wide enough for every value of the range, which need not be a buffer index.
        index, possible = V.fresh(self.unused("index"), min(start.lo, 0), max(stop.hi, V.MAX_LEN))
        return index, z3.And(possible, V.compare("<=", start, index), V.compare("<", index, stop))

    def coerce(self, st: State, v: Value, type_: str, what: str) -> Value:
        if kind(v) != (type_ if type_ in ("bool", *BUFFERS) else "integer"):
            raise Unsupported(None, f"{what} should be {type_}, not {kind(v)}"
                              + ("; use bytes(...)" if kind(v) == "bytearray" else ""))
        if not isinstance(v, IntV):
            return v
        lo, hi = INT_TYPES[type_]
        self.prove(st, V.in_range(v, lo, hi), "overflow", f"{what} may not fit in {type_}")
        return V.narrow(v, lo, hi)

    def int_(self, st: State, e: ast.expr) -> IntV:
        v = self.eval(st, e)
        if not isinstance(v, IntV):
            raise Unsupported(e, f"expected an integer, not {kind(v)}")
        return v

    def bool_(self, st: State, e: ast.expr) -> Any:
        v = self.eval(st, e)
        if kind(v) != "bool":
            raise Unsupported(e, f"expected a bool, not {kind(v)}")
        return v

    def truth(self, st: State, e: ast.expr) -> Any:
        v = self.eval(st, e)
        if isinstance(v, BytesV):
            v = v.length
        return V.compare("!=", v, V.const(0)) if isinstance(v, IntV) else v

    def under(self, st: State, guard: Any, evaluate: Callable[[], Value]) -> Value:
        """Evaluate something that only runs when guard holds."""
        n = len(st.facts)
        st.facts.append(guard)
        marks = {k: x for k, x in st.env.items() if k[0] == "#"}
        spent = st.env.get(COST)
        v = evaluate()
        for k, x in marks.items():
            if st.env[k] is not x:
                st.env[k] = z3.If(guard, st.env[k], x)
        if spent is not None and st.env[COST] is not spent:
            st.env[COST] = V.ite(guard, st.env[COST], spent)
        learned = st.facts[n + 1:]
        del st.facts[n:]
        if learned:
            st.facts.append(z3.Implies(guard, z3.And(*learned)))
        return v

    # -- work ----------------------------------------------------------------

    def spend(self, st: State, amount: IntV) -> None:
        if self.guarding:
            raise Unsupported(None, "with a @cost, requires cannot copy, compare or go through buffers: checking it is work too")
        if COST in st.env and not self.in_contract:
            st.env[COST] = V.add(st.env[COST], amount)

    def limit(self, st: State, lam: ast.Lambda, env: dict[str, Value], assume: bool = False) -> IntV:
        """The value of a @cost."""
        saved, st.env = st.env, {p.arg: env[p.arg] for p in lam.args.args}
        self.assuming += assume
        self.in_contract += 1
        try:
            return self.int_(st, lam.body)
        finally:
            self.assuming -= assume
            self.in_contract -= 1
            st.env = saved

    def measure(self, st: State, e: ast.expr) -> IntV:
        """Contracts are erased, so what they compute costs nothing."""
        spent = st.env.get(COST)
        value = self.int_(st, e)
        if spent is not None:
            st.env[COST] = spent
        return value

    def spend_call(self, st: State, callee: Function, args: dict[str, Value]) -> None:
        if COST not in st.env:
            return
        if callee.costs:
            limits = [self.limit(st, lam, args, assume=True) for lam in callee.costs]
            least = limits[0]
            for x in limits[1:]:
                least = V.ite(V.compare("<", x, least), x, least)
            self.spend(st, V.add(least, V.const(1)))
        elif (fixed := self.fixed_work(callee, {})) is not None:
            self.spend(st, V.const(fixed))
        else:
            raise Unsupported(None, f"{callee.name}() loops or handles buffers, so it needs a @cost of its own")

    def fixed_work(self, fn: Function, known: dict[str, int | None]) -> int | None:
        """The most that a call can cost when nothing in it loops or handles buffers: one per call."""
        if fn.name in known:
            return known[fn.name]
        known[fn.name] = None  # recursion is refused elsewhere
        total = 1
        if "bytes" in (*fn.params.values(), fn.returns):
            return None
        for n in (x for part in (*fn.node.body, *fn.requires) for x in ast.walk(part)):
            if isinstance(n, (ast.For, ast.While, ast.Slice, ast.GeneratorExp)):
                return None
            if isinstance(n, ast.Constant) and isinstance(n.value, bytes) or isinstance(n, ast.Name) and (
                    n.id in BUFFERS or isinstance(self.module.constants.get(n.id), bytes)):
                return None
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and (callee := self.module.functions.get(n.func.id)):
                inner = self.fixed_work(callee, known)
                if inner is None:
                    return None
                total += inner
        known[fn.name] = total
        return total

    def costly_round(self, st: State, s: ast.While | ast.For, run: Callable[[State], State | None]) -> tuple[IntV, Any]:
        """The most that one completed round costs, and what is known when any round completes.

        Some round costs the most. It is an ordinary round, so all that is proved about every round
        holds for it. It gets variables of its own, because it need not be the round of interest.
        """
        saved, self.returns = self.returns, []
        self.assuming += 1  # the same obligations are proved in the ordinary pass over this loop
        n = len(st.facts)
        self.loop_depth += 1
        try:
            if self.loop_depth > 6:  # each level is followed twice
                raise Unsupported(None, "loops nested more than 6 deep are too much to follow with a @cost")
            end = run(State({**st.env, COST: V.const(1)}, list(st.facts), st.abstracted))
        finally:
            self.assuming -= 1
            self.loop_depth -= 1
            self.returns = saved
        if end is None:
            return V.const(0), z3.BoolVal(False)
        return end.env[COST], z3.And(z3.BoolVal(True), *end.facts[n:])

    def spend_rounds(self, st: State, rounds: IntV, each: tuple[IntV, Any]) -> None:
        """Requires rounds >= 0 and at least the number of rounds that were completed."""
        most, known = each
        self.spend(st, V.mul(rounds, most))
        st.facts.append(z3.Implies(V.compare(">", rounds, V.const(0)), known))

    def mark(self, st: State, node: ast.AST, ways: dict[str, Any]) -> None:
        """When exploring, remember what a condition or loop did. required.py names the nodes."""
        for way, happened in ways.items():
            if (k := f"#{getattr(node, 'pdc_name', '')}|{way}") in st.env:
                st.env[k] = z3.Or(st.env[k], happened)

    def loop_marks(self, before: State, head: State, s: ast.While | ast.For, entered: Any, once: Any) -> None:
        """Earlier rounds of a loop may have gone any way inside it."""
        if self.explore is None:
            return
        # A return in the body can end the loop in any round.
        once = z3.Or(once, z3.Bool(self.unused("stops"))) if any(isinstance(n, ast.Return) for n in ast.walk(s)) else once
        more = z3.Or(z3.Not(once), z3.Bool(self.unused("again")))
        self.mark(head, s, {"none": z3.Not(entered), "once": z3.And(entered, once), "more": z3.And(entered, more)})
        todo: list[ast.AST] = [n for n in ast.walk(s) if n is not s]
        inside, walked = set(), set()
        while todo:
            n = todo.pop()
            inside.add(getattr(n, "pdc_name", None))
            if self.explore and isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id not in walked:
                walked.add(n.func.id)
                if (callee := self.module.functions.get(n.func.id)) is not None:
                    todo += ast.walk(callee.node)
        for k in head.env:
            if k[0] == "#" and k[1:].split("|")[0] in inside:
                head.env[k] = z3.Or(before.env[k], z3.And(entered, z3.Bool(self.unused("earlier"))))

    def enter(self, st: State, callee: Function, args: dict[str, Value]) -> Value:
        """When exploring, walk through the callee instead of trusting its contract."""
        saved = self.fn, self.types, self.entry, self.returns
        n, marks = len(st.facts), {k: x for k, x in st.env.items() if k[0] == "#"}
        self.fn, self.types, self.entry, self.returns = callee, dict(callee.params), args, []
        try:
            self.declare()
            self.block(State({**marks, **args}, list(st.facts), st.abstracted), callee.node.body)
            ends = self.returns
        finally:
            self.fn, self.types, self.entry, self.returns = saved
        conditions = [z3.And(*end.facts[n:]) for end, _ in ends]
        st.facts.append(z3.Or(*conditions))
        (last, result), rest = ends[-1], list(zip(conditions, ends))[:-1]
        env = {k: last.env[k] for k in marks}
        for condition, (end, value) in reversed(rest):
            result = self.merge(condition, value, result)
            env = {k: z3.If(condition, end.env[k], env[k]) for k in marks}
        st.env.update(env)
        st.abstracted = st.abstracted or any(end.abstracted for end, _ in ends)
        return result

    def merge(self, cond: Any, a: Value, b: Value) -> Value | None:
        if kind(a) != kind(b):
            return None
        if isinstance(a, BytesV):
            return BytesV(z3.If(cond, a.array, b.array), V.ite(cond, a.offset, b.offset),
                          V.ite(cond, a.length, b.length), a.mutable)
        return V.ite(cond, a, b) if isinstance(a, IntV) else z3.If(cond, a, b)

    # -- expressions ---------------------------------------------------------

    def eval(self, st: State, e: ast.expr) -> Value:
        if not self.in_contract:
            self.line = e.lineno
        try:
            v = self._eval(st, e)
            if self.explore is not None and hasattr(e, "pdc_name"):
                c = v
                if not z3.is_bool(v):
                    c = V.compare("!=", v.length if isinstance(v, BytesV) else v, V.const(0))
                self.mark(st, e, {"true": c, "false": z3.Not(c)})
            return v
        except Unsupported as u:
            u.line = u.line or e.lineno
            raise

    def _eval(self, st: State, e: ast.expr) -> Value:
        match e:
            case ast.Constant(value=bool() | int() | bytes() as value):
                return self.literal(st, value)
            case ast.Name(id=name):
                if name in st.env:
                    return st.env[name]
                if name in self.fn.locals:
                    raise Unsupported(e, f"'{name}' may be unassigned (or differ in type) here")
                if name in self.module.constants:
                    return self.literal(st, self.module.constants[name])
                raise Unsupported(e, f"'{name}' is not a parameter, local or module-level integer constant")
            case ast.UnaryOp(op=ast.Not()):
                return z3.Not(self.truth(st, e.operand))
            case ast.UnaryOp(op=ast.USub()):
                return V.sub(V.const(0), self.int_(st, e.operand))
            case ast.UnaryOp(op=ast.Invert()):
                return V.invert(self.int_(st, e.operand))
            case ast.BinOp():
                return self.binop(st, e.op, self.eval(st, e.left), self.eval(st, e.right), e)
            case ast.BoolOp():
                return self.boolop(st, isinstance(e.op, ast.And), e.values)
            case ast.Compare():
                return self.compare(st, e)
            case ast.IfExp():
                c = self.truth(st, e.test)
                a = self.under(st, c, lambda: self.eval(st, e.body))
                b = self.under(st, z3.Not(c), lambda: self.eval(st, e.orelse))
                merged = self.merge(c, a, b)
                if merged is None:
                    raise Unsupported(e, "both sides of a conditional must have the same type")
                return merged
            case ast.Call():
                return self.call(st, e)
            case ast.Subscript(value=source, slice=ast.Slice(lower=lower, upper=upper, step=None)):
                buf = self.buffer(st, source)
                start = self.int_(st, lower) if lower else V.const(0)
                stop = self.int_(st, upper) if upper else buf.length
                # Python would quietly return fewer bytes, or count from the end.
                self.prove(st, z3.And(V.compare("<=", V.const(0), start), V.compare("<=", start, stop),
                                      V.compare("<=", stop, buf.length)), "bounds", "slice may go outside the buffer")
                part = buf.slice(V.narrow(start, 0, V.MAX_LEN), V.narrow(stop, 0, V.MAX_LEN))
                self.spend(st, part.length)
                return part
            case ast.Subscript(value=source, slice=index) if not isinstance(index, ast.Slice):
                buf = self.buffer(st, source)
                return buf.read(self.index(st, buf, index, "read"))
        raise Unsupported(e, f"{type(e).__name__} is outside the verified subset")

    def buffer(self, st: State, e: ast.expr) -> BytesV:
        v = self.eval(st, e)
        if not isinstance(v, BytesV):
            raise Unsupported(e, f"only bytes and bytearray can be indexed, not {kind(v)}")
        return v

    def index(self, st: State, buf: BytesV, e: ast.expr, what: str) -> IntV:
        i = self.int_(st, e)
        # A negative index is legal Python that touches the wrong end, so it counts as outside too.
        self.prove(st, z3.And(V.compare("<=", V.const(0), i), V.compare("<", i, buf.length)),
                   "bounds", f"{what} may be outside the buffer")
        return V.narrow(i, 0, V.MAX_LEN)

    def allocate(self, st: State, size: IntV, mutable: bool) -> BytesV:
        self.use("QF_ABV")
        self.prove(st, V.in_range(size, 0, MAX_ALLOCATION), "allocation",
                   f"buffer size may be negative or above {MAX_ALLOCATION} bytes")
        self.spend(st, V.narrow(size, 0, MAX_ALLOCATION))
        return V.zeros(V.narrow(size, 0, MAX_ALLOCATION), mutable)

    def for_all(self, st: State, e: ast.expr) -> Any:
        """all(condition for i in range(...))"""
        if self.explore is not None:
            return z3.Bool(self.unused("all"))  # could be either: explores too many paths, never too few
        match e:
            case ast.GeneratorExp(elt=condition, generators=[ast.comprehension(
                    target=ast.Name(id=name), ifs=[], is_async=0,
                    iter=ast.Call(func=ast.Name(id="range"), args=[*args], keywords=[]))]) if len(args) in (1, 2):
                bounds = [self.int_(st, x) for x in args]
            case _:
                raise Unsupported(e, "all needs the form all(condition for i in range(...))")
        start, stop = bounds if len(bounds) == 2 else (V.const(0), bounds[0])
        self.spend(st, V.const(0))
        self.prove(st, V.compare("<=", V.const(0), start), "bounds", "range in all(...) may start below 0")
        index, inside = self.any_index(start, stop)
        saved, n = st.env, len(st.facts)
        st.env = {**saved, name: index}
        st.facts.append(inside)
        try:
            body = self.bool_(st, condition)
        finally:
            st.env = saved
            del st.facts[n:]  # they speak of this one index only
        return z3.ForAll([index.expr], z3.Implies(inside, body))

    def binop(self, st: State, op: ast.operator, a: Value, b: Value, node: ast.AST) -> Value:
        if kind(a) == kind(b) == "bool":
            if isinstance(op, ast.BitAnd):
                return z3.And(a, b)
            if isinstance(op, ast.BitOr):
                return z3.Or(a, b)
            if isinstance(op, ast.BitXor):
                return z3.Xor(a, b)
        if not isinstance(a, IntV) or not isinstance(b, IntV):
            raise Unsupported(node, f"arithmetic on {kind(a)} and {kind(b)}")
        if type(op) not in _BINOPS:
            raise Unsupported(node, f"operator {type(op).__name__} is outside the verified subset")
        if isinstance(op, (ast.LShift, ast.RShift)):
            self.prove(st, V.compare(">=", b, V.const(0)), "shift", "shift amount may be negative")
        if isinstance(op, (ast.FloorDiv, ast.Mod)):
            self.prove(st, V.compare("!=", b, V.const(0)), "division", "divisor may be zero")
        return _BINOPS[type(op)](a, b)

    def boolop(self, st: State, is_and: bool, operands: list[ast.expr]) -> Any:
        first = self.bool_(st, operands[0])
        if len(operands) == 1:
            return first
        rest = self.under(st, first if is_and else z3.Not(first),
                          lambda: self.boolop(st, is_and, operands[1:]))
        return z3.And(first, rest) if is_and else z3.Or(first, rest)

    def compare(self, st: State, e: ast.Compare) -> Any:
        operands = [self.eval(st, x) for x in (e.left, *e.comparators)]
        parts = []
        for op, a, b in zip(e.ops, operands, operands[1:]):
            symbol = _COMPARE.get(type(op))
            if symbol is None:
                raise Unsupported(e, f"comparison {type(op).__name__} is outside the verified subset")
            if isinstance(a, IntV) and isinstance(b, IntV):
                parts.append(V.compare(symbol, a, b))
                if self.explore is not None and hasattr(e, "pdc_name"):
                    self.mark(st, e, {way: V.compare("==", a, V.add(b, V.const(d)))
                                      for way, d in (("below", -1), ("equal", 0), ("above", 1))})
            elif symbol in ("==", "!=") and (kind(a) == kind(b) or {kind(a), kind(b)} <= BUFFERS):
                if isinstance(a, BytesV):
                    self.spend(st, a.length)
                same = self.equal(a, b)
                parts.append(same if symbol == "==" else z3.Not(same))
            else:
                raise Unsupported(e, f"cannot compare {kind(a)} {symbol} {kind(b)}")
        return z3.And(*parts) if len(parts) > 1 else parts[0]

    def call(self, st: State, e: ast.Call) -> Value:
        if not isinstance(e.func, ast.Name):
            raise Unsupported(e, "only direct calls by name can be verified")
        name = e.func.id
        if name in self.fn.locals:
            raise Unsupported(e, f"'{name}' is a local variable")
        if name == "all" and len(e.args) == 1 and not e.keywords:
            if not self.in_contract:
                raise Unsupported(e, "all(...) is for contracts and invariants; use a loop")
            return self.for_all(st, e.args[0])
        if name == "len" and len(e.args) == 1 and not e.keywords:
            return self.buffer(st, e.args[0]).length
        if name in BUFFERS and len(e.args) == 1 and not e.keywords:
            source = self.eval(st, e.args[0])
            if isinstance(source, BytesV):
                self.spend(st, source.length)
                return replace(source, mutable=name == "bytearray")
            if isinstance(source, IntV):
                return self.allocate(st, source, name == "bytearray")
        if name in ("abs", "min", "max", "int") and not e.keywords:
            if name == "int" and len(e.args) == 1:
                v = self.eval(st, e.args[0])
                return V.ite(v, V.const(1), V.const(0)) if kind(v) == "bool" else self.int_(st, e.args[0])
            args = [self.int_(st, x) for x in e.args]
            if name == "abs" and len(args) == 1:
                return V.ite(V.compare("<", args[0], V.const(0)), V.sub(V.const(0), args[0]), args[0])
            if name in ("min", "max") and len(args) >= 2:
                best = args[0]
                for x in args[1:]:
                    best = V.ite(V.compare("<" if name == "min" else ">", x, best), x, best)
                return best
        callee = self.module.functions.get(name)
        if callee is None:
            raise Unsupported(e, f"'{name}' has no contract; only verified functions of this module, "
                                 "abs, min, max, int, len, bytes and bytearray can be called")
        if self.in_contract:
            raise Unsupported(e, "contracts cannot call functions")

        names = list(callee.params)
        given = dict(zip(names, e.args))
        for k in e.keywords:
            if k.arg not in callee.params or k.arg in given:
                raise Unsupported(e, f"arguments do not match {name}()")
            given[k.arg] = k.value
        if any(isinstance(x, ast.Starred) for x in e.args) or len(e.args) > len(names) or len(given) != len(names):
            raise Unsupported(e, f"arguments do not match {name}()")
        # Evaluate in source order, then check types and preconditions.
        raw = {k: self.eval(st, x) for k, x in given.items()}
        self.line = e.lineno
        args_env = {k: self.coerce(st, raw[k], callee.params[k], f"argument '{k}' of {name}()") for k in names}
        for lam in callee.requires:
            goal = self.contract(st, lam, args_env, assume=True)
            self.prove(st, goal, "precondition", f"precondition of {name}() may not hold")
        if self.explore:
            self.explore -= 1
            if not self.explore:
                raise Unsupported(e, "too many calls to walk through")
            return self.enter(st, callee, args_env)
        self.spend_call(st, callee, args_env)
        result = self.fresh(st, name, callee.returns)
        st.abstracted = True
        for lam in callee.ensures:
            st.facts.append(self.contract(st, lam, {**args_env, "result": result}, assume=True))
        return result

    def contract(self, st: State, lam: ast.Lambda, env: dict[str, Value], assume: bool = False) -> Any:
        """Evaluate a contract lambda. With assume, its well-definedness was proved elsewhere."""
        saved, st.env = st.env, {p.arg: env[p.arg] for p in lam.args.args}
        self.assuming += assume
        self.in_contract += 1
        try:
            return self.bool_(st, lam.body)
        finally:
            self.assuming -= assume
            self.in_contract -= 1
            st.env = saved

    # -- statements ----------------------------------------------------------

    def block(self, st: State | None, body: list[ast.stmt]) -> State | None:
        """Returns the state after body, or None when every path has returned."""
        for s in body:
            if st is None:
                raise Unsupported(s, "unreachable code after return")
            self.line = s.lineno
            try:
                st = self.stmt(st, s)
            except Unsupported as u:
                u.line = u.line or s.lineno
                raise
        return st

    def assign(self, st: State, name: str, v: Value) -> None:
        if name in self.types:
            v = self.coerce(st, v, self.types[name], f"value assigned to '{name}'")
        st.env[name] = v

    def no_alias(self, st: State, e: ast.expr) -> None:
        """Two names for one bytearray would make a write through one invisible in the other."""
        parts = [e.body, e.orelse] if isinstance(e, ast.IfExp) else []
        for x in parts:
            self.no_alias(st, x)
        if isinstance(e, ast.Name) and isinstance(st.env.get(e.id), BytesV) and st.env[e.id].mutable:
            raise Unsupported(e, f"'{e.id}' would get a second name; copy it with bytearray({e.id})")

    def write(self, st: State, name: str, where: ast.expr, value: IntV) -> None:
        buf = st.env.get(name)
        if not isinstance(buf, BytesV) or not buf.mutable or isinstance(where, ast.Slice):
            raise Unsupported(where, f"only single bytes of a local bytearray can be written, not '{name}[...]'")
        i = self.index(st, buf, where, "write")
        self.prove(st, V.in_range(value, 0, 255), "overflow", "value written may not fit in a byte")
        st.env[name] = buf.write(i, V.narrow(value, 0, 255))

    def stmt(self, st: State, s: ast.stmt) -> State | None:
        match s:
            case ast.Pass():
                return st
            case ast.Expr() if is_docstring(s):
                return st
            case ast.Expr() if loop_marker(s):
                raise Unsupported(s, f"{loop_marker(s)} must be at the top of a loop body")
            case ast.Assign(targets=[ast.Subscript(value=ast.Name(id=name), slice=where)]):
                self.write(st, name, where, self.int_(st, s.value))
                return st
            case ast.AugAssign(target=ast.Subscript(value=ast.Name(id=name) as source, slice=where)):
                buf = self.buffer(st, source)
                current = buf.read(self.index(st, buf, where, "read"))
                self.write(st, name, where, self.binop(st, s.op, current, self.int_(st, s.value), s))
                return st
            case ast.Assign(targets=[ast.Name(id=name)]):
                self.no_alias(st, s.value)
                self.assign(st, name, self.eval(st, s.value))
                return st
            case ast.Assign(targets=[ast.Tuple(elts=targets)], value=ast.Tuple(elts=exprs)) \
                    if len(targets) == len(exprs) and all(isinstance(t, ast.Name) for t in targets):
                for x in exprs:
                    self.no_alias(st, x)
                vals = [self.eval(st, x) for x in exprs]
                for t, v in zip(targets, vals):
                    assert isinstance(t, ast.Name)
                    self.assign(st, t.id, v)
                return st
            case ast.AnnAssign(target=ast.Name(id=name)):
                if s.value is not None:
                    self.no_alias(st, s.value)
                    self.assign(st, name, self.eval(st, s.value))
                return st
            case ast.AugAssign(target=ast.Name(id=name)):
                current = self.eval(st, ast.copy_location(ast.Name(name, ast.Load()), s.target))
                self.assign(st, name, self.binop(st, s.op, current, self.eval(st, s.value), s))
                return st
            case ast.Assert():
                goal = self.truth(st, s.test)
                self.line = s.lineno
                self.prove(st, goal, "assert", "assertion may fail")
                return st
            case ast.Return():
                if s.value is None:
                    raise Unsupported(s, "return needs a value")
                v = self.eval(st, s.value)
                self.line = s.lineno
                result = self.coerce(st, v, self.fn.returns, "return value")
                self.returns.append((State(dict(st.env), list(st.facts), st.abstracted), result))
                for lam in self.fn.ensures:
                    goal = self.contract(st, lam, {**self.entry, "result": result})
                    self.prove(st, goal, "postcondition",
                               getattr(lam, "pdc_label", f"postcondition on line {lam.lineno}") + " may not hold")
                for lam in self.fn.costs if COST in st.env else ():
                    self.prove(st, V.compare("<=", st.env[COST], self.limit(st, lam, self.entry, assume=True)), "cost",
                               f"may do more work than {ast.unparse(lam.body)}")
                return None
            case ast.If():
                return self.if_(st, s)
            case ast.While():
                return self.while_(st, s)
            case ast.For():
                return self.for_(st, s)
        raise Unsupported(s, f"{type(s).__name__} statement is outside the verified subset")

    def if_(self, st: State, s: ast.If) -> State | None:
        c = self.truth(st, s.test)
        n = len(st.facts)
        a = self.block(st.fork(c), s.body)
        b = self.block(st.fork(z3.Not(c)), s.orelse)
        if a is None or b is None:
            return a or b
        env = {}
        for name in a.env.keys() & b.env.keys():
            merged = self.merge(c, a.env[name], b.env[name])
            if merged is not None:
                env[name] = merged
        fact = z3.Or(z3.And(*a.facts[n:]), z3.And(*b.facts[n:]))
        return State(env, [*st.facts, fact], a.abstracted or b.abstracted)

    def split_loop(self, s: ast.While | ast.For) -> tuple[list[ast.expr], list[ast.expr], list[ast.stmt]]:
        if s.orelse:
            raise Unsupported(s, "loop else is outside the verified subset")
        invariants: list[ast.expr] = []
        measures: list[ast.expr] = []
        rest = list(s.body)
        while rest and (kind := loop_marker(rest[0])):
            call = rest.pop(0).value  # type: ignore[attr-defined]
            if len(call.args) != 1 or call.keywords:
                raise Unsupported(call, f"{kind} takes exactly one argument")
            (invariants if kind == "invariant" else measures).append(call.args[0])
        return invariants, measures, rest

    def invariants(self, st: State, exprs: list[ast.expr], when: str) -> None:
        for e in exprs:
            self.in_contract += 1
            self.line = e.lineno
            goal = self.bool_(st, e)
            self.in_contract -= 1
            self.prove(st, goal, "invariant", f"loop invariant may not hold {when}")

    def havoc(self, st: State, body: list[ast.stmt]) -> State:
        """Forget what the loop body may change, keeping only declared types and buffer sizes."""
        out = State(dict(st.env), list(st.facts), True)
        names = _assigned(body)
        for name in sorted(_written(body) & st.env.keys() - names):
            if isinstance(buf := st.env[name], BytesV):
                out.env[name] = replace(buf, array=V.buffer(self.unused(name)))
        for name in sorted(names & st.env.keys()):
            if isinstance(st.env[name], BytesV) and st.env[name].mutable:
                raise Unsupported(None, f"bytearray '{name}' cannot be replaced inside a loop")
            if name not in self.types:
                raise Unsupported(None, f"'{name}' changes in a loop; declare it, e.g. '{name}: u32 = ...'")
            out.env[name] = self.fresh(out, name, self.types[name])
        return out

    def while_(self, st: State, s: ast.While) -> State | None:
        invariants, measures, body = self.split_loop(s)
        if len(measures) != 1:
            raise Unsupported(s, "while needs one decreases(...) to prove that it terminates")
        self.invariants(st, invariants, "on entry")

        def one_round(start: State) -> State | None:
            top = self.havoc(start, body)
            self.invariants(top, invariants, "")
            return self.block(top.fork(self.truth(top, s.test)), body)

        head = self.havoc(st, body)
        known = len(st.facts)
        entered = z3.BoolVal(True)
        if self.explore is not None:
            entered = self.truth(st.fork(entered), s.test)
            self.loop_marks(st, head, s, entered, z3.Bool(self.unused("once")))
        self.assuming += 1
        self.invariants(head, invariants, "")
        self.assuming -= 1
        self.line = s.lineno
        if COST in st.env:
            # Every round lowers the measure, which is not negative when a round starts.
            first, now = self.measure(st, measures[0]), self.measure(head, measures[0])
            head.facts += [*st.facts[known:], V.compare("<=", now, first)]
            done, most = V.sub(first, now), V.add(first, V.const(1))
            rounds = V.ite(V.compare("<", most, done), most, done)
            rounds = V.ite(V.compare("<", rounds, V.const(0)), V.const(0), rounds)
            self.spend_rounds(head, V.narrow(rounds, 0, max(rounds.hi, 0)), self.costly_round(st, s, one_round))
        c = self.truth(head, s.test)
        inner = head.fork(z3.And(c, entered))
        self.spend(inner, V.const(1))
        before = self.measure(inner, measures[0])
        self.prove(inner, V.compare(">=", before, V.const(0)), "termination", "loop measure may be negative")
        end = self.block(inner, body)
        if end is not None:
            self.invariants(end, invariants, "after an iteration")
            after = self.measure(end, measures[0])
            self.prove(end, V.compare("<", after, before), "termination", "loop measure may not decrease")
        head.facts.append(z3.Not(c))
        return head

    def for_(self, st: State, s: ast.For) -> State | None:
        invariants, measures, body = self.split_loop(s)
        if measures:
            raise Unsupported(s, "a for loop over range always terminates; remove decreases")
        it = s.iter
        if not (isinstance(s.target, ast.Name) and isinstance(it, ast.Call) and isinstance(it.func, ast.Name)
                and it.func.id == "range" and len(it.args) in (1, 2) and not it.keywords):
            raise Unsupported(s, "for loops must be 'for i in range(stop)' or 'range(start, stop)'")
        i = s.target.id
        if i in _assigned(body) or i in self.types:
            raise Unsupported(s, f"loop variable '{i}' cannot be declared or reassigned")
        bounds = [self.int_(st, x) for x in it.args]
        start, stop = bounds if len(bounds) == 2 else (V.const(0), bounds[0])

        # The invariant is cut at "i is the next index to run", so at exit i == stop.
        entry = State({**st.env, i: start}, list(st.facts), st.abstracted)
        self.invariants(entry, invariants, "on entry")
        st = State(st.env, entry.facts, entry.abstracted)

        def at_any_round(before: State) -> tuple[State, IntV]:
            head = self.havoc(before, body)
            self.loop_marks(before, head, s, V.compare("<", start, stop),
                            V.compare("==", stop, V.add(start, V.const(1))))
            index, in_bounds = V.fresh(self.unused(i), start.lo, max(start.hi, stop.hi))
            head.facts += [in_bounds, V.compare(">=", index, start),
                           z3.Or(V.compare("<=", index, stop), V.compare("==", index, start))]
            head.env[i] = index
            self.assuming += 1
            self.invariants(head, invariants, "")
            self.assuming -= 1
            return head, index

        def one_round(before: State) -> State | None:
            top, index = at_any_round(before)
            inner = top.fork(V.compare("<", index, stop))
            inner.env[i] = V.narrow(index, start.lo, stop.hi - 1)
            return self.block(inner, body)

        head, index = at_any_round(st)
        finished = None
        if COST in st.env:
            each = self.costly_round(st, s, one_round)
            done, planned = V.sub(index, start), V.sub(stop, start)
            if planned.lo < 0:
                planned = V.ite(V.compare("<", planned, V.const(0)), V.const(0), planned)
            finished = head.fork(z3.BoolVal(True))
            self.spend_rounds(finished, V.narrow(planned, 0, max(planned.hi, 0)), each)
            self.spend_rounds(head, V.narrow(done, 0, max(done.hi, 0)), each)
        more = V.compare("<", index, stop)
        inner = head.fork(more)
        self.spend(inner, V.const(1))
        # Tighten the interval so that uses of i in the body keep small widths.
        inner.env[i] = V.narrow(index, start.lo, stop.hi - 1)
        end = self.block(inner, body)
        if end is not None:
            # index < stop here. Without the extra bit, solvers match reads of data[i] in quantifiers.
            end.env[i] = V.narrow(V.add(index, V.const(1)), start.lo, stop.hi)
            self.invariants(end, invariants, "after an iteration")
        if finished:
            head = finished  # says exactly how many rounds there were
        head.facts.append(z3.Not(more))
        del head.env[i]  # Python leaves it unbound after an empty range
        return head

    # -- whole function ------------------------------------------------------

    def declare(self) -> None:
        for n in ast.walk(self.fn.node):
            if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                name = n.target.id
                t = type_name(n.annotation, f"variable '{name}'", n, local=True)
                if self.types.setdefault(name, t) != t:
                    raise Unsupported(n, f"'{name}' is declared with two different types")

    def run(self) -> Report:
        try:
            return self._run()
        except _Stop:
            return self.report

    def _run(self) -> Report:
        fn = self.fn
        try:
            self.declare()
            st = State({}, [])
            self.entry = {p: self.fresh(st, p, t) for p, t in fn.params.items()}
            st.env = dict(self.entry)
            self.guarding = bool(fn.costs) and self.explore is None
            for lam in fn.requires:
                self.line = lam.lineno
                st.facts.append(self.contract(st, lam, self.entry))
            self.guarding = False
            solver = self.solver(st.facts)
            if solver.check() != z3.sat:
                self.line = fn.node.lineno
                self.fail("vacuous", "no input was found that satisfies the preconditions, "
                                     "so a proof would be meaningless")
                return self.report
            if fn.costs and self.explore is None:
                for lam in fn.costs:
                    self.line = lam.lineno
                    self.limit(st, lam, self.entry)  # it must have a value for every input
                st.env[COST] = V.const(0)
            end = self.block(st, fn.node.body)
            if end is not None:
                self.line = fn.node.body[-1].lineno
                self.prove(end, z3.BoolVal(False), "return", "function may end without returning a value")
        except Unsupported as u:
            self.line = u.line or self.line
            self.fail("unsupported", u.message)
        except z3.Z3Exception as e:
            self.fail("solver", f"solver error: {e}")
        return self.report


def _recursive(module: Module) -> set[str]:
    calls = {name: {n.func.id for n in ast.walk(fn.node) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Name)} & module.functions.keys()
             for name, fn in module.functions.items()}
    result = set()
    for name in calls:
        seen: set[str] = set()
        todo = list(calls[name])
        while todo:
            x = todo.pop()
            if x not in seen:
                seen.add(x)
                todo += calls[x]
        if name in seen:
            result.add(name)
    return result


def prove_module(module: Module, timeout_ms: int = 10_000) -> list[Report]:
    recursive = _recursive(module)
    reports = []
    for name, fn in module.functions.items():
        prover = Prover(module, fn, timeout_ms)
        report = prover.run()
        if name in recursive:
            prover.line = fn.node.lineno
            prover.fail("termination", "recursion is not supported: termination is not proved")
        reports.append(report)
    return reports
