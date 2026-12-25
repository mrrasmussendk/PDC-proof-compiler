"""Forward symbolic execution that turns a function into proof obligations for Z3.

Branches are merged, loops are cut at their invariants, and calls are replaced by the
callee's contract. Anything not modelled raises Unsupported, which fails the gate.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Any, Callable

import z3

from . import values as V
from .diagnostics import Unsupported
from .module import LOOP_MARKERS, Function, Module, type_name
from .values import INT_TYPES, IntV

Value = Any  # IntV, or a z3 Bool

_BINOPS: dict[type, Callable[[IntV, IntV], IntV]] = {
    ast.Add: V.add, ast.Sub: V.sub, ast.Mult: V.mul, ast.BitAnd: V.bit_and,
    ast.BitOr: V.bit_or, ast.BitXor: V.bit_xor, ast.LShift: V.shift_left,
    ast.RShift: V.shift_right, ast.FloorDiv: V.floor_div, ast.Mod: V.modulo,
}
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
    queries: list[tuple[str, str]] = field(default_factory=list)  # (title, SMT-LIB) of what was proved


@dataclass
class State:
    env: dict[str, Value]
    facts: list[Any]
    # True once a loop or call was abstracted: counterexamples may then be unreachable.
    abstracted: bool = False

    def fork(self, fact: Any) -> State:
        return State(dict(self.env), [*self.facts, fact], self.abstracted)


def _assigned(body: list[ast.stmt]) -> set[str]:
    return {n.id for s in body for n in ast.walk(s)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


def is_docstring(s: ast.stmt) -> bool:
    return isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str)


def loop_marker(s: ast.stmt) -> str | None:
    if (isinstance(s, ast.Expr) and isinstance(s.value, ast.Call)
            and isinstance(s.value.func, ast.Name) and s.value.func.id in LOOP_MARKERS):
        return s.value.func.id
    return None


class _Stop(Exception):
    pass


class Prover:
    def __init__(self, module: Module, fn: Function, timeout_ms: int, stop_at_first: bool = False):
        self.module, self.fn, self.timeout_ms, self.stop_at_first = module, fn, timeout_ms, stop_at_first
        self.returns: list[tuple[State, Value]] = []
        self.report = Report(fn.name, fn.node.lineno)
        self.types: dict[str, str] = dict(fn.params)
        self.entry: dict[str, Value] = {}
        self.assuming = 0  # >0 while evaluating something already known to hold
        self.in_contract = 0
        self.line = fn.node.lineno
        self.names = 0

    # -- obligations ---------------------------------------------------------

    def fail(self, rule: str, message: str) -> None:
        failure = Failure(self.line, rule, message)
        if failure not in self.report.failures:
            self.report.failures.append(failure)
        if self.stop_at_first:
            raise _Stop

    def solver(self, facts: list[Any], *more: Any) -> Any:
        solver = z3.SolverFor("QF_BV")
        solver.set("timeout", self.timeout_ms)
        solver.add(*facts, *more)
        return solver

    def prove(self, st: State, goal: Any, rule: str, message: str) -> None:
        if not self.assuming:
            solver = self.solver(st.facts, z3.Not(goal))
            answer = solver.check()
            if answer == z3.unsat:
                self.report.proved += 1
                # Exported from an unused solver: checking rewrites z3's state into a private dialect.
                original = z3.Solver()
                original.add(*st.facts, z3.Not(goal))
                self.report.queries.append((f"line {self.line} [{rule}] not: {message}", original.sexpr()))
            elif answer == z3.sat:
                self.fail(rule, message + self.counterexample(solver.model(), st))
            else:
                self.fail(rule, f"{message}: undecided ({solver.reason_unknown()}); "
                                "simplify the contract or raise --timeout")
        st.facts.append(goal)  # report each root cause once

    @staticmethod
    def show(model: Any, v: Value) -> str:
        if isinstance(v, IntV):
            return str(model.eval(v.expr, model_completion=True).as_signed_long())
        return str(z3.is_true(model.eval(v, model_completion=True)))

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
        self.names += 1
        return f"{name}.{self.names}"

    def fresh(self, st: State, name: str, type_: str) -> Value:
        if type_ == "bool":
            return z3.Bool(self.unused(name))
        v, constraint = V.fresh(self.unused(name), *INT_TYPES[type_])
        st.facts.append(constraint)
        return v

    def coerce(self, st: State, v: Value, type_: str, what: str) -> Value:
        if (type_ == "bool") == isinstance(v, IntV):
            raise Unsupported(None, f"{what} should be {type_}")
        if type_ == "bool":
            return v
        lo, hi = INT_TYPES[type_]
        self.prove(st, V.in_range(v, lo, hi), "overflow", f"{what} may not fit in {type_}")
        return V.narrow(v, lo, hi)

    def int_(self, st: State, e: ast.expr) -> IntV:
        v = self.eval(st, e)
        if not isinstance(v, IntV):
            raise Unsupported(e, "expected an integer, got a bool")
        return v

    def bool_(self, st: State, e: ast.expr) -> Any:
        v = self.eval(st, e)
        if isinstance(v, IntV):
            raise Unsupported(e, "expected a bool, got an integer")
        return v

    def truth(self, st: State, e: ast.expr) -> Any:
        v = self.eval(st, e)
        return V.compare("!=", v, V.const(0)) if isinstance(v, IntV) else v

    def under(self, st: State, guard: Any, evaluate: Callable[[], Value]) -> Value:
        """Evaluate something that only runs when guard holds."""
        n = len(st.facts)
        st.facts.append(guard)
        v = evaluate()
        learned = st.facts[n + 1:]
        del st.facts[n:]
        if learned:
            st.facts.append(z3.Implies(guard, z3.And(*learned)))
        return v

    def merge(self, cond: Any, a: Value, b: Value) -> Value | None:
        if isinstance(a, IntV) != isinstance(b, IntV):
            return None
        return V.ite(cond, a, b) if isinstance(a, IntV) else z3.If(cond, a, b)

    # -- expressions ---------------------------------------------------------

    def eval(self, st: State, e: ast.expr) -> Value:
        if not self.in_contract:
            self.line = e.lineno
        try:
            return self._eval(st, e)
        except Unsupported as u:
            u.line = u.line or e.lineno
            raise

    def _eval(self, st: State, e: ast.expr) -> Value:
        match e:
            case ast.Constant(value=bool() as b):
                return z3.BoolVal(b)
            case ast.Constant(value=int() as n):
                return V.const(n)
            case ast.Name(id=name):
                if name in st.env:
                    return st.env[name]
                if name in self.fn.locals:
                    raise Unsupported(e, f"'{name}' may be unassigned (or differ in type) here")
                if name in self.module.constants:
                    c = self.module.constants[name]
                    return z3.BoolVal(c) if isinstance(c, bool) else V.const(c)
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
        raise Unsupported(e, f"{type(e).__name__} is outside the verified subset")

    def binop(self, st: State, op: ast.operator, a: Value, b: Value, node: ast.AST) -> Value:
        if not isinstance(a, IntV) and not isinstance(b, IntV):
            if isinstance(op, ast.BitAnd):
                return z3.And(a, b)
            if isinstance(op, ast.BitOr):
                return z3.Or(a, b)
            if isinstance(op, ast.BitXor):
                return z3.Xor(a, b)
        if not isinstance(a, IntV) or not isinstance(b, IntV):
            raise Unsupported(node, "arithmetic on bools; use int(...)")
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
            elif not isinstance(a, IntV) and not isinstance(b, IntV) and symbol in ("==", "!="):
                parts.append(a == b if symbol == "==" else a != b)
            else:
                raise Unsupported(e, "cannot compare a bool with an integer, or order bools")
        return z3.And(*parts) if len(parts) > 1 else parts[0]

    def call(self, st: State, e: ast.Call) -> Value:
        if not isinstance(e.func, ast.Name):
            raise Unsupported(e, "only direct calls by name can be verified")
        name = e.func.id
        if name in self.fn.locals:
            raise Unsupported(e, f"'{name}' is a local variable")
        if name in ("abs", "min", "max", "int") and not e.keywords:
            if name == "int" and len(e.args) == 1:
                v = self.eval(st, e.args[0])
                return v if isinstance(v, IntV) else V.ite(v, V.const(1), V.const(0))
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
                                 "abs, min, max and int can be called")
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

    def stmt(self, st: State, s: ast.stmt) -> State | None:
        match s:
            case ast.Pass():
                return st
            case ast.Expr() if is_docstring(s):
                return st
            case ast.Expr() if loop_marker(s):
                raise Unsupported(s, f"{loop_marker(s)} must be at the top of a loop body")
            case ast.Assign(targets=[ast.Name(id=name)]):
                self.assign(st, name, self.eval(st, s.value))
                return st
            case ast.Assign(targets=[ast.Tuple(elts=targets)], value=ast.Tuple(elts=exprs)) \
                    if len(targets) == len(exprs) and all(isinstance(t, ast.Name) for t in targets):
                vals = [self.eval(st, x) for x in exprs]
                for t, v in zip(targets, vals):
                    assert isinstance(t, ast.Name)
                    self.assign(st, t.id, v)
                return st
            case ast.AnnAssign(target=ast.Name(id=name)):
                if s.value is not None:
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
                self.returns.append((State({}, list(st.facts), st.abstracted), result))
                for lam in self.fn.ensures:
                    goal = self.contract(st, lam, {**self.entry, "result": result})
                    self.prove(st, goal, "postcondition",
                               getattr(lam, "pdc_label", f"postcondition on line {lam.lineno}") + " may not hold")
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

    def havoc(self, st: State, names: set[str]) -> State:
        """Forget what the loop body may change, keeping only declared types."""
        out = State(dict(st.env), list(st.facts), True)
        for name in sorted(names & st.env.keys()):
            if name not in self.types:
                raise Unsupported(None, f"'{name}' changes in a loop; declare it, e.g. '{name}: u32 = ...'")
            out.env[name] = self.fresh(out, name, self.types[name])
        return out

    def while_(self, st: State, s: ast.While) -> State | None:
        invariants, measures, body = self.split_loop(s)
        if len(measures) != 1:
            raise Unsupported(s, "while needs one decreases(...) to prove that it terminates")
        self.invariants(st, invariants, "on entry")
        head = self.havoc(st, _assigned(body))
        self.assuming += 1
        self.invariants(head, invariants, "")
        self.assuming -= 1
        self.line = s.lineno
        c = self.truth(head, s.test)
        inner = head.fork(c)
        before = self.int_(inner, measures[0])
        self.prove(inner, V.compare(">=", before, V.const(0)), "termination", "loop measure may be negative")
        end = self.block(inner, body)
        if end is not None:
            self.invariants(end, invariants, "after an iteration")
            after = self.int_(end, measures[0])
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
        head = self.havoc(st, _assigned(body))
        index, in_bounds = V.fresh(self.unused(i), start.lo, max(start.hi, stop.hi))
        head.facts += [in_bounds, V.compare(">=", index, start),
                       z3.Or(V.compare("<=", index, stop), V.compare("==", index, start))]
        head.env[i] = index
        self.assuming += 1
        self.invariants(head, invariants, "")
        self.assuming -= 1
        more = V.compare("<", index, stop)
        inner = head.fork(more)
        # Tighten the interval so that uses of i in the body keep small widths.
        inner.env[i] = V.narrow(index, start.lo, stop.hi - 1)
        end = self.block(inner, body)
        if end is not None:
            end.env[i] = V.add(index, V.const(1))
            self.invariants(end, invariants, "after an iteration")
        head.facts.append(z3.Not(more))
        del head.env[i]  # Python leaves it unbound after an empty range
        return head

    # -- whole function ------------------------------------------------------

    def declare(self) -> None:
        for n in ast.walk(self.fn.node):
            if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                name = n.target.id
                t = type_name(n.annotation, f"variable '{name}'", n)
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
            for lam in fn.requires:
                self.line = lam.lineno
                st.facts.append(self.contract(st, lam, self.entry))
            solver = self.solver(st.facts)
            if solver.check() != z3.sat:
                self.line = fn.node.lineno
                self.fail("vacuous", "no input was found that satisfies the preconditions, "
                                     "so a proof would be meaningless")
                return self.report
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
