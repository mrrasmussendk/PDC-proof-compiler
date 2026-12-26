"""Handlers: ordinary code that touches the outside world, but only through approved interfaces.

An interface file belongs to the specification. It holds the real database, file or network code,
and says for each function what its callers must do. A handler is the implementer's code. What is
checked here, for every way through a handler:

- it does nothing to the outside world except by calling approved functions;
- a `Fixed` argument is one of a finite set of texts written in the code, whatever the input;
- what an approved function `needs` was checked before the call, about the very same values;
- secrets do not reach the result, an error message or an approved function that may not have them,
  and do not decide what happens: two runs that differ only in secrets look the same from outside.

What a handler *returns* is not proved. The method is abstract interpretation over a small subset
of Python. Each value has a term, which says how it was computed, and, if it can only be one of a
few constants, those constants. Everything not listed here is refused.
"""

from __future__ import annotations

import ast
import copy
import itertools
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable

from .diagnostics import Unsupported
from .module import Function, Module, secret_names, unknown_parts
from .prover import is_docstring
from .values import INT_TYPES

MAX_OPTIONS = 64
MAX_TEXT = 10_000
MAX_CALLS = 2_000
MAX_STEPS = 50_000
MAX_TERM = 2_000
PLAIN_TYPES = {*INT_TYPES, "bool", "bytes", "str"}
_BUILTINS = {"abs", "bool", "int", "len", "list", "max", "min", "range", "sorted", "str", "sum", "tuple"}
_ONCE = {"enumerate", "zip"}
# Handlers only ever hold plain data, so these are the methods of str, bytes, list, tuple and dict.
# Not format: a format string can read attributes. Nothing that changes its object.
_METHODS = {"count", "decode", "encode", "endswith", "find", "get", "hex", "isalnum", "isalpha", "isascii", "isdigit",
            "items", "join", "keys", "ljust", "lower", "lstrip", "partition", "removeprefix", "removesuffix", "replace",
            "rjust", "rpartition", "rsplit", "rstrip", "split", "splitlines", "startswith", "strip", "title", "upper",
            "values", "zfill"}
# Of str, given only str: these cannot fail with this many arguments (fewest, most). And what they return.
_SAFE_METHODS = {
    **{name: (0, 0, "str") for name in ("lower", "upper", "title")},
    **{name: (0, 0, "bool") for name in ("isalnum", "isalpha", "isascii", "isdigit")},
    **{name: (0, 1, "str") for name in ("strip", "lstrip", "rstrip")},
    **{name: (1, 1, "str") for name in ("removeprefix", "removesuffix")},
    **{name: (1, 1, "bool") for name in ("startswith", "endswith")},
    **{name: (1, 1, "int") for name in ("find", "count")},
    "replace": (2, 2, "str"),
}
MAX_DEPTH = 20
_ARITHMETIC = {"Add", "Sub", "BitAnd", "BitOr", "BitXor"}
Term = Any  # nested tuples


@dataclass
class Approved:
    name: str
    node: ast.FunctionDef
    params: dict[str, str]
    text: str
    needs: list[ast.Lambda]
    secrets: set[str] = field(default_factory=set)  # parameters that may be secret; "result" when it is one


@dataclass
class Interface:
    rel: str
    name: str  # as imported
    tree: ast.Module
    functions: dict[str, Approved]


@dataclass(frozen=True)
class Problem:
    line: int
    rule: str
    message: str


@dataclass
class Effect:
    """One use of an approved function."""
    line: int
    name: str
    fixed: dict[str, list[str]]
    needs: list[str]


@dataclass(frozen=True)
class Val:
    term: Term
    options: tuple[Any, ...] | None = None  # every value it can have; None when that is not a short list
    secret: frozenset[str] = frozenset()  # the secrets that it may tell something about


@dataclass
class _State:
    env: dict[str, Val]
    facts: frozenset[Term]
    under: frozenset[str] = frozenset()  # secrets that decided whether this branch runs
    left: frozenset[str] = frozenset()  # secrets that decided whether an earlier branch returned

    @property
    def hidden(self) -> frozenset[str]:
        """Secrets that decide whether this point is reached. Doing anything visible here would tell."""
        return self.under | self.left

    def fork(self, facts: Iterable[Term] = ()) -> _State:
        return _State(dict(self.env), self.facts | frozenset(facts), self.under, self.left)


# -- interface files -------------------------------------------------------------


def is_interface(tree: ast.Module) -> bool:
    return any(_decorator(d) == "approved" for s in tree.body if isinstance(s, ast.FunctionDef) for d in s.decorator_list)


def _decorator(d: ast.expr) -> str | None:
    return d.func.id if isinstance(d, ast.Call) and isinstance(d.func, ast.Name) else None


def parse_interface(rel: str, name: str, tree: ast.Module) -> tuple[Interface, list[tuple[int, str]]]:
    found = Interface(rel, name, tree, {})
    problems: list[tuple[int, str]] = []
    for s in tree.body:
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not any(_decorator(d) == "approved" for d in s.decorator_list):
                if not s.name.startswith("_"):
                    problems.append((s.lineno, f"'{s.name}' has no @approved; make it approved, or private as '_{s.name}'"))
                continue
            try:
                found.functions[s.name] = _approved(s)
            except Unsupported as e:
                problems.append((e.line or s.lineno, f"{s.name}: {e.message}"))
    for n in ast.walk(tree):
        if (isinstance(n, ast.Import) and any(x.name.split(".")[0] == "pdc" for x in n.names)
                or isinstance(n, ast.ImportFrom) and not n.level and (n.module or "").split(".")[0] == "pdc"
                and (n not in tree.body or n.module != "pdc" or any(x.asname or x.name == "*" for x in n.names))):
            problems.append((n.lineno, "import pdc names at the top level, directly from 'pdc', without 'as' or '*'"))
    left = {n.id: n.lineno for n in ast.walk(ast.parse(emit_interface(found))) if isinstance(n, ast.Name)}
    problems += [(1, f"'{x}' from pdc can only be used as a type or decorator") for x in sorted(_imported(tree) & left.keys())]
    names = [s.name for s in tree.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    problems += [(1, f"'{n}' is defined twice") for n in sorted(set(names)) if names.count(n) > 1]
    return found, problems


def _approved(node: ast.FunctionDef | ast.AsyncFunctionDef) -> Approved:
    a = node.args
    if not isinstance(node, ast.FunctionDef) or a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs or a.defaults:
        raise Unsupported(node, "approved functions are plain functions without defaults, * or async")
    params = {}
    for p in a.args:
        if not isinstance(p.annotation, ast.Name) or p.annotation.id not in PLAIN_TYPES | {"Fixed", "tuple", "object"}:
            raise Unsupported(node, f"parameter '{p.arg}' needs a type: Fixed, str, bytes, bool, tuple, object or e.g. u64")
        params[p.arg] = p.annotation.id
    if not (isinstance(node.returns, ast.Name) and node.returns.id in PLAIN_TYPES | {"tuple", "list", "dict"}
            or isinstance(node.returns, ast.Constant) and node.returns.value is None):
        raise Unsupported(node, "an approved function returns plain data, so say which: str, bytes, bool, tuple, list, "
                                "dict, None or e.g. u64")
    if parts := unknown_parts(node):
        raise Unsupported(node, f"cannot have {', '.join(parts)}")
    out = Approved(node.name, node, params, "", [])
    for d in node.decorator_list:
        kind = _decorator(d)
        assert isinstance(d, ast.Call) or kind is None
        if kind == "approved" and len(d.args) == 1 and not d.keywords and isinstance(  # type: ignore[attr-defined]
                t := d.args[0], ast.Constant) and isinstance(t.value, str) and t.value.strip():  # type: ignore[attr-defined]
            out.text = " ".join(t.value.split())
        elif kind == "needs" and len(d.args) == 1 and isinstance(lam := d.args[0], ast.Lambda):  # type: ignore[attr-defined]
            if unknown := {p.arg for p in lam.args.args} - params.keys():
                raise Unsupported(d, f"needs: unknown parameter(s) {', '.join(sorted(unknown))}")
            out.needs.append(lam)
        elif kind == "secret":
            names, reveals = secret_names(d)  # type: ignore[arg-type]
            if names - params.keys() - {"result"}:
                raise Unsupported(d, "secret in an interface names parameters, or \"result\"")
            out.secrets |= names
            if not (reveals or "result" in names or isinstance(node.returns, ast.Constant)):
                raise Unsupported(d, "is the result secret too? Add \"result\", or say what it tells with reveals=")
        else:
            raise Unsupported(d, "expected @approved(\"what it does\"), @needs(lambda ...: ...) and @secret(names)")
    if not out.text:
        raise Unsupported(node, "expected @approved(\"what it does\")")
    return out


def conditions(lam: ast.Lambda) -> list[ast.expr]:
    return list(lam.body.values) if isinstance(lam.body, ast.BoolOp) and isinstance(lam.body.op, ast.And) else [lam.body]


def check_needs(interface: Interface, predicates: dict[str, int]) -> list[tuple[int, str]]:
    """predicates: how many parameters each specified yes/no function has."""
    out = []

    def argument(fn: Approved, e: ast.expr) -> bool:
        if isinstance(e, ast.Call):
            return (isinstance(e.func, ast.Name) and e.func.id in interface.functions and not e.keywords
                    and len(e.args) == len(interface.functions[e.func.id].params) and all(argument(fn, x) for x in e.args))
        return isinstance(e, ast.Constant) or isinstance(e, ast.Name) and e.id in fn.params

    for fn in interface.functions.values():
        for lam in fn.needs:
            for c in conditions(lam):
                name = c.func.id if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) else None
                ok = isinstance(c, ast.Call) and not c.keywords
                if ok and name == "comes_from":
                    assert isinstance(c, ast.Call)
                    ok = (len(c.args) == 2 and isinstance(c.args[0], ast.Name) and c.args[0].id in fn.params
                          and isinstance(c.args[1], ast.Name) and c.args[1].id in interface.functions)
                elif ok:
                    assert isinstance(c, ast.Call)
                    if name not in predicates:
                        out.append((c.lineno, f"{fn.name} needs '{name}', but no specified function of that name returns bool"))
                        continue
                    ok = len(c.args) == predicates[name] and all(argument(fn, x) for x in c.args)
                if not ok:
                    out.append((lam.lineno, f"{fn.name}: needs must be specified functions of the parameters, or "
                                "comes_from(parameter, approved function), joined by 'and'"))
    return out


# -- handlers --------------------------------------------------------------------


def _short(e: ast.expr) -> str:
    text = ast.unparse(e)
    return text if len(text) <= 60 else text[:57] + "..."


def _distinct(values: Iterable[Any]) -> tuple[Any, ...] | None:
    out = {}
    for v in values:
        if isinstance(v, (str, bytes, tuple)) and len(v) > MAX_TEXT or _large(v):
            return None
        out[type(v).__name__, repr(v)] = v
        if len(out) > MAX_OPTIONS:
            return None
    return tuple(out.values())


def _joined(*xs: Any) -> str:
    if not all(type(x) in (str, int, bool, type(None)) for x in xs):
        raise TypeError("how other values are shown can depend on the Python version")
    return "".join(map(str, xs))


def _constant(value: Any) -> Val:
    return Val(("const", type(value).__name__, repr(value)), (value,))


def _known(term: Term, truth: bool) -> list[Term]:
    """What follows when a value with this term is true (or false)."""
    if term[0] == "not":
        return _known(term[1], not truth)
    if term[0] == ("and" if truth else "or"):
        return [f for t in term[1] for f in _known(t, truth)]
    return [(truth, term)]


def _large(term: Term) -> bool:
    """x = x + x, repeated, would otherwise need exponential time."""
    todo, seen = [term], 0
    while todo and seen <= MAX_TERM:
        seen += 1
        if isinstance(t := todo.pop(), tuple):
            todo += t
    return seen > MAX_TERM


def _origins(term: Term) -> set[str]:
    if not isinstance(term, tuple) or not term:
        return set()
    if term[0] == "param":
        return {f"'{term[1]}'"}
    if term[0] == "made":
        return {f"{term[1]}()"}
    return set().union(*(_origins(t) for t in term))


class Checker:
    def __init__(self, module: Module, specified: dict[str, Function], interfaces: dict[str, Interface],
                 others: dict[str, Module]):
        """others: the specifications of all files, by the name that code imports."""
        self.module, self.specified = module, set(specified)
        # As specified, where there is a specification: that says what is secret.
        self.proved = {name: specified.get(name, fn) for name, fn in module.functions.items()}
        self.approved: dict[str, tuple[Approved, Interface]] = {}
        for s in module.tree.body:
            if isinstance(s, ast.ImportFrom) and not s.level and s.module in interfaces:
                interface = interfaces[s.module]
                for x in s.names:
                    if x.asname or x.name not in interface.functions:
                        raise Unsupported(s, f"import approved functions by their own name; '{x.name}' of {s.module} is not one")
                    self.approved[x.name] = interface.functions[x.name], interface
            elif isinstance(s, ast.ImportFrom) and not s.level and s.module in others:
                for x in s.names:
                    if x.asname or x.name not in others[s.module].functions:
                        raise Unsupported(s, f"import specified functions by their own name; '{x.name}' of {s.module} is not one")
                    self.proved[x.name] = others[s.module].functions[x.name]
                    self.specified.add(x.name)
        self.effects: list[Effect] = []
        self.problems: list[Problem] = []
        self.returns: list[tuple[Val, frozenset[Term]]] = []
        self.numbers = itertools.count()
        self.calls = 0
        self.stack: list[str] = []
        self.locals: set[str] = set()
        self.types: dict[str, str] = {}
        self.may_return_secrets = False
        self.flow: frozenset[str] = frozenset()  # secrets seen while evaluating the parts of an expression
        self.assigned: dict[str, frozenset[str]] = {}  # secrets put in each local, while following a loop
        self.loops = self.steps = 0

    def leak(self, line: int, secrets: frozenset[str], message: str) -> None:
        problem = Problem(line, "secret-leak", f"{self.stack[0]}: {message} {', '.join(sorted(secrets))}")
        if problem not in self.problems:
            self.problems.append(problem)

    def fresh(self, kind: str | None = None) -> Term:
        return "unknown", next(self.numbers), kind

    def merge(self, a: Val, b: Val) -> Val:
        options = None if a.options is None or b.options is None else _distinct([*a.options, *b.options])
        kind = self.kind(a.term)
        term = a.term if a.term == b.term else self.fresh(kind if kind == self.kind(b.term) else None)
        return Val(term, options, a.secret | b.secret)

    def check(self, name: str, returns: list[str], secrets: set[str]) -> None:
        handler = self.module.handlers[name]
        self.types, self.may_return_secrets = handler.params, "result" in secrets
        st = _State({p: Val(("param", p), None, frozenset({f"'{p}'"} if p in secrets else ())) for p in handler.params},
                    frozenset())
        try:
            for value, _ in self.body(handler.node, st):
                if returns and not all(type(x) is str for x in value.options or (None,)) and not (value.term[0] == "made" and value.term[1] in returns):
                    self.problems.append(Problem(handler.node.lineno, "untrusted-text", f"{name}: must return what "
                                                 f"{' or '.join(returns)} made, or a fixed text"))
        except (RecursionError, ValueError):
            self.problems.append(Problem(handler.node.lineno, "unapproved", f"{name}: too deeply nested, or has a number too large, to follow"))
        except Unsupported as e:
            self.problems.append(Problem(e.line or handler.node.lineno, "unapproved", f"{name}: {e.message}"))

    def body(self, node: ast.FunctionDef, st: _State) -> list[tuple[Val, frozenset[Term]]]:
        if node.name in self.stack:
            raise Unsupported(node, f"'{node.name}' calls itself")
        saved = self.returns, self.locals, self.assigned, self.loops
        self.returns, self.assigned, self.loops = [], {}, 0
        self.locals = set(st.env) | {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        self.stack.append(node.name)
        try:
            end = self.block(st, node.body)
            if end:
                self.returned(end, _constant(None), node.lineno)
            return self.returns
        finally:
            self.stack.pop()
            self.returns, self.locals, self.assigned, self.loops = saved

    def returned(self, st: _State, value: Val, line: int) -> None:
        value = replace(value, secret=value.secret | st.hidden)
        if value.secret and len(self.stack) == 1 and not self.may_return_secrets:
            self.leak(line, value.secret, "the result tells something about")
        if st.hidden and self.loops:
            self.leak(line, st.hidden, "how often this loop runs tells something about")
        self.returns.append((value, st.facts))

    # -- statements

    def block(self, st: _State | None, body: list[ast.stmt]) -> _State | None:
        for s in body:
            if st is None:
                raise Unsupported(s, "this code can never run")
            try:
                st = self.stmt(st, s)
            except Unsupported as e:
                e.line = e.line or s.lineno
                raise
        return st

    def bind(self, st: _State, target: ast.expr, value: Val) -> None:
        if isinstance(target, ast.Name):
            st.env[target.id] = value
            if value.secret:
                self.assigned[target.id] = self.assigned.get(target.id, frozenset()) | value.secret
        elif isinstance(target, ast.Tuple) and all(isinstance(t, ast.Name) for t in target.elts):
            if value.secret:
                self.leak(target.lineno, value.secret, "whether this unpacking fails can tell something about")
            for i, t in enumerate(target.elts):
                self.bind(st, t, Val(("unpack", value.term, i), None, value.secret))
        else:
            raise Unsupported(target, "only plain local names can be assigned; handlers do not change objects")

    def stmt(self, st: _State, s: ast.stmt) -> _State | None:
        self.steps += 1
        if self.steps > MAX_STEPS:
            raise Unsupported(s, "too much code to follow")
        match s:
            case ast.Pass():
                return st
            case ast.Expr() if is_docstring(s):
                return st
            case ast.Expr(value=ast.Call()):
                self.eval(st, s.value)
                return st
            case ast.Assign(targets=[ast.Tuple(elts=targets)], value=ast.Tuple(elts=values)) if len(targets) == len(values):
                for t, v in zip(targets, [self.eval(st, x) for x in values]):
                    self.bind(st, t, v)
                return st
            case ast.Assign(targets=[target]):
                self.bind(st, target, self.eval(st, s.value))
                return st
            case ast.AnnAssign(target=ast.Name() as target, annotation=ast.Name(), value=value) if value is not None:
                self.bind(st, target, self.eval(st, value))
                return st
            case ast.AugAssign():
                raise Unsupported(s, "write x = x + y instead; += can change an object that has a second name")
            case ast.Return():
                self.returned(st, self.eval(st, s.value) if s.value else _constant(None), s.lineno)
                return None
            case ast.Raise(exc=ast.Call(func=ast.Name(id="ValueError"), args=args, keywords=[]), cause=None):
                if st.hidden:
                    self.leak(s.lineno, st.hidden, "whether this error happens tells something about")
                for x in args:
                    if secret := self.eval(st, x).secret - st.hidden:
                        self.leak(s.lineno, secret, "the error message tells something about")
                return None
            case ast.If():
                v, yes, no = self.test(st, s.test)
                a, b = self.block(yes, s.body), self.block(no, s.orelse)
                if (out := self.join(a, b)) is not None:
                    out.under = st.under
                    out.left = (a.left if a else frozenset()) | (b.left if b else frozenset())
                    if a is None or b is None:
                        out.left |= v.secret
                return out
            case ast.For(orelse=[]):
                items = self.source(st, s.iter)
                changed = {n.id for n in ast.walk(s) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
                before = len(self.problems), len(self.effects), len(self.returns)
                outer, secret = self.assigned, frozenset[str]()
                while True:
                    # Any round: forget what earlier rounds may have changed, and what they found out.
                    head = st.fork()
                    for name in changed & head.env.keys():
                        head.env[name] = Val(self.fresh(), None, head.env[name].secret | secret)
                    after = head.fork()
                    self.assigned = {}
                    self.loops += 1
                    self.bind(head, s.target, self.element(items))
                    self.block(head, s.body)
                    self.loops -= 1
                    found = frozenset[str]().union(*(self.assigned.get(name, frozenset()) for name in changed))
                    if secret or not found:
                        break
                    # What one round makes secret is secret from the start of the next. Follow the loop again.
                    secret = found
                    del self.problems[before[0]:], self.effects[before[1]:], self.returns[before[2]:]
                for name in self.assigned:
                    outer[name] = outer.get(name, frozenset()) | self.assigned[name]
                self.assigned = outer
                return after
            case ast.Break() | ast.Continue():
                if st.hidden:
                    self.leak(s.lineno, st.hidden, "how often this loop runs tells something about")
                return None
        raise Unsupported(s, f"{type(s).__name__} statement is not allowed in a handler")

    def source(self, st: _State, e: ast.expr) -> Val:
        """What a loop goes through. enumerate and zip only here: they are used up, so the same name
        would not always mean the same value."""
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id in _ONCE - self.locals and not e.keywords:
            secret = frozenset[str]().union(*(self.eval(st, x).secret for x in e.args))
            v = Val(self.fresh(), None, secret)
        else:
            v = self.eval(st, e)
        if v.secret or st.hidden:
            self.leak(e.lineno, v.secret | st.hidden, "how often this loop runs tells something about")
        return v

    def element(self, items: Val) -> Val:
        if items.options is None or not all(isinstance(x, tuple) for x in items.options):
            return Val(self.fresh())
        return Val(self.fresh(), _distinct(x for t in items.options for x in t))

    def join(self, a: _State | None, b: _State | None) -> _State | None:
        if a is None or b is None:
            return a or b
        return _State({k: self.merge(a.env[k], b.env[k]) for k in a.env.keys() & b.env.keys()}, a.facts & b.facts)

    # -- expressions

    def test(self, st: _State, e: ast.expr) -> tuple[Val, _State, _State]:
        """The value, and the states in which it is true and false."""
        v = self.eval(st, e)
        yes, no = st.fork(_known(v.term, True)), st.fork(_known(v.term, False))
        yes.under = no.under = st.under | v.secret
        self.narrow(yes, e, True)
        self.narrow(no, e, False)
        return v, yes, no

    def narrow(self, st: _State, e: ast.expr, truth: bool) -> None:
        """Fewer possible values for a name, after `name in ("a", "b")`, `name is None` and the like."""
        match e:
            case ast.UnaryOp(op=ast.Not()):
                self.narrow(st, e.operand, not truth)
            case ast.BoolOp() if isinstance(e.op, ast.And) == truth:
                for x in e.values:
                    self.narrow(st, x, truth)
            case ast.Name(id=name) if name in st.env and (old := st.env[name]).options is not None:
                self.keep(st, name, [x for x in old.options or () if bool(x) == truth])
            case ast.Compare(left=ast.Name(id=name), ops=[op], comparators=[right]) if name in st.env:
                old = st.env[name]
                if isinstance(op, (ast.Is, ast.IsNot)) and isinstance(right, ast.Constant) and right.value is None:
                    if old.options is not None:
                        self.keep(st, name, [x for x in old.options if (x is None) == (isinstance(op, ast.Is) == truth)])
                    return
                if not (truth and isinstance(op, (ast.Eq, ast.In)) or not truth and isinstance(op, (ast.NotEq, ast.NotIn))):
                    return
                if not all(isinstance(x, (ast.Constant, ast.Name)) for x in (right.elts if isinstance(right, ast.Tuple) else [right])):
                    return
                table = self.table(right)
                known = [table] if table is not None else self.eval(st, right).options
                if known is None or len(known) != 1:
                    return
                found = known[0] if isinstance(op, (ast.In, ast.NotIn)) else (known[0],)
                # Only text: 1 == True == 1.0, and "ab" in "abc" says little about "ab".
                if isinstance(found, (tuple, dict)) and all(type(x) is str for x in found):
                    self.keep(st, name, list(found))

    def keep(self, st: _State, name: str, values: list[Any]) -> None:
        if values:
            st.env[name] = replace(st.env[name], options=_distinct(values))

    def eval(self, st: _State, e: ast.expr) -> Val:
        outer, self.flow = self.flow, frozenset()
        try:
            v = self._eval(st, e)
        except Unsupported as u:
            u.line = u.line or e.lineno
            raise
        secret = v.secret | self.flow | st.hidden
        self.flow = outer | secret
        if secret and not self.cannot_fail(e, v.term):
            self.leak(e.lineno, secret, f"'{_short(e)}' can fail, and whether it does, or its error message, tells something about")
        v = replace(v, secret=secret)
        if _large(v.term):
            return Val(self.fresh(), v.options, secret)
        if v.options and len(v.options) == 1 and v.term[0] not in ("made", "const"):
            return replace(_constant(v.options[0]), secret=secret)
        return v

    def combine(self, vals: list[Val], compute: Callable[..., Any]) -> tuple[Any, ...] | None:
        """compute for every combination of possible values, if those are few."""
        size = 1
        for v in vals:
            size *= len(v.options) if v.options is not None else MAX_OPTIONS + 1
        if size > MAX_OPTIONS or any(isinstance(x, (str, bytes, tuple)) and len(x) > MAX_TEXT
                                     for v in vals for x in v.options or ()):
            return None
        try:
            return _distinct(compute(*xs) for xs in itertools.product(*(v.options or () for v in vals)))
        except (TypeError, ValueError, KeyError, IndexError):
            return None

    def table(self, e: ast.expr) -> dict[Any, Any] | None:
        """A constant dict. It never becomes a value, so nobody can change it."""
        if isinstance(e, ast.Name) and e.id not in self.locals and isinstance(d := self.module.texts.get(e.id), dict):
            return d
        return None

    def lookup(self, st: _State, table: dict[Any, Any], key: Val, default: Val | None = None) -> Val:
        found = [table[k] for k in key.options if k in table] if key.options is not None else list(table.values())
        if default is None:
            return Val(self.fresh(), _distinct(found) if found else None)
        return Val(self.fresh(), None if default.options is None else _distinct([*found, *default.options]))

    def _eval(self, st: _State, e: ast.expr) -> Val:
        match e:
            case ast.Constant(value=None | str() | bytes() | int() | float() as value):
                return _constant(value)
            case ast.Name(id=name):
                if name in st.env:
                    return st.env[name]
                if name in self.locals:
                    raise Unsupported(e, f"'{name}' may be unassigned here")
                if name in self.module.constants:
                    return _constant(self.module.constants[name])
                if name in self.module.texts:
                    if isinstance(self.module.texts[name], dict):
                        raise Unsupported(e, f"'{name}' can only be used as {name}[key], {name}.get(key) or key in {name}")
                    return _constant(self.module.texts[name])
                raise Unsupported(e, f"'{name}' is not a parameter, local or constant of this file")
            case ast.JoinedStr(values=parts):
                texts, vals = [], []
                for p in parts:
                    if isinstance(p, ast.FormattedValue):
                        if p.format_spec is not None and not (isinstance(p.format_spec, ast.JoinedStr) and all(
                                isinstance(x, ast.Constant) for x in p.format_spec.values)):
                            raise Unsupported(p, "a format must be written out")
                        vals.append(self.eval(st, p.value))
                        texts.append("plain" if p.format_spec is None and p.conversion == -1 else ast.unparse(p))
                    else:
                        vals.append(self.eval(st, p))
                        texts.append("plain")
                options = self.combine(vals, _joined) if set(texts) <= {"plain"} else None
                return Val(("text", tuple(texts), tuple(v.term for v in vals)), options)
            case ast.BinOp(op=op) if not isinstance(op, ast.MatMult):
                a, b = self.eval(st, e.left), self.eval(st, e.right)
                return Val((type(op).__name__, a.term, b.term),
                           self.combine([a, b], lambda x, y: x + y) if isinstance(op, ast.Add) else None)
            case ast.UnaryOp(op=ast.Not()):
                return Val(("not", self.eval(st, e.operand).term))
            case ast.UnaryOp():
                return Val((type(e.op).__name__, self.eval(st, e.operand).term))
            case ast.BoolOp():
                is_and = isinstance(e.op, ast.And)
                terms, options, here = [], (), st
                merged: tuple[Any, ...] | None = options
                for x in e.values:
                    v, yes, no = self.test(here, x)
                    terms.append(v.term)
                    merged = None if merged is None or v.options is None else _distinct([*merged, *v.options])
                    here = yes if is_and else no
                return Val(("and" if is_and else "or", tuple(terms)), merged)
            case ast.Compare(left=first):
                terms = [self.eval(st, first).term]
                here = st
                for number, (op2, x) in enumerate(zip(e.ops, e.comparators)):
                    if number == 1:
                        here = st.fork()  # a < b < c: c may never run
                        here.under |= self.flow
                    known = isinstance(op2, (ast.In, ast.NotIn)) and self.table(x) is not None
                    terms.append(("table", ast.unparse(x)) if known else self.eval(here, x).term)
                return Val(("compare", tuple(type(o).__name__ for o in e.ops), tuple(terms)))
            case ast.IfExp():
                _, yes, no = self.test(st, e.test)
                return self.merge(self.eval(yes, e.body), self.eval(no, e.orelse))
            case ast.Tuple(elts=elts) | ast.List(elts=elts):
                vals = [self.eval(st, x) for x in elts]
                return Val((type(e).__name__, tuple(v.term for v in vals)),
                           self.combine(vals, lambda *xs: xs) if isinstance(e, ast.Tuple) else None)
            case ast.Dict(keys=keys, values=values) if all(keys):
                for part in (x for pair in zip(keys, values) for x in pair):  # in the order that Python uses
                    assert part is not None
                    self.eval(st, part)
                return Val(self.fresh())
            case ast.Subscript(value=base, slice=ast.Slice(lower=lower, upper=upper, step=step)):
                v = self.eval(st, base)
                parts2 = tuple(self.eval(st, x).term if x else None for x in (lower, upper, step))
                return Val(("slice", v.term, parts2))
            case ast.Subscript(value=base, slice=index):
                if (table := self.table(base)) is not None:
                    return self.lookup(st, table, self.eval(st, index))
                v = self.eval(st, base)
                i = self.eval(st, index)
                # One character of a fixed text is not fixed: any text can be spelled that way.
                tuples = v.options is not None and all(isinstance(x, tuple) for x in v.options)
                options2 = self.combine([v, i], lambda x, k: x[k]) if tuples else None
                return Val(("item", v.term, i.term), options2 or (self.element(v).options if tuples else None))
            case ast.ListComp(elt=elt, generators=[ast.comprehension(target=target, iter=source, ifs=ifs, is_async=0)]):
                items = self.source(st, source)
                inner, saved = st.fork(), self.locals
                self.locals = saved | {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}
                self.bind(inner, target, self.element(items))
                for x in ifs:
                    _, inner, _ = self.test(inner, x)
                self.eval(inner, elt)
                self.locals = saved
                return Val(self.fresh())
            case ast.Call():
                return self.call(st, e)
        raise Unsupported(e, f"{type(e).__name__} is not allowed in a handler")

    # -- can an operation fail, depending on a secret?

    def kind(self, t: Term) -> str | None:
        """The type of a value, if that is known from how it was made. "int" only if it is not enormous:
        Python refuses to show integers of more than 4300 digits."""
        def of(annotation: str) -> str:
            return "int" if annotation in INT_TYPES else annotation

        match t:
            case ("param", str(p)):
                return of(self.types[p])
            case ("unknown", _, known):
                return str(known) if known else None
            case ("const", str(type_), str(shown)):
                return type_ if type_ != "int" or len(shown) < 1000 else None
            case ("text", *_):
                return "str"
            case ("made", str(name), *_):
                returns = self.approved[name][0].node.returns
                return of(returns.id) if isinstance(returns, ast.Name) else None
            case ("proved", str(name), _):
                return of(self.proved[name].returns)
            case ("not", _) | ("compare", _, _):
                return "bool"
            case ("Add" | "Sub" | "BitAnd" | "BitOr" | "BitXor" as op, a, b):
                left, right = self.kind(a), self.kind(b)
                return left if left == right and (left == "int" or op == "Add" and left in ("str", "bytes")) else None
            case ("slice", base, _):
                found = self.kind(base)
                return found if found in ("str", "bytes") else None
            case ("Tuple", _):
                return "tuple"
            case ("List", _):
                return "list"
            case ("call", "str" | "bool" as name, *_):
                return str(name)
            case ("call", "len", *_):
                return "int"
            case ("call", "int", (only,), ()):
                return "int" if self.kind(only) in ("int", "bool") else None
            case ("method", str(name), (on, *_), _) if name in _SAFE_METHODS and self.kind(on) == "str":
                return _SAFE_METHODS[name][2]
            case ("and" | "or", parts):
                kinds = {self.kind(x) for x in parts}
                return kinds.pop() if len(kinds) == 1 else None
        return None

    def fits(self, t: Term, type_: str) -> bool:
        """The entry guard of a proved function accepts it for certain."""
        if t[0] == "param":
            return self.types[t[1]] == type_
        if t[0] == "const" and type_ in INT_TYPES and t[1] == "int":
            lo, hi = INT_TYPES[type_]
            return lo <= int(t[2]) <= hi
        return type_ in ("bool", "bytes") and self.kind(t) == type_

    def simple(self, t: Term, depth: int = 0) -> bool:
        """It can be shown and compared: nothing enormous in it, and not nested deeply."""
        if t[0] in ("Tuple", "List"):
            return depth < MAX_DEPTH and all(self.simple(x, depth + 1) for x in t[1])
        return self.kind(t) in ("str", "bytes", "int", "bool", "float", "NoneType")

    def cannot_fail(self, e: ast.expr, t: Term) -> bool:
        """Whether e certainly has a value, given that its parts have. t is how it was computed."""
        kinds = [self.kind(x) for x in t[1:]] if t[0] in _ARITHMETIC else []
        match e:
            case (ast.Constant() | ast.Name() | ast.BoolOp() | ast.IfExp() | ast.Tuple() | ast.List() | ast.ListComp()
                  | ast.UnaryOp(op=ast.Not())):
                return True
            case ast.JoinedStr(values=parts):
                return all(not isinstance(p, ast.FormattedValue) or p.format_spec is None for p in parts) and all(
                    map(self.simple, t[2] if t[0] == "text" else ()))
            case ast.UnaryOp():
                return self.kind(t[1]) == "int"
            case ast.Compare(ops=ops, comparators=right):
                return all(isinstance(op, (ast.Is, ast.IsNot))
                           or isinstance(op, (ast.Eq, ast.NotEq)) and (self.simple(a) or self.simple(b))
                           or isinstance(op, (ast.In, ast.NotIn)) and isinstance(x, (ast.Tuple, ast.List)) and (
                               self.simple(a) or self.simple(b))
                           or self.kind(a) == self.kind(b) == "str"
                           or not isinstance(op, (ast.In, ast.NotIn)) and self.kind(a) == self.kind(b) == "int"
                           for op, x, a, b in zip(ops, right, t[2], t[2][1:]))
            case ast.BinOp(op=ast.Add()):
                return kinds in (["str"] * 2, ["bytes"] * 2, ["int"] * 2)
            case ast.BinOp(op=ast.Sub() | ast.BitAnd() | ast.BitOr() | ast.BitXor()):
                return kinds == ["int"] * 2
            case ast.Subscript(slice=ast.Slice(step=None)):
                return self.kind(t[1]) in ("str", "bytes") and all(x is None or self.kind(x) == "int" for x in t[2])
            case ast.Call(func=ast.Name(id=name)):
                if name in self.proved or name in self.approved or name in self.module.helpers:
                    return True  # judged where the call is followed
                if t[0] != "call" or len(t[2]) != 1 or t[3]:
                    return False
                found = self.kind(t[2][0])
                return name == "bool" or name == "str" and self.simple(t[2][0]) or name == "int" and found in ("int", "bool") \
                    or name == "len" and found in ("str", "bytes", "tuple", "list")
            case ast.Call(func=ast.Attribute(attr=name), args=given, keywords=[]) if t[0] == "method" and name in _SAFE_METHODS:
                fewest, most, _ = _SAFE_METHODS[name]
                return fewest <= len(given) <= most and all(self.kind(x) == "str" for x in t[2])
        return False

    def arguments(self, st: _State, e: ast.Call, name: str, params: list[str]) -> dict[str, Val]:
        given = dict(zip(params, e.args))
        bad = any(isinstance(x, ast.Starred) for x in e.args) or len(e.args) > len(params)
        for k in e.keywords:
            bad |= k.arg is None or k.arg not in params or k.arg in given
            given[k.arg or ""] = k.value
        if bad or given.keys() != set(params):
            raise Unsupported(e, f"arguments do not match {name}({', '.join(params)})")
        found = {k: self.eval(st, x) for k, x in given.items()}
        return {k: found[k] for k in params}

    def call(self, st: _State, e: ast.Call) -> Val:
        self.calls += 1
        if self.calls > MAX_CALLS:
            raise Unsupported(e, "too many calls to follow")
        if isinstance(e.func, ast.Attribute):
            return self.method(st, e, e.func)
        if not isinstance(e.func, ast.Name) or e.func.id in self.locals:
            raise Unsupported(e, "only functions known by name can be called")
        name = e.func.id
        if name in self.proved:
            fn = self.proved[name]
            args = self.arguments(st, e, name, list(fn.params))
            for p, v in args.items():
                if v.secret and (fn.requires or not self.fits(v.term, fn.params[p])):
                    self.leak(e.lineno, v.secret, f"{name}() may refuse '{p}', and that tells something about")
            # About its own @secret parameters a proved function tells nothing, or only what its owner accepted.
            self.flow = frozenset().union(*(v.secret for p, v in args.items() if p not in fn.secrets))
            return Val(("proved", name, tuple(v.term for v in args.values())))
        if name in self.approved:
            return self.use(st, e, *self.approved[name])
        if name in self.module.helpers:
            node = self.module.helpers[name]
            args = self.arguments(st, e, name, [p.arg for p in node.args.args])
            results = self.body(node, _State(args, st.facts, st.hidden))
            if not results:
                raise Unsupported(e, f"{name}() never returns")
            value, facts = results[0]
            for v, f in results[1:]:
                value, facts = self.merge(value, v), facts & f
            st.facts |= facts
            self.flow = frozenset()  # what matters is in the value
            return value
        if name in _BUILTINS:
            vals = [self.eval(st, x) for x in e.args]
            if any(isinstance(x, ast.Starred) for x in e.args) or any(k.arg != "reverse" for k in e.keywords):
                raise Unsupported(e, f"{name}() takes plain arguments only")
            named = [self.eval(st, k.value).term for k in e.keywords]
            return Val(("call", name, tuple(v.term for v in vals), tuple(named)))
        raise Unsupported(e, f"'{name}' is not an approved interface, a proved function or a private function of this file")

    def method(self, st: _State, e: ast.Call, f: ast.Attribute) -> Val:
        if f.attr not in _METHODS:
            raise Unsupported(e, f"method .{f.attr}() is not allowed in a handler; use an approved interface")
        if any(k.arg is None for k in e.keywords) or any(isinstance(x, ast.Starred) for x in e.args):
            raise Unsupported(e, "* and ** are not allowed in a handler")
        table = self.table(f.value)
        if table is not None:
            if f.attr != "get" or e.keywords or len(e.args) not in (1, 2):
                raise Unsupported(e, "a constant dict can only be read by key")
            key = self.eval(st, e.args[0])
            return self.lookup(st, table, key, self.eval(st, e.args[1]) if len(e.args) == 2 else _constant(None))
        vals = [self.eval(st, x) for x in (f.value, *e.args)]
        named = tuple((k.arg, self.eval(st, k.value).term) for k in e.keywords)
        options = self.combine(vals, lambda s, xs: s.join(xs)) if f.attr == "join" and len(vals) == 2 else None
        return Val(("method", f.attr, tuple(v.term for v in vals), named), options)

    def use(self, st: _State, e: ast.Call, fn: Approved, interface: Interface) -> Val:
        args = self.arguments(st, e, fn.name, list(fn.params))
        where = self.stack[0]
        effect = Effect(e.lineno, fn.name, {}, [])
        if st.hidden:
            self.leak(e.lineno, st.hidden, f"whether {fn.name}() is called tells something about")
        for p, v in args.items():
            if (secret := v.secret - st.hidden) and p not in fn.secrets:
                self.leak(e.lineno, secret, f"'{p}' of {fn.name}() may not be secret, but tells something about")
        self.flow = frozenset()
        for p, type_ in fn.params.items():
            v = args[p]
            if type_ == "Fixed":
                if v.options is None:
                    origins = sorted(_origins(v.term))
                    self.problems.append(Problem(e.lineno, "untrusted-text", f"{where}: '{p}' of {fn.name}() must be one of a few "
                                                 "texts written in the code" + (f", but depends on {', '.join(origins)}" if origins else "")))
                elif not all(type(x) is str for x in v.options):
                    self.problems.append(Problem(e.lineno, "untrusted-text", f"{where}: '{p}' of {fn.name}() must be a text"))
                else:
                    effect.fixed[p] = sorted(v.options)
        for lam in fn.needs:
            for c in conditions(lam):
                text = ast.unparse(c)
                if self.satisfied(c, args, st.facts, interface):
                    effect.needs.append(text)
                else:
                    assert isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                    hint = "" if c.func.id == "comes_from" or c.func.id in self.specified else (
                        f"; '{c.func.id}' is not a specified function that this file defines or imports")
                    self.problems.append(Problem(e.lineno, "unchecked-access", f"{where}: {fn.name}() needs {text}, "
                                                 f"and that is not established on every way here{hint}"))
        if effect not in self.effects:
            self.effects.append(effect)
        # Numbered: calling it twice can give two different answers.
        return Val(("made", fn.name, tuple(v.term for v in args.values()), next(self.numbers)), None,
                   frozenset({f"{fn.name}()"} if "result" in fn.secrets else ()))

    def satisfied(self, c: ast.expr, args: dict[str, Val], facts: frozenset[Term], interface: Interface) -> bool:
        assert isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
        if c.func.id == "comes_from":
            assert isinstance(c.args[0], ast.Name) and isinstance(c.args[1], ast.Name)
            term = args[c.args[0].id].term
            return bool(term[0] == "made" and term[1] == c.args[1].id and self.approved_in(term[1], interface))
        return c.func.id in self.specified and any(
            truth and term[0] == "proved" and term[1] == c.func.id and len(term[2]) == len(c.args)
            and all(self.matches(p, t, args, interface) for p, t in zip(c.args, term[2]))
            for truth, term in facts)

    def approved_in(self, name: str, interface: Interface) -> bool:
        return self.approved[name][1] is interface

    def matches(self, pattern: ast.expr, term: Term, args: dict[str, Val], interface: Interface) -> bool:
        if isinstance(pattern, ast.Name):
            return bool(term == args[pattern.id].term)
        if isinstance(pattern, ast.Constant):
            return bool(term == _constant(pattern.value).term)
        assert isinstance(pattern, ast.Call) and isinstance(pattern.func, ast.Name)
        return bool(term[0] == "made" and term[1] == pattern.func.id and self.approved_in(term[1], interface)
                    and all(self.matches(p, t, args, interface) for p, t in zip(pattern.args, term[2])))


@dataclass
class Checked:
    """What is known about one handler."""
    id: str
    text: str
    effects: list[Effect] = field(default_factory=list)
    secrets: list[str] = field(default_factory=list)


def check_module(module: Module, wanted: Module, interfaces: dict[str, Interface],
                 others: dict[str, Module]) -> tuple[dict[str, Checked], list[Problem]]:
    """Check the handlers of one file against its specification."""
    out: dict[str, Checked] = {}
    problems: list[Problem] = []
    for name, required in wanted.handlers.items():
        handler = module.handlers.get(name)
        if handler is None:
            problems.append(Problem(1, "spec", f"{required.id}: handler '{name}' is missing"))
            continue
        if list(handler.params.items()) != list(required.params.items()):
            typed = ", ".join(f"{p}: {t}" for p, t in required.params.items())
            problems.append(Problem(handler.node.lineno, "spec", f"{required.id}: {name} must take ({typed})"))
            continue
        wants, has = required.node.returns, handler.node.returns
        assert wants and has
        if ast.unparse(wants) != ast.unparse(has):
            problems.append(Problem(handler.node.lineno, "spec", f"{required.id}: {name} must return {ast.unparse(wants)}"))
            continue
        try:
            checker = Checker(module, wanted.functions, interfaces, others)
        except Unsupported as e:
            return out, [*problems, Problem(e.line or 1, "unapproved", e.message)]
        checker.check(name, required.returns, required.secrets)
        problems += checker.problems
        out[name] = Checked(required.id, required.text, checker.effects, sorted(required.secrets))
    return out, list(dict.fromkeys(problems))


class _Plain(ast.NodeTransformer):
    """Annotations only: elsewhere such a name may mean something else."""

    def __init__(self, names: set[str]):
        self.names, self.inside = names, False

    def visit_Name(self, node: ast.Name) -> ast.AST:
        return ast.Name("str" if node.id == "Fixed" else "int", node.ctx) if self.inside and node.id in self.names else node

    def generic_visit(self, node: ast.AST) -> ast.AST:
        for key in ("annotation", "returns"):
            if isinstance(part := getattr(node, key, None), ast.expr):
                self.inside = True
                setattr(node, key, self.visit(part))
                self.inside = False
        return super().generic_visit(node)


def _imported(tree: ast.Module) -> set[str]:
    return {x.name for s in tree.body if isinstance(s, ast.ImportFrom) and s.module == "pdc" and not s.level for x in s.names}


def emit_interface(interface: Interface) -> bytes:
    """The owner's code without the marks that PDC reads."""
    tree = copy.deepcopy(interface.tree)
    tree.body = [s for s in tree.body if not (isinstance(s, ast.ImportFrom) and s.module == "pdc" and not s.level)]
    for s in tree.body:
        if isinstance(s, ast.FunctionDef) and s.name in interface.functions:
            s.decorator_list = []
    names = _imported(interface.tree) & {"Fixed", *INT_TYPES}
    return (ast.unparse(ast.fix_missing_locations(_Plain(names).visit(tree))) + "\n").encode()

