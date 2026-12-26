"""Front end: find the functions to verify and make sure their names mean what they say."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Iterator

from . import __all__ as PDC_NAMES
from .diagnostics import Unsupported
from .values import INT_TYPES

SPEC_ONLY = {"requirement", "secret", "open_result"}
CONTRACTS = {"requires", "ensures", "case", "verify"} | SPEC_ONLY
LOOP_MARKERS = {"invariant", "decreases"}
# Builtins the prover interprets or the emitted guards rely on.
TRUSTED_BUILTINS = {"abs", "min", "max", "int", "bool", "range", "type", "ValueError",
                    "len", "bytes", "bytearray", "all"}
BUFFERS = {"bytes", "bytearray"}
Literal = int | bool | bytes


@dataclass
class Case:
    line: int
    args: list[Literal]
    result: Literal


@dataclass
class Requirement:
    id: str
    text: str
    property: ast.Lambda
    line: int


@dataclass
class Function:
    node: ast.FunctionDef
    params: dict[str, str]
    returns: str
    requires: list[ast.Lambda] = field(default_factory=list)
    ensures: list[ast.Lambda] = field(default_factory=list)
    cases: list[Case] = field(default_factory=list)
    locals: set[str] = field(default_factory=set)
    # Specification files only:
    requirements: list[Requirement] = field(default_factory=list)
    secrets: set[str] = field(default_factory=set)
    open_result: str | None = None

    @property
    def name(self) -> str:
        return self.node.name


@dataclass
class Module:
    tree: ast.Module
    functions: dict[str, Function]
    constants: dict[str, Literal]
    unverified: list[str]
    errors: list[Unsupported]


def type_name(annotation: ast.expr | None, what: str, where: ast.AST, local: bool = False) -> str:
    if isinstance(annotation, ast.Name) and annotation.id in {*INT_TYPES, "bool", "bytes"}:
        return annotation.id
    if isinstance(annotation, ast.Name) and annotation.id == "bytearray":
        if local:
            return annotation.id
        raise Unsupported(annotation, f"{what}: a bytearray could be changed from outside; use bytes")
    if isinstance(annotation, ast.Name) and annotation.id == "int":
        raise Unsupported(annotation, f"{what}: plain int has no width; use e.g. u32 or i64")
    raise Unsupported(annotation or where,
                      f"{what} needs a type: bool, bytes, " + ", ".join(sorted(INT_TYPES)))


def _names(node: ast.AST | None) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} if node else set()


def _bindings(nodes: list[ast.stmt]) -> Iterator[str]:
    """Every binding of a name at module scope, conservatively."""
    todo: list[ast.AST] = list(nodes)
    while todo:
        n = todo.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield n.name
            todo += n.decorator_list
            if isinstance(n, ast.ClassDef):
                todo += [*n.bases, *n.keywords]
            else:
                a = n.args
                todo += [d for d in (*a.defaults, *a.kw_defaults, n.returns) if d]
                todo += [p.annotation for p in (*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg)
                         if p and p.annotation]
            continue
        if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
            yield n.id
        elif isinstance(n, ast.alias):
            yield (n.asname or n.name).split(".")[0]
        elif isinstance(n, ast.ExceptHandler) and n.name:
            yield n.name
        elif isinstance(n, (ast.MatchAs, ast.MatchStar)) and n.name:
            yield n.name
        elif isinstance(n, ast.MatchMapping) and n.rest:
            yield n.rest
        todo += ast.iter_child_nodes(n)


def _literal(node: ast.expr) -> Literal:
    try:
        value = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        value = None
    if type(value) not in (int, bool, bytes):
        raise Unsupported(node, "expected an integer, bool or bytes literal")
    return value  # type: ignore[return-value]


def _contract_lambda(lam: ast.expr, name: str, fn: Function) -> ast.Lambda:
    if not isinstance(lam, ast.Lambda):
        raise Unsupported(lam, f"{name} needs a lambda")
    la = lam.args
    if la.vararg or la.kwarg or la.kwonlyargs or la.posonlyargs or la.defaults:
        raise Unsupported(lam, "contract lambdas take plain parameters only")
    bound = {p.arg for p in la.args}
    unknown = bound - set(fn.params) - (set() if name == "requires" else {"result"})
    if unknown:
        raise Unsupported(lam, f"{name}: unknown parameter(s) {', '.join(sorted(unknown))}")
    bound |= {n.id for n in ast.walk(lam.body) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    hidden = (_names(lam.body) - bound) & (fn.locals | {"result"})
    if hidden:
        raise Unsupported(lam, f"{name}: add {', '.join(sorted(hidden))} to the lambda's parameters")
    return lam


def _texts(d: ast.Call, args: list[ast.expr]) -> list[str]:
    found = [a.value.strip() for a in args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
    if d.keywords or not args or len(found) != len(args) or not all(found):
        raise Unsupported(d, "expected non-empty string literals")
    return found


def _parse_spec_decorator(fn: Function, d: ast.Call, name: str) -> None:
    if name == "requirement":
        if len(d.args) != 3:
            raise Unsupported(d, "requirement takes an ID, a description and a lambda")
        id_, text = _texts(d, d.args[:2])
        if not re.fullmatch(r"[A-Z][A-Z0-9-]*", id_):
            raise Unsupported(d, f"requirement ID '{id_}' must be capitals, digits and hyphens")
        lam = _contract_lambda(d.args[2], name, fn)
        fn.requirements.append(Requirement(id_, " ".join(text.split()), lam, d.lineno))
        fn.ensures.append(lam)
    elif name == "secret":
        given = set(_texts(d, d.args))
        if given - set(fn.params):
            raise Unsupported(d, f"secret: unknown parameter(s) {', '.join(sorted(given - set(fn.params)))}")
        fn.secrets |= given
    else:
        fn.open_result = " ".join(_texts(d, d.args))


def unknown_parts(node: ast.FunctionDef) -> list[str]:
    """Parts of a function that are not modelled, such as type parameters or whatever a later Python adds."""
    known = {"name", "args", "body", "decorator_list", "returns", "type_comment"}
    return [k for k, v in ast.iter_fields(node) if k not in known and v]


def _parse_function(node: ast.FunctionDef, spec: bool = False) -> Function:
    if parts := unknown_parts(node):
        raise Unsupported(node, f"verified functions cannot have {', '.join(parts)}")
    a = node.args
    if a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs or a.defaults:
        raise Unsupported(node, "verified functions take plain parameters only "
                                "(no defaults, *args or keyword-only)")
    params = {p.arg: type_name(p.annotation, f"parameter '{p.arg}'", p) for p in a.args}
    fn = Function(node, params, type_name(node.returns, "return value", node))
    fn.locals = set(params) | {n.id for s in node.body for n in ast.walk(s)
                               if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    reserved = fn.locals & (TRUSTED_BUILTINS | set(PDC_NAMES) | {"result"})
    if reserved:
        raise Unsupported(node, f"reserved name used as a variable: {', '.join(sorted(reserved))}")

    for d in node.decorator_list:
        if isinstance(d, ast.Name) and d.id == "verify":
            continue
        name = d.func.id if isinstance(d, ast.Call) and isinstance(d.func, ast.Name) else None
        if spec and isinstance(d, ast.Call) and name in SPEC_ONLY:
            _parse_spec_decorator(fn, d, name)
            continue
        if name in SPEC_ONLY:
            raise Unsupported(d, f"{name} belongs in the specification, not in the code")
        if spec and name == "ensures":
            raise Unsupported(d, "use requirement(ID, text, lambda) in a specification")
        if not isinstance(d, ast.Call) or name not in {"requires", "ensures", "case"}:
            raise Unsupported(d, "verified functions cannot have other decorators: "
                                 "they could change what the function does")
        if name == "case":
            if len(d.args) != len(params) or [k.arg for k in d.keywords] != ["result"]:
                raise Unsupported(d, f"case needs {len(params)} positional argument(s) and result=")
            fn.cases.append(Case(d.lineno, [_literal(x) for x in d.args],
                                 _literal(d.keywords[0].value)))
            continue
        if len(d.args) != 1 or d.keywords:
            raise Unsupported(d, f"{name} takes exactly one lambda")
        lam = _contract_lambda(d.args[0], name, fn)
        (fn.requires if name == "requires" else fn.ensures).append(lam)
    if spec:
        body = node.body[1:] if isinstance(node.body[0], ast.Expr) and ast.get_docstring(node) else node.body
        if [ast.unparse(x) for x in body] != ["..."]:
            raise Unsupported(node, "the body of a function in a specification is just '...'")
    return fn


def parse(source: bytes, path: str, spec: bool = False, required: frozenset[str] = frozenset()) -> Module:
    """Raises SyntaxError or ValueError when the source cannot be parsed.

    Functions named in required are verified even without a contract or a pdc type.
    """
    tree = ast.parse(source, path)
    errors: list[Unsupported] = []
    imported: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import) and any(x.name.split(".")[0] == "pdc" for x in n.names):
            errors.append(Unsupported(n, "write 'from pdc import ...' so contracts are recognised"))
        if isinstance(n, ast.ImportFrom) and not n.level and (n.module or "").split(".")[0] == "pdc":
            bad = [x.name for x in n.names if x.asname or x.name not in PDC_NAMES]
            if bad or n not in tree.body or n.module != "pdc":
                errors.append(Unsupported(n, "import pdc names at the top level, directly from "
                                             "'pdc', without 'as' or '*'"))
            imported |= {x.name for x in n.names}

    functions: dict[str, Function] = {}
    unverified: list[str] = []
    owned: set[ast.AST] = set()  # nodes in which contract names are legitimate
    for f in ast.walk(tree):
        if not isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        used = set().union(*(_names(d) for d in f.decorator_list)) & CONTRACTS & imported
        annotations = [p.annotation for p in (*f.args.posonlyargs, *f.args.args, *f.args.kwonlyargs)]
        typed = set().union(*(_names(x) for x in (*annotations, f.returns))) & set(INT_TYPES) & imported
        top_level = f in tree.body and isinstance(f, ast.FunctionDef)
        if not used and not (top_level and (typed or f.name in required or spec)):
            unverified.append(f.name)
            continue
        owned.update(ast.walk(f))
        if not top_level:
            errors.append(Unsupported(f, f"'{f.name}': only top-level, non-async functions can be verified"))
            continue
        assert isinstance(f, ast.FunctionDef)
        foreign = _names(f) & set(PDC_NAMES) - imported
        if foreign:
            errors.append(Unsupported(f, f"'{f.name}': import {', '.join(sorted(foreign))} from pdc"))
            continue
        try:
            functions[f.name] = _parse_function(f, spec)
        except Unsupported as e:
            errors.append(e)
    for n in ast.walk(tree):
        if (isinstance(n, ast.Name) and n not in owned
                and n.id in (CONTRACTS | LOOP_MARKERS) & imported):
            errors.append(Unsupported(n, f"'{n.id}' has no effect here: this code is not verified"))

    bound = list(_bindings(tree.body))
    bound += [x for n in ast.walk(tree) if isinstance(n, ast.Global) for x in n.names]
    counts = {x: bound.count(x) for x in set(bound)}
    constants: dict[str, Literal] = {}
    for s in tree.body:
        target = s.targets[0] if isinstance(s, ast.Assign) and len(s.targets) == 1 else (
            s.target if isinstance(s, ast.AnnAssign) else None)
        value = s.value if isinstance(s, (ast.Assign, ast.AnnAssign)) else None
        if isinstance(s, ast.AnnAssign) and not (isinstance(s.annotation, ast.Name) and s.annotation.id in
                                                 {*(set(INT_TYPES) & imported), "int", "bool", "bytes"}):
            continue  # an annotation is code that runs on import
        if isinstance(target, ast.Name) and value is not None and counts[target.id] == 1:
            try:
                constants[target.id] = _literal(value)
            except Unsupported:
                pass

    if functions:
        if "*" in counts:
            errors.append(Unsupported(None, "star imports could replace verified names"))
        for name in sorted(counts):
            if name.startswith("__") and name.endswith("__") and name not in ("__all__", "__version__", "__author__"):
                errors.append(Unsupported(None, f"'{name}' has a special meaning to Python; do not redefine it"))
            limit = 0 if name in TRUSTED_BUILTINS else 1
            if name in functions or name in imported or name in TRUSTED_BUILTINS:
                if counts[name] > limit:
                    errors.append(Unsupported(None, f"'{name}' is redefined in this module, "
                                                    "so the proof would not describe what runs"))
    return Module(tree, functions, constants, unverified, errors)
