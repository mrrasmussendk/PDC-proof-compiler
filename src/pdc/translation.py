"""Translation validation: check the emitted bytes against the source that was proved.

This shares no code with emit.py on purpose. It re-parses what will actually be shipped and
accepts only the differences that cannot change a proved function: removed contracts, removed
(proved) asserts, simplified annotations, and guards that reject inputs outside the theorem.
"""

from __future__ import annotations

import ast

from .module import Function, Module, unknown_parts
from .prover import is_docstring, loop_marker
from .values import INT_TYPES


class Mismatch(Exception):
    pass


def _same(a: ast.AST | None, b: ast.AST | None) -> bool:
    if a is None or b is None:
        return a is b
    return ast.dump(a) == ast.dump(b)


def _need(condition: bool, where: str) -> None:
    if not condition:
        raise Mismatch(f"compiled code differs from the proved source: {where}")


def _annotation(node: ast.expr | None, type_: str, where: str) -> None:
    want = "int" if type_ in INT_TYPES else type_
    _need(isinstance(node, ast.Name) and node.id == want, where)


def _body(source: list[ast.stmt], output: list[ast.stmt], where: str) -> None:
    kept = [s for s in source if not loop_marker(s) and not isinstance(s, ast.Assert)]
    if not kept:
        _need(len(output) == 1 and isinstance(output[0], ast.Pass), where)
        return
    _need(len(kept) == len(output), where)
    for s, o in zip(kept, output):
        here = f"{where}, source line {s.lineno}"
        _need(type(s) is type(o), here)
        if isinstance(s, ast.If) and isinstance(o, ast.If):
            _need(_same(s.test, o.test), here)
            _body(s.body, o.body, here)
            _need(bool(s.orelse) == bool(o.orelse) or not o.orelse and all(
                isinstance(x, ast.Assert) for x in s.orelse), here)
            if o.orelse:
                _body(s.orelse, o.orelse, here)
        elif isinstance(s, ast.While) and isinstance(o, ast.While):
            _need(_same(s.test, o.test) and not s.orelse and not o.orelse, here)
            _body(s.body, o.body, here)
        elif isinstance(s, ast.For) and isinstance(o, ast.For):
            _need(_same(s.target, o.target) and _same(s.iter, o.iter) and not s.orelse and not o.orelse, here)
            _body(s.body, o.body, here)
        elif isinstance(s, ast.AnnAssign) and isinstance(o, ast.AnnAssign):
            assert isinstance(s.annotation, ast.Name)
            _annotation(o.annotation, s.annotation.id, here)
            _need(_same(s.target, o.target) and _same(s.value, o.value), here)
        else:
            _need(_same(s, o), here)


def _expected_guards(module: Module, name: str) -> list[ast.expr]:
    fn = module.functions.get(name) or module.handlers[name]
    tests = []
    for p, t in fn.params.items():
        text = f"type({p}) is not {t}"
        if t in INT_TYPES:
            lo, hi = INT_TYPES[t]
            text = f"type({p}) is not int or not ({lo} <= {p} <= {hi})"
        tests.append(ast.parse(text, mode="eval").body)
    return [*tests, *(ast.UnaryOp(ast.Not(), lam.body) for lam in getattr(fn, "requires", ()))]


def _function(module: Module, s: ast.FunctionDef, o: ast.FunctionDef) -> None:
    where = f"function {s.name}"
    handler = module.handlers.get(s.name)
    fn, a = handler or module.functions[s.name], o.args
    _need(not unknown_parts(s) and not unknown_parts(o), where)
    _need(o.name == s.name and not o.decorator_list, where)
    _need(not (a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs or a.defaults), where)
    _need([p.arg for p in a.args] == list(fn.params), where)
    for p in a.args:
        _annotation(p.annotation, fn.params[p.arg], where)
    if isinstance(fn, Function):
        _annotation(o.returns, fn.returns, where)
    elif isinstance(s.returns, ast.Name):
        _annotation(o.returns, s.returns.id, where)
    else:
        _need(_same(s.returns, o.returns), where)

    source, output = list(s.body), list(o.body)
    if is_docstring(source[0]):
        _need(bool(output) and _same(source.pop(0), output.pop(0)), where)
    for want in _expected_guards(module, s.name):
        _need(bool(output), where)
        g = output.pop(0)
        _need(isinstance(g, ast.If) and _same(g.test, want) and not g.orelse and len(g.body) == 1
              and isinstance(r := g.body[0], ast.Raise) and r.cause is None
              and isinstance(e := r.exc, ast.Call) and isinstance(e.func, ast.Name)
              and e.func.id == "ValueError" and not e.keywords
              and len(e.args) == 1 and isinstance(e.args[0], ast.Constant), f"{where}, entry guards")
    if handler:  # nothing in it was proved away, so nothing may be missing
        _need(len(source) == len(output) and all(map(_same, source, output)), where)
    else:
        _body(source, output, where)


def validate(module: Module, source: bytes, output: bytes) -> str | None:
    """Return why output is not a faithful compilation, or None if it is."""
    if not module.functions and not module.handlers:
        return None if output == source else "unverified module was changed"
    try:
        out = list(ast.parse(output).body)
        for s in module.tree.body:
            if isinstance(s, ast.ImportFrom) and s.module == "pdc" and not s.level:
                if out and isinstance(o := out[0], ast.ImportFrom) and o.module == "pdc" and not o.level:
                    _need({(x.name, x.asname) for x in o.names} <= {(x.name, x.asname) for x in s.names},
                          "pdc import")
                    out.pop(0)
                continue
            _need(bool(out), f"source line {s.lineno} is missing")
            o2 = out.pop(0)
            if isinstance(s, ast.FunctionDef) and s.name in module.functions.keys() | module.handlers.keys():
                _need(isinstance(o2, ast.FunctionDef), f"function {s.name}")
                assert isinstance(o2, ast.FunctionDef)
                _function(module, s, o2)
            else:
                _need(_same(s, o2), f"source line {s.lineno}")
        _need(not out, "extra code at the end")
    except (Mismatch, SyntaxError, ValueError) as e:
        return str(e)
    return None
