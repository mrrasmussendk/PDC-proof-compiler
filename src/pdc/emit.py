"""Back end: erase what was proved, keep a guard where unverified callers come in."""

from __future__ import annotations

import ast
import copy

from .module import Function, Handler, Module
from .prover import is_docstring, loop_marker
from .values import INT_TYPES


class Eraser(ast.NodeTransformer):
    def visit_Expr(self, node: ast.Expr) -> ast.AST | None:
        return None if loop_marker(node) else node

    def visit_Assert(self, node: ast.Assert) -> None:
        return None

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
        node.annotation = _plain(node.annotation)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        return self._fill(node)

    def _fill(self, node: ast.stmt) -> ast.AST:
        self.generic_visit(node)
        if not node.body:  # type: ignore[attr-defined]
            node.body = [ast.Pass()]  # type: ignore[attr-defined]
        return node

    visit_If = visit_While = visit_For = _fill


def _plain(annotation: ast.expr | None) -> ast.expr:
    assert isinstance(annotation, ast.Name)
    return ast.Name("int" if annotation.id in INT_TYPES else annotation.id, ast.Load())


def _guards(fn: Function | Handler) -> list[ast.stmt]:
    lines = []
    for p, t in fn.params.items():
        if t not in INT_TYPES:
            lines.append((f"type({p}) is not {t}", f"{p} must be {t}"))
        else:
            lo, hi = INT_TYPES[t]
            lines.append((f"type({p}) is not int or not {lo} <= {p} <= {hi}", f"{p} must be {t}"))
    for lam in fn.requires if isinstance(fn, Function) else ():
        text = ast.unparse(lam.body)
        lines.append((f"not ({text})", f"requires {text}"))
    source = "\n".join(f"if {test}:\n    raise ValueError({f'{fn.name}: {message}'!r})" for test, message in lines)
    return ast.parse(source).body


def emit(module: Module, source: bytes) -> bytes:
    """Return the compiled module. Modules with nothing verified are passed through unchanged."""
    if not module.functions and not module.handlers:
        return source
    tree = copy.deepcopy(module.tree)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in module.functions:
            for p in node.args.args:
                p.annotation = _plain(p.annotation)
            node.returns = _plain(node.returns)
            node.decorator_list = []
            doc = [node.body[0]] if is_docstring(node.body[0]) else []
            body = [r for s in node.body[len(doc):] if (r := Eraser().visit(s)) is not None]
            node.body = [*doc, *_guards(module.functions[node.name]), *body]
        elif isinstance(node, ast.FunctionDef) and node.name in module.handlers:
            for p in node.args.args:
                p.annotation = _plain(p.annotation)
            if isinstance(node.returns, ast.Name):
                node.returns = _plain(node.returns)
            start = 1 if is_docstring(node.body[0]) else 0
            node.body[start:start] = _guards(module.handlers[node.name])

    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    body = []
    for s in tree.body:
        if isinstance(s, ast.ImportFrom) and s.module == "pdc" and not s.level:
            s.names = [a for a in s.names if a.name in used]
            if not s.names:
                continue
        body.append(s)
    tree.body = body
    return (ast.unparse(ast.fix_missing_locations(tree)) + "\n").encode()
