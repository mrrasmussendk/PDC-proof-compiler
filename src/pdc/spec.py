"""Prove that code is what a separately owned specification requires, and nothing else.

A specification file mirrors a source file, with `...` as the body of each function. The
implementer does not have to repeat or even see its properties: they are attached to the code
here and proved. Unless the owner says otherwise, a specification must allow exactly one result
per input. Proving it then fixes the code's behaviour for every input, bit for bit.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import sys
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Iterable

import z3

from . import values as V
from .diagnostics import Diagnostic, Unsupported
from .module import BUFFERS, Function, Module, parse
from .mutation import ambiguity, code_nodes, dependence
from .protection import weaknesses
from .effects import Interface, check_needs, is_interface, parse_interface
from .prover import Prover, Report, State, is_docstring
from .security import Suppression, scan


@dataclass
class Spec:
    root: Path
    modules: dict[str, Module] = field(default_factory=dict)
    contents: dict[str, bytes] = field(default_factory=dict)
    problems: list[Diagnostic] = field(default_factory=list)
    interfaces: dict[str, Interface] = field(default_factory=dict)  # by the name that code imports
    suppressions: list[Suppression] = field(default_factory=list)

    @property
    def sha256(self) -> str:
        parts = [f"{rel}\0{hashlib.sha256(data).hexdigest()}\n" for rel, data in sorted(self.contents.items())]
        return hashlib.sha256("".join(parts).encode()).hexdigest()


def _check_cases(module: Module, fn: Function, timeout_ms: int) -> list[tuple[int, str]]:
    """The examples a person can check by hand must agree with the formulas."""
    out = []
    for c in fn.cases:
        p = Prover(module, fn, timeout_ms)
        p.line = c.line
        st = State({}, [])
        try:
            env = {k: p.coerce(st, p.literal(st, v), fn.params[k], f"case argument '{k}'") for k, v in zip(fn.params, c.args)}
            for lam in fn.requires:
                p.prove(st, p.contract(st, lam, env), "spec", f"case breaks requires {ast.unparse(lam.body)}")
            env["result"] = p.coerce(st, p.literal(st, c.result), fn.returns, "case result")
            for r in fn.requirements:
                p.prove(st, p.contract(st, r.property, env), "spec", f"case contradicts {r.id}")
        except Unsupported as e:
            out.append((c.line, e.message))
        out += [(f.line, f.message) for f in p.report.failures]
    return out


def _check_function(module: Module, fn: Function, timeout_ms: int) -> list[tuple[int, str]]:
    line = fn.node.lineno
    if not fn.requirements:
        return [(line, "has no requirement")]
    p = Prover(module, fn, timeout_ms)
    st = State({}, [])
    try:
        p.entry = {k: p.fresh(st, k, t) for k, t in fn.params.items()}
        for lam in fn.requires:
            st.facts.append(p.contract(st, lam, p.entry))
        if p.report.failures:
            return [(f.line, f.message) for f in p.report.failures]
        if p.solver(st.facts).check() != z3.sat:
            return [(line, "no input satisfies its requires")]
        problems = _check_cases(module, fn, timeout_ms)
        if not fn.cases:
            problems.append((line, "needs a @case, so that a person can check the formulas against an example"))
        if fn.open_result is None and (example := ambiguity(module, fn, timeout_ms)):
            problems.append((line, f"does not fix the result: {example}. An implementer could choose; add a "
                                   "requirement, or accept it with @open_result(\"reason\")"))
        for lam in fn.costs:
            p.line = lam.lineno
            limit = p.limit(st, lam, p.entry)
            p.prove(st, V.compare(">=", limit, V.const(0)), "spec", "cost may be negative")
        problems += [(f.line, f.message) for f in p.report.failures]
        if fn.secrets:
            tells, example = dependence(module, fn, timeout_ms)
            if tells is not False and not fn.reveals:
                problems.append((line, "the result may tell something about the secret: " + (example or "the solver could not "
                                       "tell") + ". Accept it with @secret(..., reveals=\"what it tells\")"))
            elif tells is False and fn.reveals:
                problems.append((line, "the result tells nothing about the secrets; remove reveals"))
        elif fn.reveals:
            problems.append((line, "reveals without a secret"))
        return problems
    except Unsupported as e:
        return [(e.line or line, e.message)]


def load(root: Path, files: list[str], timeout_ms: int) -> Spec:
    spec = Spec(root)
    seen: dict[str, str] = {}
    for rel in (f for f in files if f.endswith(".py")):
        shown = (root / rel).as_posix()
        data = spec.contents[rel] = (root / rel).read_bytes()

        def report(line: int | None, message: str, path: str = shown) -> None:
            spec.problems.append(Diagnostic(path, line or 1, "spec", message))

        try:
            tree = ast.parse(data, shown)
            if is_interface(tree):
                name = dotted(rel)
                spec.interfaces[name], wrong = parse_interface(rel, name, tree)
                for line, message in wrong:
                    report(line, message)
                found, allowed = scan(data, tree, shown)
                spec.problems += found
                spec.suppressions += allowed
                continue
            module = parse(data, shown, spec=True)
        except (SyntaxError, ValueError, RecursionError) as e:
            report(getattr(e, "lineno", None), str(e))
            continue
        for problem in module.errors:
            report(problem.line, problem.message)
        for line, what in extra_code(module):
            report(line, f"{what} does not belong in a specification")
        spec.modules[rel] = module
        for fn in module.functions.values():
            for line, message in _check_function(module, fn, timeout_ms):
                report(line, f"{fn.name}: {message}")
            for r in fn.requirements:
                if r.id in seen:
                    report(r.line, f"requirement {r.id} is also defined in {seen[r.id]}")
                seen[r.id] = f"{shown}:{r.line}"
        for h in module.handlers.values():
            if h.id in seen:
                report(h.node.lineno, f"requirement {h.id} is also defined in {seen[h.id]}")
            seen[h.id] = f"{shown}:{h.node.lineno}"
    names = [name for i in spec.interfaces.values() for name in i.functions]
    names += [fn.name for m in spec.modules.values() for fn in m.functions.values()]
    needed = {n.id for i in spec.interfaces.values() for f in i.functions.values() for lam in f.needs
              for n in ast.walk(lam.body) if isinstance(n, ast.Name)} | {
        r for m in spec.modules.values() for h in m.handlers.values() for r in h.returns}
    if twice := sorted(n for n in needed if names.count(n) > 1):
        spec.problems.append(Diagnostic(root.as_posix(), 1, "spec", f"{', '.join(twice)}: more than one function has this "
                                        "name, so 'needs' or 'returns' would be ambiguous"))
    predicates = {fn.name: len(fn.params) for m in spec.modules.values() for fn in m.functions.values() if fn.returns == "bool"}
    for interface in spec.interfaces.values():
        spec.problems += [Diagnostic((root / interface.rel).as_posix(), line, "spec", message)
                          for line, message in check_needs(interface, predicates)]
    approved = {name for i in spec.interfaces.values() for name in i.functions}
    for rel, module in spec.modules.items():
        spec.problems += [Diagnostic((root / rel).as_posix(), h.node.lineno, "spec", f"{name}: '{r}' is not an approved function")
                          for name, h in module.handlers.items() for r in h.returns if r not in approved]
    if not seen and not spec.problems:
        spec.problems.append(Diagnostic(root.as_posix(), 1, "spec", "the specification has no requirements"))
    return spec


def dotted(rel: str) -> str:
    """The name under which a file is imported."""
    parts = list(PurePosixPath(rel).with_suffix("").parts)
    return ".".join(parts[:-1] if parts[-1] == "__init__" and len(parts) > 1 else parts)


def extra_code(module: Module, interfaces: Iterable[str] = ()) -> list[tuple[int, str]]:
    """Module-level statements that are not part of what is proved."""
    out = []
    for s in module.tree.body:
        if is_docstring(s) or isinstance(s, ast.ImportFrom) and s.module in ("pdc", "__future__") and not s.level:
            continue
        if module.handlers and isinstance(s, ast.ImportFrom) and (s.module or "") in interfaces and not s.level:
            continue
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if s.name in module.unverified:
                out.append((s.lineno, f"unverified function '{s.name}'"))
            continue
        targets = s.targets if isinstance(s, ast.Assign) else [s.target] if isinstance(s, ast.AnnAssign) else []
        if len(targets) == 1 and isinstance(targets[0], ast.Name) and targets[0].id in module.constants.keys() | module.texts.keys():
            continue
        out.append((s.lineno, f"module-level {type(s).__name__} statement"))
    return out


class _Inline(ast.NodeTransformer):
    """The specification's own constants, so that the code cannot redefine them."""

    def __init__(self, module: Module, lam: ast.Lambda):
        self.constants = module.constants
        self.bound = {n.id for n in ast.walk(lam) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id not in self.constants or node.id in self.bound:
            return node
        literal = ast.parse(repr(self.constants[node.id]), mode="eval").body
        for n in ast.walk(literal):
            ast.copy_location(n, node)
        return literal


def importable(spec: Spec) -> set[str]:
    return spec.interfaces.keys() | {dotted(rel) for rel in spec.modules}


def shadowed(spec: Spec, files: list[str]) -> list[tuple[str, str]]:
    """Files that Python would import instead of what a handler asked for."""
    names = importable(spec)
    out = [(rel, f"'{name}' is also the name of a Python library module")
           for rel, name in [*((i.rel, n) for n, i in spec.interfaces.items()), *((r, dotted(r)) for r in spec.modules)]
           if any(m.handlers for m in spec.modules.values()) and name.split(".")[0] in sys.stdlib_module_names]
    own = {**{i.rel: n for n, i in spec.interfaces.items()}, **{rel: dotted(rel) for rel in spec.modules}}
    for rel in sorted({*files, *own}):
        parts = rel.removesuffix("/__init__.py").split("/")
        name = ".".join([*parts[:-1], parts[-1].split(".")[0]])
        if any(rel != r and (n == name or n.startswith(name + ".") and not rel.endswith("/__init__.py"))
               for r, n in own.items()) or rel in files and rel in {i.rel for i in spec.interfaces.values()}:
            out.append((rel, "would be imported instead of a file that the specification names"))
    return out


def called_by_handlers(module: Module) -> list[str]:
    """Proved functions that handlers call."""
    nodes = [*(h.node for h in module.handlers.values()), *module.helpers.values()]
    return sorted({n.func.id for f in nodes for n in ast.walk(f) if isinstance(n, ast.Call)
                   and isinstance(n.func, ast.Name)} & module.functions.keys())


def attach(spec: Spec, rel: str, module: Module, shown: str) -> list[Diagnostic]:
    """Add the specification of one file to its code, before proving. Reports what is missing or extra."""
    out = [Diagnostic(shown, line, "beyond-spec", f"{what} cannot be proved") for line, what in extra_code(module, importable(spec))]
    wanted = spec.modules[rel].functions if rel in spec.modules else {}
    for name, required in wanted.items():
        fn = module.functions.get(name)
        ids = ", ".join(r.id for r in required.requirements)
        if fn is None:
            out.append(Diagnostic(shown, 1, "spec", f"{ids}: function '{name}' is missing or not verified"))
            continue
        if list(fn.params) != list(required.params):
            out.append(Diagnostic(shown, fn.node.lineno, "spec",
                                  f"{ids}: {name} must take ({', '.join(required.params)})"))
            continue
        for r in required.requirements:
            lam = _Inline(spec.modules[rel], r.property).visit(copy.deepcopy(r.property))
            lam.pdc_label = f"requirement {r.id} ({r.text})"
            fn.ensures.append(lam)
        fn.costs += [_Inline(spec.modules[rel], lam).visit(copy.deepcopy(lam)) for lam in required.costs]
        fn.cases = [*required.cases, *fn.cases]  # first, so that a repeat counts against the code

    calls = {name: {n.func.id for n in ast.walk(fn.node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
             & module.functions.keys() for name, fn in module.functions.items()}
    reached, todo = set(), [n for n in wanted if n in calls] + called_by_handlers(module)
    while todo:
        name = todo.pop()
        if name not in reached:
            reached.add(name)
            todo += calls[name]
    for name, fn in module.functions.items():
        if name not in reached:
            out.append(Diagnostic(shown, fn.node.lineno, "beyond-spec", f"no requirement asks for '{name}'"))
        elif name not in wanted and not name.startswith("_"):
            out.append(Diagnostic(shown, fn.node.lineno, "beyond-spec",
                                  f"helper '{name}' is callable from outside; name it '_{name}'"))
    return out


def conform(spec: Spec, rel: str, module: Module, shown: str, timeout_ms: int, proofs: list[Report]) -> list[Diagnostic]:
    """After proving: the code accepts all it must accept, and does not leak secrets."""
    out = []
    for name, required in (spec.modules[rel].functions if rel in spec.modules else {}).items():
        fn = module.functions.get(name)
        if fn is None or list(fn.params) != list(required.params):
            continue
        proof = Report(name, fn.node.lineno)
        proofs.append(proof)
        if required.open_result is None:
            ambiguity(spec.modules[rel], required, timeout_ms, proof)  # its answer was checked by load
        out += [Diagnostic(shown, fn.node.lineno, "spec", f"{name}: differs from the specification: {p}")
                for p in weaknesses(spec.modules[rel], required, module, fn, timeout_ms, proof)]
        out += [Diagnostic(shown, line, "secret", f"{name}: {message}")
                for line, message in sorted(leaks(module, fn, frozenset(required.secrets), set()))]
    return out


def leaks(module: Module, fn: Function, secrets: frozenset[str],
          seen: set[tuple[str, frozenset[str]]]) -> set[tuple[int, str]]:
    """Places where a secret decides which operations run. Conservative: never misses one in the subset."""
    if not secrets or (fn.name, secrets) in seen:
        return set()
    seen.add((fn.name, secrets))
    tainted = set(secrets)

    def is_secret(*nodes: ast.AST | None) -> bool:
        """The length of a secret buffer counts as public, its content does not."""
        todo = [x for x in nodes if x]
        while todo:
            n = todo.pop()
            if isinstance(n, ast.Name) and n.id in tainted:
                return True
            if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "len"
                    and len(n.args) == 1 and isinstance(n.args[0], ast.Name)):
                todo += ast.iter_child_nodes(n)
        return False

    def targets(t: ast.AST) -> set[str]:
        if isinstance(t, ast.Subscript):
            return targets(t.value)
        return {n.id for n in ast.walk(t) if isinstance(n, ast.Name)}

    def is_buffer(e: ast.AST) -> bool:
        return (isinstance(e, ast.Name) and e.id in buffers or isinstance(e, ast.IfExp) and is_buffer(e.body)
                or isinstance(e, ast.Subscript) and isinstance(e.slice, ast.Slice)
                or isinstance(e, ast.Constant) and isinstance(e.value, bytes)
                or isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and (
                    e.func.id in BUFFERS or e.func.id in module.functions
                    and module.functions[e.func.id].returns == "bytes"))

    nodes = list(code_nodes(fn.node))
    buffers = {p for p, t in fn.params.items() if t == "bytes"}
    buffers |= {name for name, value in module.constants.items() if isinstance(value, bytes)}
    for _ in nodes:
        found = {x for n in nodes if isinstance(n, ast.Assign) and is_buffer(n.value) for t in n.targets
                 for x in targets(t)}
        found |= {n.target.id for n in nodes if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
                  and isinstance(n.annotation, ast.Name) and n.annotation.id in BUFFERS}
        found |= {x for n in nodes if isinstance(n, ast.Assign) and isinstance(n.value, ast.Tuple)
                  and any(map(is_buffer, n.value.elts)) for t in n.targets for x in targets(t)}
        if found <= buffers:
            break
        buffers |= found
    size = -1
    while size != len(tainted):
        size = len(tainted)
        for n in nodes:
            if isinstance(n, ast.Assign) and is_secret(n.value):
                tainted |= {name for x in n.targets for name in targets(x)}
            elif isinstance(n, (ast.AnnAssign, ast.AugAssign)) and is_secret(n.value):
                tainted |= targets(n.target)

    out: set[tuple[int, str]] = set()
    guards = [n for lam in fn.requires for n in ast.walk(lam.body)]
    for n in [*nodes, *guards]:
        what = None
        if isinstance(n, (ast.If, ast.While, ast.IfExp)) and is_secret(n.test):
            what = "a branch or loop depends on a secret"
        elif isinstance(n, ast.For) and is_secret(n.iter):
            what = "the number of iterations depends on a secret"
        elif isinstance(n, ast.BoolOp) and is_secret(*n.values[:-1]):
            what = "'and'/'or' skips work depending on a secret; use & or |"
        elif isinstance(n, ast.Compare) and len(n.ops) > 1 and is_secret(n):
            what = "a chained comparison skips work depending on a secret"
        elif isinstance(n, ast.Compare) and is_secret(n) and any(map(is_buffer, (n.left, *n.comparators))):
            what = "comparing buffers stops at the first difference; combine all bytes with ^ and | instead"
        elif isinstance(n, ast.Subscript) and is_secret(n.slice):
            what = "a secret chooses which memory is touched"
        elif isinstance(n, ast.GeneratorExp) and is_secret(n):
            what = "all(...) stops early depending on a secret"
        elif isinstance(n, (ast.BinOp, ast.AugAssign)):
            left, right = (n.left, n.right) if isinstance(n, ast.BinOp) else (n.target, n.value)
            if isinstance(n.op, (ast.FloorDiv, ast.Mod)) and is_secret(left, right):
                what = "division time depends on a secret"
            elif isinstance(n.op, (ast.LShift, ast.RShift)) and is_secret(right):
                what = "a shift amount depends on a secret"
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and is_secret(*n.args, *n.keywords):
            if n.func.id in ("min", "max", "abs", "bytes", "bytearray") and not all(map(is_buffer, n.args)):
                what = f"the work of {n.func.id}() depends on a secret"
            elif (callee := module.functions.get(n.func.id)) is not None:
                given = [*zip(callee.params, n.args), *((k.arg, k.value) for k in n.keywords)]
                passed = frozenset(name for name, value in given if name and is_secret(value))
                out |= leaks(module, callee, passed, seen)
        if what:
            out.add((getattr(n, "lineno", fn.node.lineno), what))
    return out
