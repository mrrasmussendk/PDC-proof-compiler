"""The gate: parse, scan, prove, emit, run cases, and only then publish an artifact."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import tokenize
from dataclasses import asdict, dataclass, field
from importlib.metadata import version
from pathlib import Path

import z3

from . import __version__
from .diagnostics import Diagnostic
from .effects import Checked, check_module, emit_interface
from .emit import emit
from .module import TRUSTED_BUILTINS, Case, Module, parse
from .mutation import Strength, strength
from .protection import BaseError, compare, read_base
from .prover import Report, prove_module
from .required import Required, Unit, analyse, double_coverage, test_file
from .replay import proof_file, replay, solvers, spec_proof_file
from .security import Suppression, scan, scan_file
from .spec import Spec, attach, conform, dotted, extra_code, load, shadowed
from .translation import validate

MANIFEST = "pdc-manifest.json"
PROOFS = "pdc-proof"

# Runs inside a child process against the *compiled* files.
_CASE_RUNNER = """
import ast, importlib, json, sys
root, module, spec, out = sys.argv[1:]
sys.path.insert(0, root)
mod = importlib.import_module(module)
failures = []
for name, line, args, want in ast.literal_eval(spec):
    try:
        got = getattr(mod, name)(*args)
        if type(got) is not type(want) or got != want:
            failures.append([line, f"{name}{tuple(args)} returned {got!r}, expected {want!r}"])
    except Exception as e:
        failures.append([line, f"{name}{tuple(args)} raised {type(e).__name__}: {e}"])
with open(out, "w") as f:
    json.dump(failures, f)
"""


class UsageError(Exception):
    pass


@dataclass
class Result:
    diagnostics: list[Diagnostic] = field(default_factory=list)
    suppressions: list[Suppression] = field(default_factory=list)
    verified: dict[str, dict[str, int]] = field(default_factory=dict)  # path -> function -> obligations
    unverified: dict[str, list[str]] = field(default_factory=dict)
    cases: int = 0
    outputs: dict[str, bytes] = field(default_factory=dict)
    sources: dict[str, bytes] = field(default_factory=dict)
    spec: Spec | None = None
    handlers: dict[str, dict[str, Checked]] = field(default_factory=dict)
    required: dict[str, Required] = field(default_factory=dict)
    modules: dict[str, Module] = field(default_factory=dict)
    unchecked: list[str] = field(default_factory=list)  # files that are not Python
    base: str | None = None  # commit whose contracts were protected
    protected: int = 0
    approved: list[str] = field(default_factory=list)
    proofs: dict[str, tuple[bytes, int]] = field(default_factory=dict)  # path -> SMT-LIB, obligations

    @property
    def ok(self) -> bool:
        return not self.diagnostics


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def collect(target: Path) -> tuple[Path, list[str]]:
    if target.is_file():
        return target.parent, [target.name]
    if not target.is_dir():
        raise UsageError(f"{target} does not exist")
    files = []
    for folder, dirs, names in os.walk(target):
        here = Path(folder)
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "__pycache__"
                         and not (here / d / "pyvenv.cfg").exists())
        for name in (*dirs, *names):
            if (here / name).is_symlink():
                raise UsageError(f"{here / name}: symlinks are not supported")
            if any(ord(c) < 32 or ord(c) == 127 for c in name):
                raise UsageError(f"{here / name}: control characters in file names are not supported".encode(
                    "unicode_escape").decode())
        files += [(here / n).relative_to(target).as_posix() for n in names if not n.startswith(".")]
    if not any(f.endswith(".py") for f in files):
        raise UsageError(f"no Python files in {target}")
    return target, sorted(files)


def run_cases(root: Path, rel: str, module: Module, shown: str, timeout_s: int) -> tuple[int, list[Diagnostic]]:
    spec = [[f.name, c.line, c.args, c.result] for f in module.functions.values() for c in f.cases]
    if not spec:
        return 0, []
    first = next(c.line for f in module.functions.values() for c in f.cases)
    parts = list(Path(rel).with_suffix("").parts)
    if parts[-1] == "__init__" and len(parts) > 1:
        parts.pop()
    if not all(p.isidentifier() for p in parts):
        return 0, [Diagnostic(shown, first, "case", "file name is not importable, so its cases cannot run")]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "result.json"
        try:
            done = subprocess.run(
                [sys.executable, "-B", "-c", _CASE_RUNNER, str(root), ".".join(parts), repr(spec), str(out)],
                cwd=tmp, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return 0, [Diagnostic(shown, first, "case", f"cases did not finish in {timeout_s} s")]
        if done.returncode or not out.exists():
            last = (done.stderr.strip().splitlines() or ["module exited early"])[-1]
            return 0, [Diagnostic(shown, first, "case", f"cases could not run: {last}")]
        failures = json.loads(out.read_text())
    return len(spec) - len(failures), [Diagnostic(shown, line, "case", text) for line, text in failures]


def load_spec(path: Path, timeout_ms: int = 10_000) -> Spec:
    root, files = collect(path)
    return load(root, files, timeout_ms)


def _spec_unchanged(spec: Spec, path: Path, ref: str) -> list[Diagnostic]:
    """The specification must have been agreed before this change, not written by it."""
    before = read_base(spec.root, None if path.is_dir() else [path.name], ref)
    names = sorted(rel for rel in before.files.keys() | spec.contents.keys()
                   if before.files.get(rel) != spec.contents.get(rel))
    return [Diagnostic((spec.root / rel).as_posix(), 1, "spec", "this change also changes the specification; "
                       "agree on the specification in a change of its own first") for rel in names]


def _overlap(a: Path, b: Path) -> bool:
    a, b = a.resolve(), b.resolve()
    return a == b or a in b.parents or b in a.parents


def require_solvers(cross_check: bool) -> None:
    try:
        solvers(cross_check)
    except ImportError as e:
        raise UsageError("--cross-check needs cvc5: pip install cvc5") from e


def _runs(output: bytes, shown: str) -> str | None:
    """Parsing accepts some code that Python then refuses to run."""
    try:
        compile(output, shown, "exec", dont_inherit=True)
    except (SyntaxError, ValueError, RecursionError) as e:
        return str(e)
    return None


def _hidden_by_submodules(rel: str, files: list[str], module: Module) -> list[str]:
    """Importing package.name sets the global 'name' of the package, whatever was there before."""
    if not rel.endswith("/__init__.py") and rel != "__init__.py" or not (module.functions or module.handlers):
        return []
    package = rel.removesuffix("__init__.py")
    submodules = {f.removeprefix(package).split("/")[0].split(".")[0] for f in files if f.startswith(package)}
    used = {n.id for n in ast.walk(module.tree) if isinstance(n, ast.Name)}
    return sorted(submodules & (used | module.functions.keys() | module.handlers.keys() | module.helpers.keys() | module.constants.keys() | TRUSTED_BUILTINS))


def compile_tree(target: Path, *, strict: bool = False, timeout_ms: int = 10_000,
                 case_timeout_s: int = 60, cross_check: bool = False,
                 base: str | None = None, spec_path: Path | None = None, tests: bool = False) -> Result:
    require_solvers(cross_check)
    root, files = collect(target)
    result = Result()
    modules: dict[str, Module] = {}
    spec = None
    if spec_path is not None:
        if _overlap(spec_path, target):
            raise UsageError("the specification must be outside the source tree")
        spec = result.spec = load_spec(spec_path, timeout_ms)
        result.diagnostics += spec.problems
        result.diagnostics += [Diagnostic((root / rel).as_posix(), 1, "spec", "required by the specification, but missing")
                               for rel in sorted(spec.modules.keys() - set(files))]
        result.diagnostics += [Diagnostic((root / rel).as_posix(), 1, "spec", message)
                               for rel, message in shadowed(spec, files)]
        result.suppressions += spec.suppressions
        for interface in spec.interfaces.values():
            result.sources[interface.rel] = spec.contents[interface.rel]
            output = result.outputs[interface.rel] = emit_interface(interface)
            if (problem := _runs(output, interface.rel)) is not None:
                result.diagnostics.append(Diagnostic((spec.root / interface.rel).as_posix(), 1, "translation", problem))
    for rel in files:
        shown = (root / rel).as_posix()
        data = result.sources[rel] = (root / rel).read_bytes()
        if (unsafe := scan_file(rel, data)) is not None:
            result.diagnostics.append(Diagnostic(shown, 1, *unsafe))
        # Even an empty package can replace a library that an interface imports.
        own_package = rel.endswith("__init__.py") and spec is not None and (not spec.interfaces or any(
            r.startswith(rel.removesuffix("__init__.py")) for r in spec.contents))
        if spec and rel not in spec.modules and (data or not own_package):
            result.diagnostics.append(Diagnostic(shown, 1, "beyond-spec", "no specification names this file"))
        if not rel.endswith(".py"):
            result.unchecked.append(rel)
            result.outputs[rel] = data
            continue
        try:
            wanted = spec.modules[rel].functions if spec and rel in spec.modules else {}
            handlers = spec.modules[rel].handlers if spec and rel in spec.modules else {}
            module = parse(data, shown, required=frozenset(wanted), handlers=frozenset(handlers))
            found, suppressed = scan(data, module.tree, shown, bool(module.functions or module.handlers))
        except (SyntaxError, ValueError, RecursionError, tokenize.TokenError) as e:
            result.diagnostics.append(Diagnostic(shown, getattr(e, "lineno", None) or 1, "syntax", str(e)))
            continue
        modules[rel] = module
        result.diagnostics += found
        result.suppressions += suppressed
        result.diagnostics += [Diagnostic(shown, e.line or 1, "unsupported", e.message) for e in module.errors]
        result.diagnostics += [Diagnostic(shown, 1, "unsupported", f"the submodule '{name}' would replace the global "
                                          "of that name in this package") for name in _hidden_by_submodules(rel, files, module)]
        if spec:
            result.diagnostics += attach(spec, rel, module, shown)
            if handlers:
                result.handlers[rel], problems = check_module(
                    module, spec.modules[rel], spec.interfaces, {dotted(r): m for r, m in spec.modules.items()})
                result.diagnostics += [Diagnostic(shown, p.line, p.rule, p.message) for p in problems]
        for report in prove_module(module, timeout_ms):
            result.diagnostics += [Diagnostic(shown, f.line, f.rule, f"{report.name}: {f.message}")
                                   for f in report.failures]
            if not report.failures:
                result.verified.setdefault(rel, {})[report.name] = report.proved
                fn = module.functions[report.name]
                proof = proof_file(rel, fn, report)
                result.proofs[f"{PROOFS}/{rel}/{report.name}.smt2"] = proof, report.proved
                if cross_check:
                    result.diagnostics += [
                        Diagnostic(shown, report.line, "cross-check", f"{report.name}: {p}")
                        for p in replay(proof, report.proved, True, timeout_ms)]
        if spec:
            compared: list[Report] = []
            result.diagnostics += conform(spec, rel, module, shown, timeout_ms, compared)
            for report in compared:
                proof = spec_proof_file(rel, report)
                result.proofs[f"{PROOFS}/{rel}/{report.name}.spec.smt2"] = proof, report.proved
                if cross_check:
                    result.diagnostics += [
                        Diagnostic(shown, report.line, "cross-check", f"{report.name}, specification: {p}")
                        for p in replay(proof, report.proved, True, timeout_ms)]
        if strict and not spec:
            result.diagnostics += [Diagnostic(shown, line, "strict", f"{what} is not verified")
                                   for line, what in extra_code(module)]
        if module.unverified:
            result.unverified[rel] = module.unverified
        result.outputs[rel] = b""
        if not module.errors:
            try:
                output = result.outputs[rel] = emit(module, data)
                problem = validate(module, data, output) or _runs(output, shown)
            except (RecursionError, ValueError) as e:
                problem = f"cannot be compiled: {e}"
            if problem is not None:
                result.diagnostics.append(Diagnostic(shown, 1, "translation", problem))

    if base is not None:
        try:
            before = read_base(root, None if target.is_dir() else files, base)
            if spec and spec_path:
                result.diagnostics += _spec_unchanged(spec, spec_path, base)
        except (BaseError, OSError) as e:
            raise UsageError(str(e)) from e
        allowed: dict[str, list[Suppression]] = {}
        shown_as = {(root / rel).as_posix(): rel for rel in files}
        for s in result.suppressions:
            if s.path in shown_as:  # those of interfaces belong to the specification
                allowed.setdefault(shown_as[s.path], []).append(s)
        result.base = before.commit
        result.protected, weaker, result.approved = compare(
            before, modules, allowed, {rel: path for path, rel in shown_as.items()}, root, timeout_ms)
        result.diagnostics += weaker

    result.modules = modules
    if (spec or tests) and result.ok:
        for rel, module in modules.items():
            wanted_here = spec.modules[rel].functions if spec and rel in spec.modules else {}
            owner = {id(c) for fn in wanted_here.values() for c in fn.cases}
            required = result.required[rel] = analyse(module, list(wanted_here if spec else module.functions), owner)
            shown = (root / rel).as_posix()
            result.diagnostics += [Diagnostic(shown, line, "dead-code", m) for line, m in required.dead]
            result.diagnostics += [Diagnostic(shown, line, "untested", m) for line, m in required.untested]
            if spec:  # without one, repeated tests are reported but do not fail
                result.diagnostics += [
                    Diagnostic(shown, c.line, "unneeded-test", f"{unit.name}: other tests already check everything "
                               "that this @case checks") for unit in required.units for c in unit.unneeded]

    # Code runs only after everything has been proved and scanned.
    if result.ok:
        with tempfile.TemporaryDirectory() as tmp:
            write(result.outputs, Path(tmp))
            for rel, module in modules.items():
                if rel in result.required:  # the tests PDC made also run against the compiled code
                    for unit in result.required[rel].units:
                        fn = module.functions[unit.name]
                        fn.cases += [Case(fn.node.lineno, t.args, t.result) for t in unit.tests if t.case is None]
                passed, failures = run_cases(Path(tmp), rel, module, (root / rel).as_posix(), case_timeout_s)
                result.cases += passed
                result.diagnostics += failures
    return result


def measure_strength(target: Path, timeout_ms: int = 10_000) -> tuple[list[Diagnostic], dict[str, list[Strength]]]:
    """Mutate every proved function. The code must prove first; nothing is executed."""
    root, files = collect(target)
    problems: list[Diagnostic] = []
    measured: dict[str, list[Strength]] = {}
    for rel in (f for f in files if f.endswith(".py")):
        shown = (root / rel).as_posix()
        try:
            module = parse((root / rel).read_bytes(), shown)
        except (SyntaxError, ValueError, RecursionError) as e:
            problems.append(Diagnostic(shown, getattr(e, "lineno", None) or 1, "syntax", str(e)))
            continue
        problems += [Diagnostic(shown, e.line or 1, "unsupported", e.message) for e in module.errors]
        for report in prove_module(module, timeout_ms):
            if report.failures:
                problems += [Diagnostic(shown, f.line, f.rule, f"{report.name}: {f.message}") for f in report.failures]
                continue
            s = strength(module, module.functions[report.name], timeout_ms)
            measured.setdefault(shown, []).append(s)
            problems += [Diagnostic(shown, x.line, "weak-contract", f"{s.name}: {x.message}") for x in s.survivors]
    return problems, measured


def write(outputs: dict[str, bytes], out: Path) -> None:
    for rel, data in outputs.items():
        path = out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def requirements(result: Result) -> dict[str, dict[str, object]]:
    """Every requirement, what was proved for it, and where. Only meaningful when the gate passed."""
    return {r.id: {
        "text": r.text,
        "property": ast.unparse(r.property.body),
        "function": f"{rel}:{fn.name}",
        "proof": f"{PROOFS}/{rel}/{fn.name}.smt2",
        "result": "left open: " + fn.open_result if fn.open_result else "exactly one result per input",
        "secrets": sorted(fn.secrets),
        "reveals": fn.reveals,
        "cost": [ast.unparse(x.body) for x in fn.costs],
    } for rel, module in (result.spec.modules if result.spec else {}).items()
        for fn in module.functions.values() for r in fn.requirements}


def required_tests(result: Result) -> str:
    ids = {(dotted(rel), fn.name): ", ".join(r.id for r in fn.requirements)
           for rel, module in (result.spec.modules if result.spec else {}).items() for fn in module.functions.values()}
    return test_file({dotted(rel): (result.modules[rel], r) for rel, r in result.required.items() if r.units}, ids)


def units(result: Result) -> list[tuple[str, Unit]]:
    return [(rel, unit) for rel, r in result.required.items() for unit in r.units]


def manifest(result: Result, root: Path, strict: bool, cross_check: bool = False) -> bytes:
    """Deliberately has no timestamps or absolute paths: same input, same bytes."""
    prefix = root.as_posix() + "/"
    data = {
        "pdc": __version__,
        "python": platform.python_version(),
        "z3": z3.get_version_string(),
        "strict": strict,
        "cross_checked_with": f"cvc5 {version('cvc5')}" if cross_check else None,
        "spec_sha256": result.spec.sha256 if result.spec else None,
        "requirements": requirements(result),
        "interfaces": {rel: {name: f.text for name, f in i.functions.items()}
                       for i in (result.spec.interfaces.values() if result.spec else ()) for rel in [i.rel]},
        "handlers": {f"{rel}:{name}": {"id": h.id, "text": h.text, "secrets": h.secrets, "effects": [asdict(e) for e in h.effects]}
                     for rel, found in result.handlers.items() for name, h in found.items()},
        "tests": {f"{rel}:{u.name}": {
            "required": len(u.tests), "unneeded": len(u.unneeded), "bugs_caught": u.caught,
            "bugs_harmless": u.harmless, "bugs_missed": len(u.missed), "unconfirmed": u.unconfirmed,
        } for rel, u in units(result)},
        "double_coverage": round(double_coverage([u for _, u in units(result)]), 4) if result.required else None,
        "contracts_protected_since": result.base,
        "contract_changes_approved": result.approved,
        "files_not_checked": result.unchecked,
        "cases_passed": result.cases,
        "files": {rel: {
            "source_sha256": digest(result.sources[rel]),
            "output_sha256": digest(data),
            "verified": result.verified.get(rel, {}),
            "unverified": result.unverified.get(rel, []),
        } for rel, data in sorted(result.outputs.items())},
        "proofs": {rel: {"sha256": digest(data), "obligations": n}
                   for rel, (data, n) in sorted(result.proofs.items())},
        "suppressions": [{**asdict(s), "path": s.path.removeprefix(prefix)} for s in result.suppressions],
    }
    return (json.dumps(data, indent=2, sort_keys=True) + "\n").encode()


def publish(result: Result, target: Path, out: Path, strict: bool, cross_check: bool = False) -> str:
    """Write the artifact and return the SHA-256 of its manifest."""
    root = target if target.is_dir() else target.parent
    source, dest = target.resolve(), out.resolve()
    if dest == source or source in dest.parents or dest in source.parents:
        raise UsageError("output and source directories must not contain each other")
    if any(rel.split("/")[0] in (MANIFEST, PROOFS) for rel in result.outputs):
        raise UsageError(f"the source tree already contains {MANIFEST} or {PROOFS}")
    if out.exists():
        if not out.is_dir() or (any(out.iterdir()) and not (out / MANIFEST).is_file()):
            raise UsageError(f"{out} exists and is not a previous PDC build; refusing to replace it")
        shutil.rmtree(out)
    data = manifest(result, root, strict, cross_check)
    write({**result.outputs, **{rel: proof for rel, (proof, _) in result.proofs.items()}, MANIFEST: data}, out)
    return digest(data)


def audit(out: Path, replay_proofs: bool = False, cross_check: bool = False,
          timeout_ms: int = 10_000) -> tuple[str, list[str]]:
    """Check that an artifact is exactly what its manifest describes, and optionally re-prove it."""
    require_solvers(cross_check)
    try:
        raw = (out / MANIFEST).read_bytes()
        described = json.loads(raw)
        proofs = {rel: int(info["obligations"]) for rel, info in described["proofs"].items()}
        expected = {rel: str(info["output_sha256"]) for rel, info in described["files"].items()}
        expected |= {rel: str(info["sha256"]) for rel, info in described["proofs"].items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise UsageError(f"cannot read {out / MANIFEST}: {e}") from e
    actual = {p.relative_to(out).as_posix(): p for p in out.rglob("*") if p.is_symlink() or not p.is_dir()}
    actual.pop(MANIFEST, None)
    problems = [f"missing: {rel}" for rel in sorted(expected.keys() - actual.keys())]
    problems += [f"unexpected: {rel}" for rel in sorted(actual.keys() - expected.keys())]
    problems += [f"modified: {rel}" for rel in sorted(expected.keys() & actual.keys())
                 if actual[rel].is_symlink() or digest(actual[rel].read_bytes()) != expected[rel]]
    if replay_proofs and not problems:
        for rel, count in sorted(proofs.items()):
            problems += [f"{rel}: {p}" for p in replay(actual[rel].read_bytes(), count, cross_check, timeout_ms)]
    return digest(raw), problems
