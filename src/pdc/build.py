"""The gate: parse, scan, prove, emit, run cases, and only then publish an artifact."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import z3

from . import __version__
from .diagnostics import Diagnostic
from .emit import emit
from .module import Module, parse
from .prover import prove_module
from .security import Suppression, scan

MANIFEST = "pdc-manifest.json"
_OPAQUE = {".pyc", ".pyo", ".so", ".pyd", ".dll", ".dylib"}

# Runs inside a child process against the *compiled* files.
_CASE_RUNNER = """
import importlib, json, sys
root, module, spec, out = sys.argv[1:]
sys.path.insert(0, root)
mod = importlib.import_module(module)
failures = []
for name, line, args, want in json.loads(spec):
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
                [sys.executable, "-B", "-c", _CASE_RUNNER, str(root), ".".join(parts), json.dumps(spec), str(out)],
                cwd=tmp, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return 0, [Diagnostic(shown, first, "case", f"cases did not finish in {timeout_s} s")]
        if done.returncode or not out.exists():
            last = (done.stderr.strip().splitlines() or ["module exited early"])[-1]
            return 0, [Diagnostic(shown, first, "case", f"cases could not run: {last}")]
        failures = json.loads(out.read_text())
    return len(spec) - len(failures), [Diagnostic(shown, line, "case", text) for line, text in failures]


def compile_tree(target: Path, *, strict: bool = False, timeout_ms: int = 10_000,
                 case_timeout_s: int = 60) -> Result:
    root, files = collect(target)
    result = Result()
    modules: dict[str, Module] = {}
    for rel in files:
        shown = (root / rel).as_posix()
        data = result.sources[rel] = (root / rel).read_bytes()
        if Path(rel).suffix in _OPAQUE:
            result.diagnostics.append(Diagnostic(shown, 1, "S108", "compiled binary cannot be checked"))
        if not rel.endswith(".py"):
            result.outputs[rel] = data
            continue
        try:
            module = parse(data, shown)
        except (SyntaxError, ValueError, RecursionError) as e:
            result.diagnostics.append(Diagnostic(shown, getattr(e, "lineno", None) or 1, "syntax", str(e)))
            continue
        modules[rel] = module
        found, suppressed = scan(data, module.tree, shown)
        result.diagnostics += found
        result.suppressions += suppressed
        result.diagnostics += [Diagnostic(shown, e.line or 1, "unsupported", e.message) for e in module.errors]
        for report in prove_module(module, timeout_ms):
            result.diagnostics += [Diagnostic(shown, f.line, f.rule, f"{report.name}: {f.message}")
                                   for f in report.failures]
            if not report.failures:
                result.verified.setdefault(rel, {})[report.name] = report.proved
        if module.unverified:
            result.unverified[rel] = module.unverified
            if strict:
                result.diagnostics += [Diagnostic(shown, 1, "strict", f"function '{n}' is not verified")
                                       for n in module.unverified]
        result.outputs[rel] = emit(module, data) if not module.errors else b""

    # Code runs only after everything has been proved and scanned.
    if result.ok:
        with tempfile.TemporaryDirectory() as tmp:
            write(result.outputs, Path(tmp))
            for rel, module in modules.items():
                passed, failures = run_cases(Path(tmp), rel, module, (root / rel).as_posix(), case_timeout_s)
                result.cases += passed
                result.diagnostics += failures
    return result


def write(outputs: dict[str, bytes], out: Path) -> None:
    for rel, data in outputs.items():
        path = out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def manifest(result: Result, root: Path, strict: bool) -> bytes:
    """Deliberately has no timestamps or absolute paths: same input, same bytes."""
    prefix = root.as_posix() + "/"
    data = {
        "pdc": __version__,
        "python": platform.python_version(),
        "z3": z3.get_version_string(),
        "strict": strict,
        "cases_passed": result.cases,
        "files": {rel: {
            "source_sha256": digest(result.sources[rel]),
            "output_sha256": digest(data),
            "verified": result.verified.get(rel, {}),
            "unverified": result.unverified.get(rel, []),
        } for rel, data in sorted(result.outputs.items())},
        "suppressions": [{**asdict(s), "path": s.path.removeprefix(prefix)} for s in result.suppressions],
    }
    return (json.dumps(data, indent=2, sort_keys=True) + "\n").encode()


def publish(result: Result, target: Path, out: Path, strict: bool) -> str:
    """Write the artifact and return the SHA-256 of its manifest."""
    root = target if target.is_dir() else target.parent
    source, dest = target.resolve(), out.resolve()
    if dest == source or source in dest.parents or dest in source.parents:
        raise UsageError("output and source directories must not contain each other")
    if MANIFEST in result.outputs:
        raise UsageError(f"the source tree already contains {MANIFEST}")
    if out.exists():
        if not out.is_dir() or (any(out.iterdir()) and not (out / MANIFEST).is_file()):
            raise UsageError(f"{out} exists and is not a previous PDC build; refusing to replace it")
        shutil.rmtree(out)
    data = manifest(result, root, strict)
    write({**result.outputs, MANIFEST: data}, out)
    return digest(data)


def audit(out: Path) -> tuple[str, list[str]]:
    """Check that an artifact is exactly what its manifest describes."""
    try:
        raw = (out / MANIFEST).read_bytes()
        expected = {rel: str(info["output_sha256"]) for rel, info in json.loads(raw)["files"].items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise UsageError(f"cannot read {out / MANIFEST}: {e}") from e
    actual = {p.relative_to(out).as_posix(): p for p in out.rglob("*") if p.is_symlink() or not p.is_dir()}
    actual.pop(MANIFEST, None)
    problems = [f"missing: {rel}" for rel in sorted(expected.keys() - actual.keys())]
    problems += [f"unexpected: {rel}" for rel in sorted(actual.keys() - expected.keys())]
    problems += [f"modified: {rel}" for rel in sorted(expected.keys() & actual.keys())
                 if actual[rel].is_symlink() or digest(actual[rel].read_bytes()) != expected[rel]]
    return digest(raw), problems
