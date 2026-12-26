"""Contract protection: a change may not quietly weaken what was promised before.

This is behavioural subtyping. Every input accepted before must still be accepted, and
every result allowed now must have been allowed before. It assumes that the new version
itself passes the gate, so it only runs as part of the gate.
"""

from __future__ import annotations

import ast
import hashlib
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import z3

from . import values as V
from .diagnostics import Diagnostic, Unsupported
from .module import Function, Module, parse
from .prover import Names, Prover, Report, State
from .security import Suppression, scan

APPROVALS = ".pdc-approvals"


class BaseError(Exception):
    pass


@dataclass
class Base:
    commit: str
    files: dict[str, bytes]  # path relative to the checked source -> content
    approved: set[str]


def _git(folder: Path, *args: str) -> bytes:
    done = subprocess.run(["git", "-C", str(folder), *args], capture_output=True)
    if done.returncode:
        reason = done.stderr.decode(errors="replace").strip() or "no result"
        raise BaseError(f"git {args[0]} failed: {reason}")
    return done.stdout


def read_base(root: Path, files: list[str] | None, ref: str) -> Base:
    """Read the merge base of ref and HEAD. files limits it to a single checked file."""
    top = Path(_git(root, "rev-parse", "--show-toplevel").decode().strip())
    wanted = _git(root, "rev-parse", "--verify", "--quiet", "--end-of-options", f"{ref}^{{commit}}").decode().strip()
    try:
        commit = _git(root, "merge-base", wanted, "HEAD").decode().strip()
    except BaseError as e:
        raise BaseError(f"no common commit of {ref} and HEAD; fetch the full history (fetch-depth: 0)") from e
    prefix = root.resolve().relative_to(top.resolve()).as_posix()
    listed = _git(top, "--literal-pathspecs", "ls-tree", "-r", "-z", "--name-only", commit, "--", prefix)
    found = {}
    for name in filter(None, listed.decode().split("\0")):
        rel = name if prefix == "." else name.removeprefix(prefix + "/")
        if name.endswith(".py") and (files is None or rel in files):
            found[rel] = _git(top, "cat-file", "blob", f"{commit}:{name}")
    # Read from the base on purpose: a change cannot approve itself.
    try:
        text = _git(top, "cat-file", "blob", f"{commit}:{APPROVALS}").decode()
    except BaseError:
        text = ""
    approved = {words[0] for line in text.splitlines() if len(words := line.split()) > 1 and words[0][0] != "#"}
    return Base(commit, found, approved)


def _promise(module: Module, fn: Function) -> str:
    """Everything a caller can rely on, as text."""
    constants = {n.id: module.constants[n.id] for lam in (*fn.requires, *fn.ensures, *fn.costs) for n in ast.walk(lam.body)
                 if isinstance(n, ast.Name) and n.id in module.constants}
    return repr((list(fn.params.items()), fn.returns, sorted(constants.items()),
                 [ast.unparse(x) for x in fn.requires], [ast.unparse(x) for x in fn.ensures],
                 *([[ast.unparse(x) for x in fn.costs]] if fn.costs else []),
                 [(c.args, c.result) for c in fn.cases]))


def weaknesses(old_module: Module, old: Function, new_module: Module, new: Function, timeout_ms: int,
               proof: Report | None = None) -> list[str]:
    """What new no longer promises. The obligations are added to proof, so that others can check them."""
    if list(old.params) != list(new.params):
        return [f"parameters changed from ({', '.join(old.params)}) to ({', '.join(new.params)})"]
    kept = [(c.args, c.result) for c in new.cases]
    problems = [f"case {tuple(c.args)} -> {c.result!r} was removed or changed" for c in old.cases
                if repr((c.args, c.result)) not in map(repr, kept)]

    # Two provers because each contract reads the constants of its own module version.
    # They share names, or a variable of one could be mistaken for a variable of the other.
    names = Names()
    before = Prover(old_module, old, timeout_ms, names=names)
    after = Prover(new_module, new, timeout_ms, names=names)
    st = State({}, [])
    try:
        shared = {k: before.fresh(st, k, t) for k, t in old.params.items()}
        before.entry = after.entry = shared
        for lam in old.requires:
            st.facts.append(before.contract(st, lam, shared, assume=True))
        inputs = {k: after.coerce(st, v, new.params[k], f"parameter '{k}': an input accepted before")
                  for k, v in shared.items()}
        for lam in new.requires:
            after.prove(st, after.contract(st, lam, inputs), "contract",
                        f"requires {ast.unparse(lam.body)} rejects an input that was accepted before")
        result = before.fresh(st, "result", new.returns)
        for lam in new.ensures:
            st.facts.append(after.contract(st, lam, {**inputs, "result": result}, assume=True))
        if old.costs:
            work, possible = V.fresh(before.unused("work"), 0, 1 << 256)
            st.facts.append(possible)
            for lam in new.costs:
                st.facts.append(V.compare("<=", work, after.limit(st, lam, inputs, assume=True)))
            before.entry = {**shared, "work": work}
            for lam in old.costs:
                before.prove(st, V.compare("<=", work, before.limit(st, lam, shared)), "contract",
                             f"the earlier limit cost {ast.unparse(lam.body)} no longer follows from the contract")
        before.entry = {**shared, "result": result}
        returned = before.coerce(st, result, old.returns, "a result allowed now")
        for lam in old.ensures:
            text = ast.unparse(lam.body)
            before.prove(st, before.contract(st, lam, {**shared, "result": returned}), "contract",
                         f"the earlier promise {text} no longer follows from the contract")
    except Unsupported as e:
        problems.append(e.message)
    except z3.Z3Exception as e:
        problems.append(f"solver error: {e}")
    if proof:
        for p in (after, before):
            proof.proved += p.report.proved
            proof.queries += p.report.queries
    return problems + [f.message for p in (after, before) for f in p.report.failures]


def _fingerprint(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:16]


def compare(base: Base, modules: dict[str, Module], suppressions: dict[str, list[Suppression]],
            shown: dict[str, str], root: Path, timeout_ms: int) -> tuple[int, list[Diagnostic], list[str]]:
    """Return how many contracts were compared, what got weaker, and what was approved."""
    compared = 0
    found: list[Diagnostic] = []
    approved: list[str] = []

    def report(path: str, line: int, name: str, print_: str, problems: list[str]) -> None:
        if print_ in base.approved:
            approved.append(f"{path}: {name} ({print_})")
            return
        found.extend(Diagnostic(path, line, "contract", f"{name}: {p}. If intended, a person approves {print_}")
                     for p in problems)

    for rel, data in sorted(base.files.items()):
        path = shown.get(rel, (root / rel).as_posix())
        try:
            old_module = parse(data, rel)
        except (SyntaxError, ValueError, RecursionError):
            continue  # nothing was proved about a file that does not parse
        new_module = modules.get(rel)
        for name, old in old_module.functions.items():
            compared += 1
            new = new_module.functions.get(name) if new_module else None
            promise = _promise(old_module, old)
            if new_module is None or new is None:
                report(path, 1, name, _fingerprint(rel, name, promise, "gone"),
                       ["was verified before, and is now removed, renamed, moved or unverified"])
                continue
            now = _promise(new_module, new)
            if promise != now:
                problems = weaknesses(old_module, old, new_module, new, timeout_ms)
                if problems:
                    report(path, new.node.lineno, name, _fingerprint(rel, name, promise, now), problems)

    for rel, current in sorted(suppressions.items()):
        try:
            data = base.files.get(rel, b"")
            earlier = Counter((s.rule, s.reason) for s in scan(data, ast.parse(data), rel)[1])
        except (SyntaxError, ValueError, RecursionError):
            earlier = Counter()
        for s in current:
            if earlier[s.rule, s.reason] > 0:
                earlier[s.rule, s.reason] -= 1
            else:
                report(s.path, s.line, s.rule, _fingerprint(rel, s.rule, s.reason),
                       ["this change allows a security finding"])
    return compared, found, approved
