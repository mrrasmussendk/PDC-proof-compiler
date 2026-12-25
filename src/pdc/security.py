"""Pattern checks for all code, verified or not. A lint, not a proof and not a sandbox."""

from __future__ import annotations

import ast
import io
import re
import tokenize
from dataclasses import dataclass

from .diagnostics import Diagnostic

_DANGEROUS = {
    "S101": ("runs dynamically built code", {"eval", "exec", "builtins.eval", "builtins.exec"}),
    "S102": ("runs a command through a shell",
             {"os.system", "os.popen", "subprocess.getoutput", "subprocess.getstatusoutput"}),
    "S103": ("deserialises data that can execute code",
             {f"{m}.{f}" for m in ("pickle", "_pickle", "dill", "cloudpickle", "marshal")
              for f in ("load", "loads", "Unpickler")} | {"shelve.open"}),
    "S104": ("yaml loader can construct arbitrary objects",
             {"yaml.unsafe_load", "yaml.full_load", "yaml.unsafe_load_all", "yaml.full_load_all"}),
    "S106": ("disables TLS certificate checks", {"ssl._create_unverified_context", "ssl.CERT_NONE"}),
}
_INVISIBLE = re.compile("[\u200b\u200e\u200f\u202a-\u202e\u2060-\u2069]|(?<!^)\ufeff")
_ALLOW = re.compile(r"#\s*pdc:\s*allow\[(S\d+)\]\s*(.*)")


@dataclass(frozen=True)
class Suppression:
    path: str
    line: int
    rule: str
    reason: str


def scan(source: bytes, tree: ast.Module, path: str) -> tuple[list[Diagnostic], list[Suppression]]:
    found: set[tuple[int, str, str]] = set()
    aliases: dict[str, str] = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                aliases[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(n, ast.ImportFrom) and not n.level:
            for a in n.names:
                aliases[a.asname or a.name] = f"{n.module}.{a.name}"

    def qualified(e: ast.AST) -> str:
        if isinstance(e, ast.Name):
            return aliases.get(e.id, e.id)
        if isinstance(e, ast.Attribute):
            base = qualified(e.value)
            return f"{base}.{e.attr}" if base else ""
        return ""

    for n in ast.walk(tree):
        # Any reference counts, not only calls, so `run = eval` is caught as well.
        if isinstance(n, (ast.Name, ast.Attribute)):
            name = qualified(n)
            for rule, (why, names) in _DANGEROUS.items():
                if name in names:
                    found.add((n.lineno, rule, f"{name} {why}"))
        if isinstance(n, ast.Call):
            name = qualified(n.func)
            keywords = {k.arg: k.value for k in n.keywords}

            def literal(key: str) -> object:
                v = keywords.get(key)
                return v.value if isinstance(v, ast.Constant) else v

            if name.startswith("subprocess.") and literal("shell") not in (None, False):
                found.add((n.lineno, "S102", f"{name} with shell enabled"))
            if name in ("yaml.load", "yaml.load_all"):
                loader = keywords.get("Loader") or (n.args[1] if len(n.args) > 1 else None)
                if loader is None or "Safe" not in qualified(loader):
                    found.add((n.lineno, "S104", f"{name} without a safe loader"))
            weak = name in ("hashlib.md5", "hashlib.sha1") or (
                name == "hashlib.new" and n.args and isinstance(n.args[0], ast.Constant)
                and str(n.args[0].value).lower() in ("md5", "sha1"))
            if weak and literal("usedforsecurity") is not False:
                found.add((n.lineno, "S105", f"{name}: broken hash; use sha256, or pass usedforsecurity=False"))
            if literal("verify") is False and name.split(".")[0] in ("requests", "httpx"):
                found.add((n.lineno, "S106", f"{name} with verify=False disables TLS certificate checks"))

    encoding, _ = tokenize.detect_encoding(io.BytesIO(source).readline)
    text = source.decode(encoding)
    for lineno, line in enumerate(io.StringIO(text, newline=None), 1):
        if _INVISIBLE.search(line):
            found.add((lineno, "S107", "invisible or direction-changing Unicode character"))

    allowed: dict[tuple[int, str], str] = {}
    for tok in tokenize.tokenize(io.BytesIO(source).readline):
        if tok.type == tokenize.COMMENT and (m := _ALLOW.search(tok.string)):
            allowed[tok.start[0], m[1]] = m[2].strip()

    diagnostics, suppressions = [], []
    for line_no, rule, message in sorted(found):
        reason = allowed.get((line_no, rule))
        if reason:
            suppressions.append(Suppression(path, line_no, rule, reason))
        else:
            hint = " (allow comment needs a reason)" if reason == "" else ""
            diagnostics.append(Diagnostic(path, line_no, rule, message + hint))
    return diagnostics, suppressions
