import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from pdc.build import MANIFEST, UsageError, audit, compile_tree, publish
from pdc.cli import main
from pdc.emit import emit
from pdc.module import parse
from pdc.replay import replay
from pdc.translation import validate

ROOT = Path(__file__).parent.parent
IMPORT = ("from pdc import (case, decreases, ensures, invariant, requires, verify, "
          "i8, i32, i64, u8, u32, u64)\n")


def gate(tmp_path: Path, code: str, header: str = IMPORT, **options):
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    (src / "m.py").write_text(header + textwrap.dedent(code), encoding="utf-8")
    return compile_tree(src, **options)


def rules(result) -> set[str]:
    return {d.rule for d in result.diagnostics}


def test_examples():
    assert compile_tree(ROOT / "examples/good", strict=True).ok
    assert rules(compile_tree(ROOT / "examples/bad")) == {
        "overflow", "postcondition", "division", "shift", "S102"}


@pytest.mark.parametrize("rule, code", [
    ("overflow", "@verify\ndef f(x: u32) -> u32:\n    y: u32 = x + 1\n    return 0\n"),
    ("overflow", "@verify\ndef f(x: i32) -> i32:\n    return -x\n"),
    ("division", "@verify\ndef f(x: u32) -> u32:\n    return 5 % x\n"),
    ("assert", "@verify\ndef f(x: u32) -> u32:\n    assert x != 7\n    return x\n"),
    ("return", "@verify\ndef f(x: u32) -> u32:\n    if x > 3:\n        return x\n"),
    ("vacuous", "@requires(lambda x: x < 0)\n@ensures(lambda result: result == 99)\n"
                "def f(x: u32) -> u32:\n    return x\n"),
    ("division", "@requires(lambda x: 8 // x > 1)\ndef f(x: u32) -> u32:\n    return x\n"),
    ("precondition", "@requires(lambda x: x > 0)\ndef g(x: u32) -> u32:\n    return x\n"
                     "@verify\ndef f(x: u32) -> u32:\n    return g(x)\n"),
    # Callers may rely on a callee's contract only, never on its body.
    ("assert", "@verify\ndef g(x: u32) -> u32:\n    return x\n"
               "@verify\ndef f(x: u32) -> u32:\n    y = g(x)\n    assert y == x\n    return y\n"),
    ("termination", "@ensures(lambda result: result == 1)\ndef f(x: u32) -> u32:\n    return f(x)\n"),
    ("termination", "@verify\ndef f(x: u32) -> u32:\n    while x > 0:\n        decreases(x)\n        x = x\n    return x\n"),
    ("unsupported", "@verify\ndef f(x: u32) -> u32:\n    while True:\n        pass\n    return x\n"),
    ("invariant", "@verify\ndef f(n: u8) -> u32:\n    t: u32 = 0\n    for i in range(n):\n"
                  "        invariant(t == i)\n        t += 2\n    return t\n"),
    ("invariant", "@verify\ndef f(n: u8) -> u32:\n    t: u32 = 1\n    for i in range(n):\n"
                  "        invariant(t == i)\n        t += 1\n    return t\n"),
    ("invariant", "@ensures(lambda result: result == 0)\ndef f(n: u8) -> u8:\n    t: u8 = 0\n    x: u8 = n\n"
                  "    while x > 0:\n        invariant(t == 0)\n        decreases(x)\n        x -= 1\n"
                  "        t = 1\n    return t\n"),
    ("overflow", "@verify\ndef f(n: u8) -> u8:\n    t: u8 = 0\n    for i in range(n):\n        t += 2\n    return t\n"),
    ("unsupported", "@verify\ndef f(n: u8) -> u8:\n    for i in range(n):\n        pass\n    return i\n"),
    ("unsupported", "@verify\ndef f(n: u8) -> u8:\n    if n > 1:\n        y = 1\n    return y\n"),
    ("unsupported", "@verify\ndef f(x: u32) -> u32:\n    return x << -1\n"),
    ("unsupported", "@verify\ndef f(x: u32) -> u32:\n    return print(x)\n"),
    ("unsupported", "@verify\ndef f(x: int) -> u32:\n    return 1\n"),
    ("unsupported", "@verify\ndef f(x: u32) -> u32:\n    break\n"),
    # Ways to make the proof describe something other than what runs.
    ("unsupported", "@verify\ndef f(x: u32) -> u32:\n    return x\nf = lambda x: 0\n"),
    ("unsupported", "def max(a, b):\n    return 0\n@verify\ndef f(x: u32) -> u32:\n    return max(x, 1)\n"),
    ("unsupported", "K = 1\ndef change():\n    global K\n    K = 2\n@verify\ndef f(x: u32) -> u32:\n    return K\n"),
    ("unsupported", "from os import *\n@verify\ndef f(x: u32) -> u32:\n    return x\n"),
    ("unsupported", "import functools\n@verify\n@functools.cache\ndef f(x: u32) -> u32:\n    return x\n"),
    ("unsupported", "class C:\n    @verify\n    def f(self) -> u32:\n        return 1\n"),
    ("unsupported", "def plain(x):\n    invariant(x)\n"),
    ("case", "@case(1, result=3)\n@verify\ndef f(x: u8) -> u8:\n    return x\n"),
    ("case", "@case(300, result=300)\n@verify\ndef f(x: u8) -> u8:\n    return x\n"),
    ("case", "import sys\nsys.exit(0)\n@case(1, result=1)\ndef f(x: u8) -> u8:\n    return x\n"),
    ("syntax", "def f(:\n"),
    ("S101", "run = eval\n"),
    ("S102", "import subprocess as sp\nsp.run('x', shell=True)\n"),
    ("S103", "from pickle import loads as l\nl(b'')\n"),
    ("S104", "import yaml\nyaml.load('x')\n"),
    ("S105", "import hashlib\nhashlib.md5(b'')\n"),
    ("S106", "import requests\nrequests.get('x', verify=False)\n"),
    ("S107", "x = 'a\u202eb'\n"),
    ("S101", "eval('1')  # pdc: allow[S101]\n"),
])
def test_rejected(tmp_path, rule, code):
    assert rule in rules(gate(tmp_path, code))


@pytest.mark.parametrize("code", [
    "@ensures(lambda result, n: result == 2 * n)\ndef f(n: u8) -> u32:\n    t: u32 = 0\n"
    "    for i in range(n):\n        invariant(t == 2 * i)\n        t += 2\n    return t\n",
    "@ensures(lambda result, x: result >= x)\ndef g(x: u32) -> u64:\n    return x * x + 1\n"
    "@ensures(lambda result: result)\ndef f(x: u32) -> bool:\n    return g(x=x) >= x\n",
    "@ensures(lambda result, x: result == -(x // 2))\ndef f(x: i32) -> i32:\n    return -(x >> 1)\n",
    # Contracts talk about the values parameters had on entry.
    "@ensures(lambda result, x: result == (x + 1) % 256)\ndef f(x: u8) -> u8:\n    x = (x + 1) & 255\n    return x\n",
])
def test_accepted(tmp_path, code):
    result = gate(tmp_path, code)
    assert result.ok, result.diagnostics


def test_contract_names_must_come_from_pdc(tmp_path):
    code = "@verify\ndef f(x: u8) -> u8:\n    return x\n"
    assert "unsupported" in rules(gate(tmp_path, code, "from pdc import verify\nfrom other import u8\n"))
    assert "unsupported" in rules(gate(tmp_path, code, "from pdc import *\n"))
    assert "unsupported" in rules(gate(tmp_path, "@pdc.verify\ndef f(x):\n    return x\n", "import pdc\n"))


def test_solver_timeout_fails_closed(tmp_path):
    code = ("@requires(lambda a, b: a > 1 and b > 1)\n@ensures(lambda result: result != 13407807929942597099)\n"
            "def f(a: u64, b: u64) -> u64:\n    return (a * b * a) % 18446744073709551557\n")
    result = gate(tmp_path, code, timeout_ms=50)
    assert not result.ok
    assert "undecided" in str(result.diagnostics[0]) or "counterexample" in str(result.diagnostics[0])


def test_suppression_needs_a_reason_and_is_recorded(tmp_path):
    result = gate(tmp_path, "eval('1')  # pdc: allow[S101] constant input\n")
    assert result.ok and result.suppressions[0].reason == "constant input"


@pytest.mark.parametrize("name, data, rule", [
    ("evil.pth", b"import os", "S110"), ("sitecustomize.py", b"", "S110"),
    ("libx.so.1", b"", "S108"), ("innocent.txt", b"\x7fELF\2", "S108"),
])
def test_files_that_run_unchecked_code(tmp_path, name, data, rule):
    (tmp_path / "ok.py").write_text("")
    (tmp_path / name).write_bytes(data)
    assert rules(compile_tree(tmp_path)) == {rule}


@pytest.mark.parametrize("poke", [
    "globals()['LIMIT'] = 9", "import sys\n    setattr(sys.modules[__name__], 'LIMIT', 9)",
    "f.__globals__['LIMIT'] = 9", "f.__code__ = poke.__code__", "import builtins\n    vars(builtins)['min'] = max",
])
def test_code_beside_a_proof_cannot_replace_it(tmp_path, poke):
    code = f"LIMIT = 5\n@ensures(lambda result: result == 5)\ndef f(x: u8) -> u8:\n    return LIMIT\ndef poke():\n    {poke}\n"
    assert rules(gate(tmp_path, code)) == {"S111"}
    assert gate(tmp_path, f"def poke():\n    {poke}\n").ok  # nothing proved here, nothing to protect


def test_native_calls(tmp_path):
    assert rules(gate(tmp_path, "from ctypes import memmove\n")) == {"S109"}


def test_strict(tmp_path):
    assert rules(gate(tmp_path, "g = lambda: 1\n", strict=True)) == {"strict"}
    assert gate(tmp_path, "def f():\n    pass\n").ok
    assert rules(gate(tmp_path, "def f():\n    pass\n", strict=True)) == {"strict"}


def test_build_is_reproducible_standalone_and_audited(tmp_path):
    outs = [tmp_path / "one", tmp_path / "two"]
    for seed, out in enumerate(outs):
        subprocess.run([sys.executable, "-m", "pdc", "build", "examples/good", "-o", str(out)],
                       cwd=ROOT, check=True, env={"PYTHONHASHSEED": str(seed), "PATH": ""})
    for name in ("bits.py", MANIFEST, "pdc-proof/bits.py/gcd.smt2"):
        assert (outs[0] / name).read_bytes() == (outs[1] / name).read_bytes()
    assert "pdc" not in (outs[0] / "bits.py").read_text()

    scope: dict = {}
    exec((outs[0] / "bits.py").read_text(), scope)
    assert scope["rotl32"](1, 31) == 1 << 31
    for bad in ((1, 32), (-1, 0), (True, 0), (1.0, 0)):
        with pytest.raises(ValueError):
            scope["rotl32"](*bad)

    assert audit(outs[0])[1] == []
    (outs[0] / "bits.py").write_text("tampered")
    (outs[0] / "extra.py").write_text("")
    assert audit(outs[0])[1] == ["unexpected: extra.py", "modified: bits.py"]
    assert main(["audit", str(outs[0])]) == 1


def test_failed_gate_writes_nothing(tmp_path):
    out = tmp_path / "out"
    assert main(["build", str(ROOT / "examples/bad"), "-o", str(out)]) == 1
    assert not out.exists()


def test_never_replaces_a_directory_it_did_not_create(tmp_path):
    result = gate(tmp_path, "")
    precious = tmp_path / "precious"
    precious.mkdir()
    (precious / "file").write_text("x")
    for out in (precious, tmp_path / "src", tmp_path, tmp_path / "src/dist"):
        with pytest.raises(UsageError):
            publish(result, tmp_path / "src", out, False)
    assert (precious / "file").exists()


def test_usage_errors_are_not_a_pass(tmp_path):
    assert main(["check", str(tmp_path / "missing")]) == 2
    assert main(["check", str(tmp_path)]) == 2


def test_data_files_and_packages(tmp_path):
    package = tmp_path / "src/app"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "data.json").write_text("{}")
    (package / "math.py").write_text(IMPORT + "@case(1, result=1)\ndef f(x: u8) -> u8:\n    return x\n")
    result = compile_tree(tmp_path / "src")
    assert result.ok and result.cases == 1
    publish(result, tmp_path / "src", tmp_path / "out", False)
    assert "app/data.json" in json.loads((tmp_path / "out" / MANIFEST).read_text())["files"]
    (package / "native.so").write_bytes(b"")
    assert rules(compile_tree(tmp_path / "src")) == {"S108"}


def test_github_annotations(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    main(["check", str(ROOT / "examples/bad")])
    assert "line=10,title=PDC overflow::midpoint_sum" in capsys.readouterr().out


def test_examples_run_uncompiled():
    code = "import bits; assert bits.gcd(12, 18) == 6 and bits.popcount(255) == 8 and bits.rotl32(1, 4) == 16"
    subprocess.run([sys.executable, "-c", code], cwd=ROOT / "examples/good", check=True)


BITS = (ROOT / "examples/good/bits.py").read_bytes()


@pytest.mark.parametrize("good, bad", [
    ("x >> 32 - n", "x >> 31 - n"),            # wrong code
    ("count += x >> i & 1", "count += 1"),     # wrong code inside a loop
    ("0 <= n <= 255", "0 <= n <= 256"),        # weaker type guard
    ("not n < 32", "not n < 33"),              # weaker precondition guard
    ("    if not b > 0:\n        raise ValueError('gcd: requires b > 0')\n", ""),
    ("    count: int = 0", "    print()\n    count: int = 0"),
    ("MASK32 = 4294967295", "MASK32 = 1"),
    ("def gcd(a: int, b: int)", "def gcd(b: int, a: int)"),
    ("def gcd(", "@print\ndef gcd("),
    ("return x\n", "return x\nimport os\n"),
])
def test_translation_check_catches_a_wrong_compiler(good, bad):
    module = parse(BITS, "bits.py")
    output = emit(module, BITS)
    assert validate(module, BITS, output) is None
    before, _, after = output.decode().rpartition(good)
    assert before
    assert validate(module, BITS, (before + bad + after).encode()) is not None


def test_miscompilation_fails_the_gate(monkeypatch):
    monkeypatch.setattr("pdc.build.emit", lambda m, s: emit(m, s).replace(b"a + b", b"a - b"))
    assert rules(compile_tree(ROOT / "examples/good")) == {"translation"}


def test_erased_bodies_validate(tmp_path):
    result = gate(tmp_path, """
        @verify
        def f(n: u8) -> u8:
            for i in range(n):
                invariant(i <= n)
            if n > 3:
                assert n > 2
            else:
                assert n < 4
            return n
        """)
    assert result.ok, result.diagnostics


def test_shipped_proofs_replay_in_two_solvers(tmp_path):
    out = tmp_path / "out"
    assert main(["build", str(ROOT / "examples/good"), "-o", str(out), "--cross-check"]) == 0
    assert main(["audit", str(out), "--cross-check"]) == 0
    proof = out / "pdc-proof/bits.py/popcount.smt2"
    count = json.loads((out / MANIFEST).read_text())["proofs"]["pdc-proof/bits.py/popcount.smt2"]["obligations"]
    assert replay(proof.read_bytes(), count, True, 10_000) == []

    # A false, missing or unreadable obligation must never pass, in either solver.
    text = proof.read_text()
    false = "(set-logic QF_BV)\n(declare-fun x () Bool)\n(assert x)\n(check-sat)\n(reset)\n"
    problems = " ".join(replay((text + false).encode(), count + 1, True, 10_000))
    assert "z3 answered sat" in problems and "cvc5 answered sat" in problems
    assert replay(b"", count, True, 10_000)
    assert len(replay(b"(nonsense)\n(check-sat)\n(reset)\n", 1, True, 10_000)) == 2
    proof.write_text(text + false)
    assert main(["audit", str(out)]) == 1
