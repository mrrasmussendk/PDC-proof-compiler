"""Paths through the system, and exactly the tests they need."""

import itertools
import random
import subprocess
import sys
from pathlib import Path

import pytest

from pdc.build import compile_tree
from pdc.cli import main
from pdc.module import parse
from pdc.paths import _branches, _Tracer, analyse
from pdc.prover import prove_module

AGENT = Path(__file__).parent.parent / "examples/agent"
SPEC = """from pdc import case, requirement, u8
@requirement("R-1", "Cap at ten.", lambda result, x: result == min(x, 10))
@case(3, result=3)
@case(4, result=4)
def cap(x: u8) -> u8: ...
"""


def gate(tmp_path, code, spec=SPEC):
    for name, text in (("src", code), ("spec", spec)):
        (tmp_path / name).mkdir(exist_ok=True)
        (tmp_path / name / "m.py").write_text(text)
    return compile_tree(tmp_path / "src", spec_path=tmp_path / "spec")


GOOD = "from pdc import u8\ndef cap(x: u8) -> u8:\n    if x > 10:\n        return 10\n    return x\n"


def test_missing_tests_are_found_and_extra_examples_counted(tmp_path):
    result = gate(tmp_path, GOOD)
    assert result.ok, result.diagnostics
    entry = result.paths["m.py"].entries[0]
    assert entry.complete and len(entry.tests) == 2 and len(entry.unneeded) == 1
    made = [t for t in entry.tests if t.line is None]
    assert len(made) == 1 and made[0].args[0] > 10 and made[0].result == 10


@pytest.mark.parametrize("rule, code", [
    ("dead-code", GOOD.replace("    return x\n", "    if x == 77:\n        return x\n    return x\n")),
    ("dead-code", GOOD.replace("    return x\n", "    return x if x < 200 else 10\n")),
    ("dead-code", GOOD.replace("    return x\n", "    y: u8 = 0\n    for i in range(x, 0):\n        y = 1\n    return x\n")),
    # Dead only when seen from the entry point: the helper alone could reach it.
    ("dead-code", "from pdc import ensures, u8\ndef cap(x: u8) -> u8:\n    return _h(min(x, 10))\n"
                  "@ensures(lambda result, y: result == min(y, 10))\ndef _h(y: u8) -> u8:\n"
                  "    if y > 10:\n        return 10\n    return y\n"),
    ("unneeded-test", GOOD.replace("import u8\n", "import case, u8\n@case(5, result=5)\n")),
])
def test_unneeded_code_and_tests_fail(tmp_path, rule, code):
    found = gate(tmp_path, code).diagnostics
    assert {d.rule for d in found} == {rule}, found


def test_generated_tests_run_and_catch_a_change(tmp_path):
    out = tmp_path / "test_required.py"
    args = ["paths", str(AGENT / "src"), "--spec", str(AGENT / "spec"), "-o", str(out)]
    assert main(args) == 0 and main(args) == 0  # it may replace its own file

    def run(folder):
        return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(out)], cwd=tmp_path,
                              env={"PYTHONPATH": str(folder), "PATH": ""}, capture_output=True, text=True)

    done = run(AGENT / "src")
    assert "7 passed" in done.stdout, done.stdout
    for file in (AGENT / "src").glob("*.py"):
        (tmp_path / file.name).write_text(file.read_text().replace("reply[0] = 2", "reply[0] = 3"))
    assert "failed" in run(tmp_path).stdout
    out.write_text("# mine\n")
    assert main(args) == 2 and out.read_text() == "# mine\n"


def expression(rng, names):
    a, b = rng.choice(names), rng.choice([*names, str(rng.randint(0, 9))])
    return f"({a} {rng.choice(['+', '&', '|', '^', '>>'])} {b}) & 15"


def condition(rng, names):
    c = f"{expression(rng, names)} {rng.choice(['<', '==', '>', '!='])} {rng.randint(0, 12)}"
    return c if rng.random() < 0.7 else f"{c} {rng.choice(['and', 'or'])} {rng.choice(names)} > {rng.randint(0, 9)}"


def program(rng):
    def value(names, call):
        kind = rng.random()
        if call and kind < 0.4:
            return f"h({expression(rng, names)})"
        if kind < 0.7:
            return f"({expression(rng, names)}) if {condition(rng, names)} else ({expression(rng, names)})"
        return expression(rng, names)

    helper = (f"@verify\ndef h(p: u8) -> u8:\n    q: u8 = p & 15\n    if {condition(rng, ['p', 'q'])}:\n"
              f"        q = {value(['p', 'q'], False)}\n    return q\n")
    loop = rng.choice([
        f"    for i in range(b & 3):\n        if {condition(rng, ['a', 'r', 'i'])}:\n            r = {value(['r', 'i'], True)}\n",
        "    while r > 0:\n        decreases(r)\n        r = r >> 1\n",
        f"    if {condition(rng, ['a', 'r'])}:\n        return {value(['a', 'b'], True)}\n",
        f"    for i in range(a & 1):\n        if {condition(rng, ['b', 'i'])}:\n            return 3\n",
    ])
    return (f"from pdc import decreases, requires, u8, verify\n{helper}"
            f"@requires(lambda a, b: a < 16 and b < 16)\ndef f(a: u8, b: u8) -> u8:\n    r: u8 = {value(['a', 'b'], True)}\n"
            f"    if {condition(rng, ['a', 'r'])}:\n        r = {value(['b', 'r'], True)}\n{loop}"
            f"    return {value(['a', 'b', 'r'], True)}\n")


@pytest.mark.parametrize("seed", range(80))
def test_claims_hold_for_every_input(seed):
    code = program(random.Random(seed))
    module = parse(code.encode(), "m.py")
    assert not module.errors and not any(r.failures for r in prove_module(module)), code
    paths = analyse(module, ["f"])
    entry = paths.entries[0]
    tracer = _Tracer(module, _branches(module))
    real = {tracer.run("f", [a, b])[0] for a, b in itertools.product(range(16), repeat=2)}
    found = {t.path for t in entry.tests}
    assert len(found) == len(entry.tests) and found <= real, code
    if entry.complete:
        assert found == real, code
    taken = set().union(*real)
    every = {name + way for name, _, _ in _branches(module).values() for way in "+-"}
    assert len(paths.dead) <= len(every - taken), code
    assert len(paths.dead) + len(paths.unresolved) == len(every - set().union(*found)), code
    if "for i" not in code and "while" not in code:
        assert entry.complete, code  # without loops nothing is left open


def test_tracer_agrees_with_plain_execution():
    for seed in range(20):
        code = program(random.Random(seed))
        module = parse(code.encode(), "m.py")
        scope: dict = {}
        exec(code, scope)
        tracer = _Tracer(module, _branches(module))
        assert all(tracer.run("f", [a, b])[1] == scope["f"](a, b) for a in range(16) for b in range(16))
