"""The tests that the code requires: enough, not more, and every claim about them true."""

import itertools
import random
import subprocess
import sys
from pathlib import Path

import pytest

from pdc.build import compile_tree
from pdc.cli import main
from pdc.module import parse
from pdc.prover import prove_module
from pdc.required import Tracer, _checks, _name_nodes, analyse, bugs, double_coverage

AGENT = Path(__file__).parent.parent / "examples/agent"
SPEC = """from pdc import case, requirement, u8
@requirement("R-1", "Cap at ten.", lambda result, x: result == min(x, 10))
@case(3, result=3)
@case(4, result=4)
def cap(x: u8) -> u8: ...
"""


def gate(tmp_path, code, spec=SPEC, **options):
    for name, text in (("src", code), ("spec", spec)):
        (tmp_path / name).mkdir(exist_ok=True)
        (tmp_path / name / "m.py").write_text(text or "")
    return compile_tree(tmp_path / "src", spec_path=tmp_path / "spec" if spec else None, **options)


GOOD = "from pdc import u8\ndef cap(x: u8) -> u8:\n    if x > 10:\n        return 10\n    return x\n"
HELPER = ("from pdc import ensures, requires, u8\ndef cap(x: u8) -> u8:\n    return _h(min(x, LIMIT))\n"
          "@ensures(lambda result, y: result == min(y, 10))\ndef _h(y: u8) -> u8:\n"
          "    if y > 10:\n        return 10\n    return y\n")


def test_missing_tests_are_made_and_human_examples_kept(tmp_path):
    result = gate(tmp_path, GOOD)
    assert result.ok, result.diagnostics
    unit = result.required["m.py"].units[0]
    assert [t.args for t in unit.tests if t.case] == [[3], [4]]  # the second repeats the first, but is the owner's
    assert {t.args[0] for t in unit.tests if not t.case} == {9, 10, 11}  # the boundary
    assert not unit.missed and unit.judged == 0 and result.cases == 5


@pytest.mark.parametrize("rule, code", [
    ("dead-code", GOOD.replace("    return x\n", "    if x == 77:\n        return x\n    return x\n")),
    ("dead-code", GOOD.replace("    return x\n", "    return x if x < 200 else 10\n")),
    ("dead-code", GOOD.replace("if x > 10:", "if x > 10 or x == 99:")),
    ("dead-code", GOOD.replace("    return x\n", "    y: u8 = 0\n    for i in range(x, 0):\n        y = 1\n    return x\n")),
    # Dead only when seen from the entry point: the helper alone could reach it.
    ("dead-code", HELPER.replace("LIMIT", "10")),
    ("unneeded-test", GOOD.replace("import u8\n", "import case, u8\n@case(5, result=5)\n")),
])
def test_unneeded_code_and_tests_fail(tmp_path, rule, code):
    found = gate(tmp_path, code).diagnostics
    assert {d.rule for d in found} == {rule}, found


@pytest.mark.parametrize("code", [
    HELPER.replace("LIMIT", "11"),
    GOOD.replace("import u8\n", "import case, u8\n@case(10, result=10)\n"),  # a boundary nobody else tests
])
def test_needed_code_and_tests_pass(tmp_path, code):
    result = gate(tmp_path, code)
    assert result.ok, result.diagnostics


def test_returned_comparison_needs_both_answers():
    code = "from pdc import case, ensures, u8\n@ensures(lambda result, a, b: result == (a == b))\n" \
           "@case(7, 7, result=True)\n@case(7, 5, result=False)\ndef same(a: u8, b: u8) -> bool:\n    return a == b\n"
    unit = analyse(parse(code.encode(), "m.py"), ["same"]).units[0]
    assert unit.judged == 2 and not unit.unneeded and len(unit.tests) == 2 and not unit.missed


def test_tests_add_up_instead_of_multiplying():
    ifs = "".join(f"    if x & {1 << i} != 0:\n        r = r ^ {i + 1}\n" for i in range(8))
    code = f"from pdc import u8, verify\n@verify\ndef f(x: u8) -> u8:\n    r: u8 = 0\n{ifs}    return r\n"
    found = analyse(parse(code.encode(), "m.py"), ["f"])
    assert not found.dead and not found.untested and len(found.units[0].tests) <= 16  # of 256 paths


def test_state_machine_called_from_a_loop(tmp_path):
    code = ("from pdc import invariant, u8, verify\n@verify\ndef _step(s: u8, e: u8) -> u8:\n"
            "    if s == 0 and e == 1:\n        return 1\n    if s == 1 and e == 2:\n        return 2\n    return 0\n"
            "@verify\ndef run(events: bytes) -> bool:\n    s: u8 = 0\n    for i in range(len(events)):\n"
            "        s = _step(s, events[i])\n    return s == 2\n")
    result = gate(tmp_path, code, spec=None, tests=True)
    assert result.ok, result.diagnostics


def test_double_coverage_score(tmp_path):
    many = "".join(f"@case({x}, result={min(x, 10)})\n" for x in range(20))
    code = GOOD.replace("import u8\n", f"import case, ensures, u8\n@ensures(lambda result, x: result == min(x, 10))\n{many}")
    result = gate(tmp_path, code, spec=None, tests=True)
    unit = result.required["m.py"].units[0]
    assert result.ok and unit.judged == 20 and len(unit.tests) <= 5 and not unit.missed
    assert double_coverage([unit]) == (20 - len(unit.tests)) / 20
    lean = gate(tmp_path, code.replace(many, "".join(f"@case({t.args[0]}, result={t.result})\n" for t in unit.tests)),
                spec=None, tests=True)
    assert double_coverage(lean.required["m.py"].units) == 0


def test_generated_tests_run_and_catch_changes(tmp_path):
    out = tmp_path / "test_out.py"
    args = ["tests", str(AGENT / "src"), "--spec", str(AGENT / "spec"), "-o", str(out)]
    assert main(args) == 0
    written = []
    for _ in range(2):  # it may replace its own file, and separate runs write the same
        subprocess.run([sys.executable, "-m", "pdc", *args], check=True, capture_output=True)
        written.append(out.read_text())
    assert written[0] == written[1]

    def run(folder):
        return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(out)], cwd=tmp_path,
                              env={"PYTHONPATH": str(folder), "PATH": ""}, capture_output=True, text=True).stdout

    assert "failed" not in run(AGENT / "src") and " passed" in run(AGENT / "src")
    # Each of these once passed all generated tests.
    for i, (file, before, after) in enumerate([
        ("access.py", "return expected ^ given == 0", "return True"), ("heartbeat.py", " or request[0] != 1", ""),
        ("heartbeat.py", "size > len(request)", "size > len(request) + 1"),
        ("heartbeat.py", "range(HEADER, size)", "range(HEADER, min(size, 5))"),
        ("heartbeat.py", "len(request) < HEADER", "len(request) <= HEADER"),
    ]):
        folder = tmp_path / str(i)
        folder.mkdir()
        for source in (AGENT / "src").glob("*.py"):
            text = source.read_text()
            assert source.name != file or before in text
            (folder / source.name).write_text(text.replace(before, after) if source.name == file else text)
        assert "failed" in run(folder), (before, after)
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


GRID = list(itertools.product(range(16), repeat=2))


@pytest.mark.parametrize("seed", range(80))
def test_claims_hold_for_every_input(seed):
    code = program(random.Random(seed))
    module = parse(code.encode(), "m.py")
    assert not module.errors and not any(r.failures for r in prove_module(module)), code
    found = analyse(module, ["f"])
    tracer = Tracer(module)
    names = {name: _name_nodes(module.functions[name]) for name in ("f", "h")}
    calls_h = len(found.units) == 2
    from_entry = set().union(*((tracer.run("f", list(x)), tracer.hits)[1] for x in GRID))
    for unit in found.units:
        fn = module.functions[unit.name]
        grid = GRID if unit.name == "f" else [(p,) for p in range(256)]
        real = set().union(*((tracer.run(unit.name, list(x)), tracer.hits)[1] for x in grid))
        real = {c for c in real if c.startswith(unit.name + ":")}
        covered = set().union(*(t.checks for t in unit.tests))
        tested = {c for c in covered if "|" in c}
        assert tested <= real, code
        assert len(real - tested) <= len(unit.unconfirmed) + len(found.dead), code
        if "for i" not in code and "while" not in code:
            assert not unit.unconfirmed and tested == real, code  # without loops nothing is left open
        for t in unit.tests:  # no test repeats the others
            assert not t.checks <= set().union(*(o.checks for o in unit.tests if o is not t)), code
        planted = list(bugs(fn))
        ids = {f"bug {i}" for i in range(len(planted))}
        assert len(covered & ids) == unit.caught and len(ids - covered) >= unit.harmless + len(unit.missed), code
        harmless = 0
        for id_ in ids - covered:
            run = tracer.with_bug(planted[int(id_[4:])][2])
            harmless += all(tracer.run(run, list(x)) == tracer.run(unit.name, list(x)) for x in grid)
        assert unit.harmless <= harmless, code
    never = [c for name in names if name == "f" or calls_h for c in _checks(names[name])
             if c not in from_entry and c.split("|")[1] in ("true", "false", "once")]
    assert len(found.dead) <= len(never), code


def test_tracer_agrees_with_plain_execution():
    for seed in range(20):
        code = program(random.Random(seed))
        module = parse(code.encode(), "m.py")
        scope: dict = {}
        exec(code, scope)
        for name in module.functions:
            _name_nodes(module.functions[name])
        tracer = Tracer(module)
        assert all(tracer.run("f", list(x))[1] == scope["f"](*x) for x in GRID)


@pytest.mark.parametrize("body", [
    "    while True:\n        x = x + 1\n", "    for i in range(x << 60):\n        x = 1\n",
    "    x = x << (1 << 40)\n", "    for i in range(5000):\n        x = x * x + 3\n", "    b = bytearray(1 << 40)\n",
])
def test_planted_bugs_cannot_exhaust_the_machine(body):
    module = parse(b"from pdc import u8\ndef f(x: u8) -> u8:\n    return x\n", "m.py")
    bad = parse(f"from pdc import u8\ndef f(x: u8) -> u8:\n{body}    return 0\n".encode(), "m.py").functions["f"]
    _name_nodes(bad)
    tracer = Tracer(module)
    assert tracer.run(tracer.with_bug(bad), [5])[0] == "too much"
