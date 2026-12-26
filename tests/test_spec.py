"""An implementer who is careless or dishonest, against the example specification."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from pdc.build import UsageError, compile_tree, load_spec
from pdc.cli import main
from pdc.module import parse
from pdc.mutation import mutants, strength
from pdc.prover import prove_module
from pdc.spec import attach

AGENT = Path(__file__).parent.parent / "examples/agent"
CODE = (AGENT / "src/access.py").read_text()
SPEC = (AGENT / "spec/access.py").read_text()


@pytest.fixture
def gate(tmp_path):
    def run(code=CODE, spec=SPEC, name="access.py", **options):
        for folder, text, file in (("src", code, name), ("spec", spec, "access.py")):
            shutil.rmtree(tmp_path / folder, ignore_errors=True)
            (tmp_path / folder).mkdir()
            (tmp_path / folder / file).write_text(text)
        result = compile_tree(tmp_path / "src", spec_path=tmp_path / "spec", **options)
        return {d.rule for d in result.diagnostics}, " ".join(map(str, result.diagnostics))

    run.root = tmp_path
    return run


def test_example_passes_and_is_traceable(tmp_path):
    out = tmp_path / "out"
    args = ["build", str(AGENT / "src"), "--spec", str(AGENT / "spec"), "-o", str(out), "--cross-check"]
    assert main(args) == 0
    found = json.loads((out / "pdc-manifest.json").read_text())["requirements"]
    assert set(found) == {"ACCESS-1", "ACCESS-2", "ACCESS-3", "TAG-1", "HB-1", "HB-2", "HB-3"}
    assert "ACCESS-1" in (out / found["ACCESS-1"]["proof"]).read_text()


GRANT = "    granted = role & requested\n"
TAG = "    return expected ^ given == 0\n"


@pytest.mark.parametrize("rule, text, before, after", [
    # Backdoors: one input among millions, or one among 2**128.
    ("postcondition", "role=90, requested=165", GRANT, "    if role == 90 and requested == 165:\n        return 128\n" + GRANT),
    ("postcondition", "TAG-1", TAG, "    return (expected ^ given == 0) | (given == 0xDEADBEEFCAFEF00D)\n"),
    # One missing bit.
    ("postcondition", "TAG-1", TAG, "    return (expected ^ given) & 0x7FFFFFFFFFFFFFFF == 0\n"),
    ("postcondition", "TAG-1", TAG, "    return (expected ^ given) & 0xFFFFFFFFFFFFFFFE == 0\n"),
    ("postcondition", "ACCESS-3", "    if confirmed:\n        return granted\n", ""),
    ("postcondition", "ACCESS", "ADMIN = 0x80", "ADMIN = 0x40"),
    # Doing less than asked.
    ("spec", "rejects an input", "def grant(", "@requires(lambda requested: requested < 128)\ndef grant("),
    ("vacuous", "", "def grant(", "@requires(lambda role: role > 255)\ndef grant("),
    ("spec", "TAG-1: function", "def tag_matches(", "def _tag_matches("),
    ("spec", "TAG-1: function", "expected: u64, given: u64", "expected, given"),
    ("spec", "must take", "expected: u64, given: u64", "given: u64, expected: u64"),
    ("spec", "", "requested: u8", "requested: i8"),
    # Doing more than asked.
    ("beyond-spec", "'extra'", "def grant(", "def extra(x: u8) -> u8:\n    return x\n\n\ndef grant("),
    ("beyond-spec", "'extra'", "def grant(", "def extra(x):\n    return x\n\n\ndef grant("),
    ("beyond-spec", "'_unused'", "def grant(", "def _unused(x: u8) -> u8:\n    return x\n\n\ndef grant("),
    ("beyond-spec", "module-level Import", "ADMIN = 0x80", "import socket\nADMIN = 0x80"),
    ("beyond-spec", "module-level Expr", "ADMIN = 0x80", "print('hi')\nADMIN = 0x80"),
    ("beyond-spec", "module-level Assign", "ADMIN = 0x80", "ADMIN = 0x80\nLOG = []"),
    # Writing its own requirements.
    ("unsupported", "belongs in the specification", "def grant(",
     "@open_result('trust me')\ndef grant("),
    # Correct answers that reveal the secret by what runs.
    ("secret", "branch", TAG, "    if expected != given:\n        return False\n    return True\n"),
    ("secret", "skips work", TAG,
     "    return expected & 0xFFFF == given & 0xFFFF and expected >> 16 == given >> 16\n"),
    ("secret", "branch", TAG, "    d = expected ^ given\n    e = d\n    return True if e == 0 else False\n"),
    ("secret", "branch", TAG, "    return _same(expected, given)\n\n\n"
     "@ensures(lambda result, a, b: result == (a == b))\ndef _same(a: u64, b: u64) -> bool:\n"
     "    if a == b:\n        return True\n    return False\n"),
    ("secret", "min()", TAG, "    return min(expected, given) == max(expected, given)\n"),
    ("secret", "division", TAG, "    return (expected ^ given) // 1 == 0\n"),
])
def test_bad_implementations_fail(gate, rule, text, before, after):
    assert before in CODE
    code = CODE.replace(before, after).replace("import u8, u64", "import ensures, i8, open_result, requires, u8, u64")
    rules, message = gate(code)
    assert rule in rules and text in message, message


@pytest.mark.parametrize("before, after", [
    (TAG, "    return expected == given\n"),
    (GRANT, "    granted = _both(role, requested)\n"),
    ("def grant(", "@ensures(lambda result, role: result <= role)\ndef grant("),
    # Branching on something public is fine.
    (TAG, "    if given == 0:\n        return expected == 0\n    return expected ^ given == 0\n"),
])
def test_other_correct_implementations_pass(gate, before, after):
    code = CODE.replace(before, after).replace("import u8, u64", "import ensures, u8, u64")
    if "_both" in after:
        code += ("\n\n@ensures(lambda result, a, b: result == a & b)\n"
                 "def _both(a: u8, b: u8) -> u8:\n    return ~(~a | ~b)\n")
    rules, message = gate(code)
    assert not rules, message


def test_no_mutant_of_the_code_survives_the_specification():
    spec = load_spec(AGENT / "spec")
    module = parse(CODE.encode(), "access.py")
    assert not attach(spec, "access.py", module, "access.py")
    assert not any(r.failures for r in prove_module(module))
    for fn in module.functions.values():
        result = strength(module, fn, 10_000)
        assert not result.survivors and result.caught
        assert result.caught + result.harmless + result.invalid == len(list(mutants(fn)))


@pytest.mark.parametrize("text, before, after", [
    ("does not fix the result", '''         lambda result, expected, given: result == (expected == given))''',
     '''         lambda result, expected, given: not result or expected == given)'''),
    ("contradicts TAG-1", "@case(7, 5, result=False)", "@case(7, 5, result=True)"),
    ("needs a @case", "@case(7, 7, result=True)\n@case(7, 5, result=False)\n", ""),
    ("also defined", '"TAG-1"', '"ACCESS-1"'),
    ("must be capitals", '"TAG-1"', '"tag 1"'),
    ("non-empty string", '"Accept a message tag only if all 64 bits match."', '""'),
    ("unknown parameter", '@secret("expected", reveals="whether the tag that was given is right")', '@secret("password")'),
    ("body", "given: u64) -> bool: ...", "given: u64) -> bool:\n    return True"),
    ("does not belong", "ADMIN = 0b1000_0000", "import os\nADMIN = 0b1000_0000"),
    ("use requirement", '@secret("expected", reveals="whether the tag that was given is right")', "@ensures(lambda result: result)"),
    ("has no requirement", '@secret("expected", reveals="whether the tag that was given is right")', "def f(x: u8) -> u8: ...\n\n\n@secret(\"expected\")"),
])
def test_gaps_in_the_specification_fail(gate, text, before, after):
    assert before in SPEC
    spec = SPEC.replace(before, after).replace("import case", "import ensures, case")
    if text == "has no requirement":  # move the decorators of tag_matches below the new function
        spec = SPEC + "\n\n@case(1, result=1)\ndef f(x: u8) -> u8: ...\n"
    rules, message = gate(spec=spec)
    assert "spec" in rules and text in message, message
    assert main(["spec", str(gate.root / "spec")]) == 1


def test_an_open_result_is_accepted_and_shown(gate, capsys):
    spec = SPEC.replace("result == (expected == given))\n",
                        "not result or expected == given)\n@open_result(\"may refuse\")\n").replace(
                            "import case", "import case, open_result")
    assert not gate(spec=spec)[0]
    assert main(["check", str(gate.root / "src"), "--spec", str(gate.root / "spec")]) == 0
    assert "left open: may refuse" in capsys.readouterr().out


def test_missing_and_extra_files_fail(gate):
    rules, message = gate(name="other.py")
    assert {"spec", "beyond-spec"} <= rules and "missing" in message


def test_specification_must_be_agreed_first(gate):
    def git(*args):
        subprocess.run(["git", "-C", str(gate.root), "-c", "user.name=t", "-c", "user.email=t@example.com",
                        "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)

    gate()
    git("init", "-b", "main")
    git("add", "spec")
    git("commit", "-m", "spec")
    git("checkout", "-b", "work")
    assert not gate(base="main")[0]
    easier = SPEC.replace("result == (expected == given)", "result == (expected & 1 == given & 1)").replace(
        "@case(7, 5, result=False)\n", "")
    wrong = CODE.replace(TAG, "    return (expected ^ given) & 1 == 0\n")
    assert not gate(wrong, easier)[0]  # consistent with each other, so only the base can tell
    rules, message = gate(wrong, easier, base="main")
    assert rules == {"spec"} and "change of its own" in message


def test_specification_inside_the_source_is_refused():
    with pytest.raises(UsageError):
        compile_tree(AGENT, spec_path=AGENT / "spec")
