"""Contract strength (mutate) and contract protection (--base)."""

import random
import re
import subprocess
import textwrap
from pathlib import Path

import pytest

from pdc.build import UsageError, compile_tree
from pdc.cli import main
from pdc.emit import emit
from pdc.module import parse
from pdc.mutation import mutants, strength
from pdc.prover import prove_module

from test_fuzz import PARAMS, boundary, expression

ROOT = Path(__file__).parent.parent
IMPORT = ("from pdc import (case, decreases, ensures, invariant, requires, verify, "
          "i8, i32, i64, u8, u32, u64)\n")


def measure(code: str):
    module = parse((IMPORT + textwrap.dedent(code)).encode(), "m.py")
    assert not module.errors and not any(r.failures for r in prove_module(module))
    return strength(module, next(iter(module.functions.values())), 10_000)


def test_examples_strength():
    module = parse((ROOT / "examples/good/bits.py").read_bytes(), "bits.py")
    found = {name: strength(module, fn, 10_000) for name, fn in module.functions.items()}
    assert {n for n, s in found.items() if s.survivors} == {"popcount"}
    assert found["saturating_add"].harmless == 1
    assert found["gcd"].ambiguity and not found["rotl32"].ambiguity


def test_missing_and_weak_contracts():
    assert "no ensures" in measure("@verify\ndef f(x: u8) -> u8:\n    return x\n").survivors[0].message
    weak = measure("@ensures(lambda result: result <= 300)\ndef f(x: u8) -> u32:\n    return x + 1\n")
    assert any("instead of" in s.message for s in weak.survivors)


def test_annotations_are_not_mutated():
    s = parse((IMPORT + "@ensures(lambda result, n: result == n)\ndef f(n: u8) -> u8:\n    '''doc'''\n"
               "    t: u8 = n\n    while t > 9:\n        invariant(t <= n + 0)\n        decreases(t + 5)\n"
               "        assert t > 3\n        t = 9\n    return n\n").encode(), "m.py")
    changed = " ".join(what for _, what, _ in mutants(s.functions["f"]))
    assert "9" in changed and not re.search(r"n \+ 0|t \+ 5|t > 3|doc", changed)


@pytest.mark.parametrize("seed", range(48))
def test_verdicts_on_mutants_agree_with_cpython(seed):
    """Harmless must mean harmless, and every reported difference must really happen."""
    rng = random.Random(seed)
    params = ", ".join(f"{k}: {t}" for k, t in PARAMS.items())
    while True:  # until a random program proves
        code = (f"{IMPORT}@ensures(lambda result: result == result)\ndef f({params}) -> i64:\n"
                f"    if {expression(rng, 1)} < {expression(rng, 1)}:\n        return {expression(rng, 1)}\n"
                f"    return {expression(rng, 1)}\n")
        module = parse(code.encode(), "m.py")
        if not prove_module(module, 1000)[0].failures:
            break
    fn = module.functions["f"]

    def runnable(node):
        module.tree.body[-1] = node
        scope: dict = {}
        exec(emit(module, code.encode()), scope)
        return scope["f"]

    original = runnable(fn.node)
    verdict = strength(module, fn, 1000)
    reported = {s.message.split(" and it still proves")[0]: s.message for s in verdict.survivors}
    for _, what, mutant in mutants(fn):
        changed = runnable(mutant.node)
        if what in reported:
            m = re.search(r"for (.*) it returns (-?\d+) instead of (-?\d+)", reported[what])
            if m and sum(w == what for _, w, _ in mutants(fn)) == 1:
                inputs = {k: int(v) for k, v in (x.split("=") for x in m[1].split(", "))}
                assert (changed(**inputs), original(**inputs)) == (int(m[2]), int(m[3]))
            continue
        module.functions["f"] = mutant
        proves = not prove_module(module, 1000)[0].failures
        module.functions["f"] = fn
        if proves:
            for _ in range(200):
                inputs = {k: boundary(rng, t) for k, t in PARAMS.items()}
                assert changed(**inputs) == original(**inputs), (what, code)


OLD = """
    LIMIT = 100

    @requires(lambda x: x < 200)
    @ensures(lambda result, x: result >= x and result <= x + LIMIT)
    @case(1, result=2)
    def f(x: u8) -> u32:
        return x + 1
"""


@pytest.fixture
def repo(tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.com",
                        "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)

    def write(code, commit=False):
        (tmp_path / "src").mkdir(exist_ok=True)
        (tmp_path / "src/m.py").write_text(IMPORT + textwrap.dedent(code))
        if commit:
            git("add", "-A")
            git("commit", "-m", "x")

    git("init", "-b", "main")
    write(OLD, commit=True)
    git("checkout", "-b", "work")
    write.git, write.root = git, tmp_path  # type: ignore[attr-defined]
    return write


def compare(repo):
    result = compile_tree(repo.root / "src", base="main")
    assert {d.rule for d in result.diagnostics} <= {"contract"}, result.diagnostics
    return result


@pytest.mark.parametrize("before, after", [
    ("", ""),
    ("x < 200", "x <= 200"),                                                # accepts more
    ("x < 200", "not x >= 200"),                                            # same meaning
    ("result >= x and result <= x + LIMIT", "result == x + 1"),              # promises more
    ("def f(x: u8)", "def f(x: u32)"),                                      # wider input
    ("-> u32", "-> u8"),                                                    # narrower output
    ("return x + 1", "return 1 + x"),
    ("LIMIT = 100", "LIMIT = 50"),                                          # stronger through a constant
    ("@case(1, result=2)", "@case(1, result=2)\n    @case(2, result=3)"),
])
def test_allowed_changes(repo, before, after):
    repo(OLD.replace(before, after))
    result = compare(repo)
    assert result.ok, result.diagnostics
    assert result.protected == 1


@pytest.mark.parametrize("before, after", [
    ("x < 200", "x < 199"),
    ("result >= x and result <= x + LIMIT", "result >= x"),
    ("result >= x and result <= x + LIMIT", "True"),
    ("LIMIT = 100", "LIMIT = 101"),                                         # weaker through a constant
    ("def f(x: u8) -> u32:\n        return x + 1", "def f(x: u8) -> i32:\n        return x + 1"),
    ("    @case(1, result=2)\n", ""),
    ("def f(x", "def g(x"),
    ("f(x: u8)", "f(x: u8, y: u8)"),
])
def test_weaker_contracts_fail(repo, before, after):
    code = OLD.replace(before, after)
    assert code != OLD
    if "y: u8" in after:
        code = code.replace("@case(1,", "@case(1, 0,")
    if "i32" in after:  # a result type that allows negatives, with nothing else ruling them out
        code = code.replace("result >= x and ", "")
    repo(code)
    assert not compare(repo).ok


def test_unverifying_a_function_fails(repo):
    repo("def f(x):\n    return x + 1\n")
    assert "unverified" in compare(repo).diagnostics[0].message
    (repo.root / "src/m.py").rename(repo.root / "src/n.py")
    assert "removed" in compare(repo).diagnostics[0].message


def test_an_undefined_contract_cannot_fake_a_promise(repo):
    repo(OLD.replace("result >= x and result <= x + LIMIT", "1 // 0 == 0 or result >= 0"))
    assert not compile_tree(repo.root / "src", base="main").ok


def test_new_suppression_fails(repo):
    repo(OLD + "\n    eval('1')  # pdc: allow[S101] trust me\n")
    assert "security finding" in compare(repo).diagnostics[0].message


def test_approval_counts_only_from_the_base(repo):
    weaker = OLD.replace("x < 200", "x < 199")
    repo(weaker)
    fingerprint = re.search(r"approves (\w{16})", compare(repo).diagnostics[0].message)[1]
    approvals = repo.root / ".pdc-approvals"
    approvals.write_text(f"{fingerprint} agreed\n")
    repo(weaker, commit=True)
    assert not compare(repo).ok  # the change approved itself

    repo.git("checkout", "main")
    approvals.write_text(f"# reasons are mandatory\n{fingerprint}\n")
    repo(OLD, commit=True)
    repo.git("checkout", "-B", "work")
    repo(weaker)
    assert not compare(repo).ok

    repo.git("checkout", "-f", "main")
    approvals.write_text(f"{fingerprint} agreed\n")
    repo(OLD, commit=True)
    repo.git("checkout", "-B", "work")
    repo(weaker)
    assert compare(repo).ok and compare(repo).approved
    repo(OLD.replace("x < 200", "x < 198"))  # approval is for one exact change
    assert not compare(repo).ok


def test_compares_with_the_merge_base(repo):
    repo.git("checkout", "main")
    repo(OLD + "\n    @verify\n    def later(x: u8) -> u8:\n        return x\n", commit=True)
    repo.git("checkout", "work")
    assert compare(repo).protected == 1


def test_whole_repository_and_single_file(repo):
    repo(OLD.replace("x < 200", "x < 199"))
    assert not compile_tree(repo.root, base="main").ok
    assert not compile_tree(repo.root / "src/m.py", base="main").ok


def test_bad_base_is_not_a_pass(repo, tmp_path_factory):
    for ref in ("missing", "--help", ""):
        with pytest.raises(UsageError):
            compile_tree(repo.root / "src", base=ref)
    assert main(["check", str(repo.root / "src"), "--base=missing"]) == 2
