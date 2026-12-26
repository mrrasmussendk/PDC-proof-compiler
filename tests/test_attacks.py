"""Programs that once passed the gate although they were wrong. None may ever pass again."""

import sys

import pytest

from pdc.build import UsageError, audit, compile_tree, publish
from pdc.module import parse
from pdc.protection import weaknesses

FIVE = 'from pdc import case, requirement, u8, i64, u64\nN = 5\n@requirement("R-1", "Five.", lambda result, x: result == (x == N))\n' \
       "@case(5, result=True)\ndef f(x: u8) -> bool: ...\n"
CODE = "from pdc import u8\nN = 5\ndef f(x: u8) -> bool:\n    return x == N\n"


def gate(tmp_path, files, spec=None):
    for folder, contents in (("src", files), ("spec", spec or {})):
        for name, text in contents.items():
            (tmp_path / folder / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / folder / name).write_text(text)
    return compile_tree(tmp_path / "src", spec_path=tmp_path / "spec" if spec else None)


def rules(result):
    return {d.rule for d in result.diagnostics}


def test_baseline_passes_and_its_specification_proofs_can_be_replayed(tmp_path):
    result = gate(tmp_path, {"m.py": CODE, "p/__init__.py": ""}, {"m.py": FIVE})
    assert result.ok, result.diagnostics
    proof, obligations = result.proofs["pdc-proof/m.py/f.spec.smt2"]
    assert obligations >= 2 and b"only one result per input" in proof
    publish(result, tmp_path / "src", tmp_path / "out", True)
    assert audit(tmp_path / "out", replay_proofs=True, cross_check=True)[1] == []


@pytest.mark.parametrize("rule, files", [
    pytest.param("unsupported", {"m.py": CODE.replace("def f(", "def f[N](")}, marks=pytest.mark.skipif(
        sys.version_info < (3, 12), reason="type parameters are new in 3.12")),
    ("beyond-spec", {"m.py": CODE + "K: print('runs on import') = 1\n"}),
    ("beyond-spec", {"m.py": CODE, "hashlib.py": ""}),
    ("beyond-spec", {"m.py": CODE, "notes.txt": ""}),
])
def test_code_hidden_from_the_specification(tmp_path, rule, files):
    assert rule in rules(gate(tmp_path, files, {"m.py": FIVE}))


@pytest.mark.parametrize("name", ["N", "f", "min", "ValueError"])
def test_submodule_replaces_a_global_of_its_package(tmp_path, name):
    code = CODE if name != "min" else CODE.replace("x == N", "min(x, 5) == N")
    assert "unsupported" in rules(gate(tmp_path, {"p/__init__.py": code, f"p/{name}.py": ""}))
    assert gate(tmp_path / "ok", {"p/__init__.py": code, "p/other.py": ""}).ok


@pytest.mark.parametrize("extra", [
    "class C((N := 100, object)[1]):\n    pass\n", "class C(metaclass=(N := type)):\n    pass\n",
    "def g(a: (N := 9)):\n    pass\n", "def g() -> (N := 9):\n    pass\n", "def g(*a: (N := 9)):\n    pass\n",
    "__builtins__ = 5\n", "__debug__ = 5\n",
])
def test_names_rebound_in_unusual_places(tmp_path, extra):
    assert not gate(tmp_path, {"m.py": CODE + extra}).ok


def test_output_must_compile(tmp_path):
    assert {"translation", "syntax"} & rules(gate(tmp_path, {"m.py": "from __future__ import nothing\n" + CODE}))


NARROW = "from pdc import i64, requires\n@requires(lambda index: all(index == k for k in range(5, 6)))\n" \
         "def f(index: i64) -> i64:\n    return index\n"


def test_quantifier_does_not_capture_a_parameter_of_the_same_name(tmp_path):
    spec = 'from pdc import case, i64, requirement\n@requirement("R-1", "Same.", lambda result, index: result == index)\n' \
           "@case(5, result=5)\ndef f(index: i64) -> i64: ...\n"
    assert rules(gate(tmp_path, {"m.py": NARROW}, {"m.py": spec})) == {"spec"}
    wide = parse(NARROW.replace("range(5, 6)", "range(5, 5)").encode(), "m.py")
    narrow = parse(NARROW.encode(), "m.py")
    assert weaknesses(wide, wide.functions["f"], narrow, narrow.functions["f"], 5000)


@pytest.mark.parametrize("type_, claim", [
    ("u64", "all(k < 0x8000000000000000 for k in range(n, n + 1))"), ("i64", "all(k >= 0 for k in range(n, n + 1))"),
    ("u64", "all(k < 0xFFFFFFFFFFFFFFFF for k in range(n, n + 1))"), ("i64", "all(k > -5 for k in range(n, 0))"),
])
def test_quantifier_covers_the_whole_range(tmp_path, type_, claim):
    code = f"from pdc import ensures, {type_}\n@ensures(lambda result, n: result == {claim})\n" \
           f"def f(n: {type_}) -> bool:\n    return True\n"
    assert rules(gate(tmp_path, {"m.py": code})) <= {"postcondition", "bounds"} and not gate(tmp_path, {"m.py": code}).ok


def test_file_name_cannot_forge_a_proof(tmp_path):
    with pytest.raises(UsageError):
        gate(tmp_path, {"x\n(assert false)\n;.py": CODE})
