"""Differential test: the prover's model of Python against CPython itself.

A random program is pinned to one input with a precondition, CPython computes the
answer, and the prover must accept that answer and reject a different one.
"""

import random

import pytest

from pdc.module import parse
from pdc.prover import prove_module
from pdc.replay import proof_file, replay
from pdc.values import INT_TYPES

PARAMS = {"a": "i8", "b": "u8", "c": "i32", "d": "u32"}


def expression(rng: random.Random, depth: int) -> str:
    if depth == 0 or rng.random() < 0.15:
        return rng.choice([*PARAMS, str(rng.randint(0, 300)), f"(-{rng.randint(1, 300)})"])
    x, y = expression(rng, depth - 1), expression(rng, depth - 1)
    return rng.choice([
        *(f"({x} {op} {y})" for op in ("+", "-", "*", "&", "|", "^", "//", "%", "//", "%")),
        f"({x} << ({y} & 15))", f"({x} >> ({y} & 63))", f"({x} >> (b - 3))", f"(~{x})", f"(-{x})",
        f"abs({x})", f"min({x}, {y})", f"max({x}, {y})", f"int({x} < {y})",
        f"({x} if {x} < {y} or not {y} == 3 else {y})",
        f"({x} // {y} if {y} != 0 and {x} % {y} >= 0 else {x})",
    ])


def boundary(rng: random.Random, type_: str) -> int:
    lo, hi = INT_TYPES[type_]
    return rng.choice([lo, hi, 0 if lo else 1, lo + 1, hi - 1, rng.randint(lo, hi)])


def proves(body: str, inputs: dict[str, int], answer: int) -> bool:
    params = ", ".join(f"{k}: {t}" for k, t in PARAMS.items())
    pins = " and ".join(f"{k} == {v}" for k, v in inputs.items())
    source = (f"from pdc import requires, ensures, i8, u8, i32, u32, i64\n"
              f"@requires(lambda {', '.join(PARAMS)}: {pins})\n@ensures(lambda result: result == {answer})\n"
              f"def f({params}) -> i64:\n{body}")
    module = parse(source.encode(), "f.py")
    assert not module.errors, module.errors
    report = prove_module(module)[0]
    failures = report.failures
    assert not any(f.rule in ("unsupported", "solver", "vacuous") for f in failures), (failures, source)
    if not failures:
        # Also in cvc5: catches wrong proofs as well as proof files that say something else.
        assert replay(proof_file("f.py", module.functions["f"], report), report.proved, True, 10_000) == []
    return not failures


@pytest.mark.parametrize("seed", range(300))
def test_prover_agrees_with_cpython(seed: int) -> None:
    rng = random.Random(seed)
    x, y, z, w = (expression(rng, 2) for _ in range(4))
    body = f"    if {x} < {y}:\n        r = {z}\n    else:\n        r = {w}\n        r -= a\n    return r ^ b\n"
    inputs = {k: boundary(rng, t) for k, t in PARAMS.items()}
    scope: dict = {}
    exec(f"def f({', '.join(PARAMS)}):\n{body}", scope)
    try:
        answer = scope["f"](**inputs)
    except (ZeroDivisionError, ValueError):
        assert not proves(body, inputs, 0)
        return
    lo, hi = INT_TYPES["i64"]
    assert proves(body, inputs, answer) == (lo <= answer <= hi)
    assert not proves(body, inputs, answer + 1)
