"""Proof files: every obligation as standard SMT-LIB 2, re-checkable by any solver.

Each query asserts what is known plus the *negation* of the goal. `unsat` means that no
input at all can violate the goal.
"""

from __future__ import annotations

import ast
import re
from typing import Callable

import z3

from .module import Function
from .prover import Report, solver_for

_END = "(check-sat)\n(reset)\n"


def spec_proof_file(path: str, report: Report) -> bytes:
    lines = [f"; {path}: {report.name} compared with its specification",
             "; The specification allows one result per input unless left open, the code accepts every input that the",
             "; specification accepts, and what is proved of the code implies every requirement.",
             "; Every query below must answer unsat.", ""]
    return _file(lines, report)


def _file(lines: list[str], report: Report) -> bytes:
    queries = [f"; {title}\n(set-logic {logic})\n{query}{_END}" for title, logic, query in report.queries]
    return ("\n".join(lines) + "\n" + "\n".join(queries)).encode()


def proof_file(path: str, fn: Function, report: Report) -> bytes:
    inputs = ", ".join(f"{p}: {t}" for p, t in fn.params.items()) or "(no inputs)"
    lines = [f"; {path}: {fn.name}", f"; For all {inputs}"]
    lines += [f";   where {ast.unparse(x.body)}" for x in fn.requires]
    lines += [f"; {fn.name} terminates, raises no exception, and returns a {fn.returns}"]
    lines += [f";   where {ast.unparse(x.body)}" for x in fn.ensures]
    lines += [f"; and does at most {ast.unparse(x.body)} loop rounds, calls, and copied, reserved or compared bytes" for x in fn.costs]
    lines += ["; Every query below must answer unsat.", ""]
    return _file(lines, report)


def queries(data: bytes) -> list[str]:
    parts = data.decode().split(_END)
    if parts[-1].strip():
        raise ValueError("trailing content in proof file")
    return [p + "(check-sat)\n" for p in parts[:-1]]


def ask_z3(query: str, timeout_ms: int) -> str:
    logic = re.search(r"^\(set-logic (QF_BV|QF_ABV|ABV)\)$", query, re.MULTILINE)
    solver = solver_for(logic[1] if logic else "ABV")
    solver.set("timeout", timeout_ms)
    try:
        solver.from_string(query)
        return str(solver.check())
    except z3.Z3Exception as e:
        return f"error: {e}"


def ask_cvc5(query: str, timeout_ms: int) -> str:
    # Bit-blasting suits masks and shifts; integer reasoning suits division and multiplication.
    # Both are sound, so the first definite answer counts.
    answer = ""
    for options, limit in (({}, min(timeout_ms, 1000)), ({"solve-bv-as-int": "sum"}, timeout_ms),
                           ({}, timeout_ms)):
        answer = _run_cvc5(query, limit, options)
        if answer in ("sat", "unsat"):
            break
    return answer


def _run_cvc5(query: str, timeout_ms: int, options: dict[str, str]) -> str:
    import cvc5

    manager = cvc5.TermManager()
    solver, symbols = cvc5.Solver(manager), cvc5.SymbolManager(manager)
    solver.setOption("tlimit-per", str(timeout_ms))
    if "(set-logic QF_BV)" not in query:
        solver.setOption("arrays-exp", "true")  # allows zero-filled buffers
    for key, value in options.items():
        solver.setOption(key, value)
    parser = cvc5.InputParser(solver, symbols)
    parser.setStringInput(cvc5.InputLanguage.SMT_LIB_2_6, query, "proof")
    answers = []
    try:
        while not (command := parser.nextCommand()).isNull():
            answers.append(str(command.invoke(solver, symbols)).strip())
    except Exception as e:  # cvc5 raises several unrelated types; none may count as proved
        return f"error: {e}"
    return "".join(answers)


def solvers(cross_check: bool) -> dict[str, Callable[[str, int], str]]:
    """Raises ImportError when a cross-check is wanted but cvc5 is not installed."""
    if not cross_check:
        return {"z3": ask_z3}
    import cvc5  # noqa: F401

    return {"z3": ask_z3, "cvc5": ask_cvc5}


def replay(data: bytes, expected: int, cross_check: bool, timeout_ms: int) -> list[str]:
    try:
        found = queries(data)
    except ValueError as e:
        return [str(e)]
    problems = [] if len(found) == expected else [f"has {len(found)} obligations, expected {expected}"]
    for number, query in enumerate(found, 1):
        for name, ask in solvers(cross_check).items():
            if (answer := ask(query, timeout_ms)) != "unsat":
                problems.append(f"obligation {number}: {name} answered {answer}, not unsat")
    return problems
