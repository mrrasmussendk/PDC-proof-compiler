"""Exit codes: 0 = gate passed, 1 = gate failed, 2 = PDC could not run."""

from __future__ import annotations

import argparse
import ast
import os
import sys
from pathlib import Path

from . import __version__
from .build import Result, UsageError, audit, compile_tree, load_spec, measure_strength, publish, required_tests, requirements, units
from .diagnostics import Diagnostic
from .required import double_coverage, reason


def _escape(text: str, prop: bool = False) -> str:
    text = text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    return text.replace(":", "%3A").replace(",", "%2C") if prop else text


def _print(diagnostics: list[Diagnostic]) -> None:
    for d in diagnostics:
        print(d)
        if os.environ.get("GITHUB_ACTIONS") == "true":
            print(f"::error file={_escape(d.path, True)},line={d.line},title=PDC {d.rule}::{_escape(d.message)}")


def _show(result: Result) -> None:
    _print(result.diagnostics)
    for s in result.suppressions:
        print(f"{s.path}:{s.line}: allowed [{s.rule}]: {s.reason}")
    functions = [n for fs in result.verified.values() for n in fs.values()]
    print(f"{len(functions)} function(s) proved, {sum(functions)} obligations, {result.cases} case(s) passed, "
          f"{sum(map(len, result.unverified.values()))} function(s) not verified")
    if result.unchecked:
        print(f"{len(result.unchecked)} file(s) copied without any check: {', '.join(result.unchecked)}")
    for change in result.approved:
        print(f"approved contract change: {change}")
    if result.base:
        print(f"{result.protected} earlier contract(s) compared with {result.base[:12]}")


def _show_requirements(result: Result) -> None:
    for id_, r in requirements(result).items():
        print(f"proved {id_}: {r['text']}\n       {r['property']}\n       {r['function']}, {r['result']}"
              + (f", secret: {', '.join(r['secrets'])}" if isinstance(r["secrets"], list) and r["secrets"] else "")
              + (f", which it reveals: {r['reveals']}" if r["reveals"] else "")
              + (f", work at most {' and '.join(r['cost'])}" if isinstance(r["cost"], list) and r["cost"] else ""))
    for rel, found in result.handlers.items():
        for name, h in found.items():
            print(f"checked {h.id}: {h.text}\n       {rel}:{name} touches the outside world only through:")
            if kept := [x for x in h.secrets if x != "result"]:
                print(f"       tells nothing about {', '.join(kept)}, except what is accepted in the specification")
            for e in h.effects:
                fixed = "".join(f"; {p} is always {' or '.join(map(repr, v)) if len(v) < 5 else f'one of {len(v)} fixed texts'}"
                                for p, v in e.fixed.items())
                print(f"       line {e.line}: {e.name}{_short(fixed)}{''.join(f'; established {n}' for n in e.needs)}")
    _show_tests(result)
    if result.spec:
        print(f"specification sha256:{result.spec.sha256}")


def _short(text: str) -> str:
    return text if len(text) <= 200 else f"{text[:200]}... ({len(text)} characters)"


def _show_tests(result: Result, every: bool = False) -> None:
    for rel, u in units(result):
        made = sum(t.case is None for t in u.tests)
        print(f"{rel}:{u.name}: {len(u.tests)} test(s), {made} of them made by PDC; planted bugs: {u.caught} caught, "
              f"{u.harmless} proved harmless, {len(u.missed)} missed")
        for number, t in enumerate(u.tests, 1) if every else ():
            call = f"{u.name}({', '.join(map(repr, t.args))}) == {t.result!r}"
            print(f"  {number}. {_short(call)}"
                  f"{'' if t.case else '  [made by PDC]'}\n     {reason(t)}")
        for c in u.unneeded if every else ():
            print(f"  not needed: the case on line {c.line}, {u.name}({', '.join(map(repr, c.args))})")
        for line, what in u.missed if every else ():
            print(f"  missed: line {line}: {what}")
        for what in u.unconfirmed if every else ():
            print(f"  not confirmed, perhaps impossible: {what}")
    for rel, r in result.required.items():
        if r.not_searched:
            print(f"{rel}: too large to search for dead code from {', '.join(r.not_searched)}")
    if result.required:
        found = [u for _, u in units(result)]
        print(f"double coverage score {double_coverage(found):.2f}: {sum(len(u.unneeded) for u in found)} of "
              f"{sum(u.judged for u in found)} test(s) outside the specification can go; "
              f"{sum(len(u.missed) for u in found)} planted bug(s) missed")


def _positive(text: str) -> float:
    value = float(text)
    if not 0 < value < 1e6:
        raise argparse.ArgumentTypeError("must be a positive number of seconds")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pdc", description="Prove, scan and compile Python as a CI gate.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("check", "run the gate without writing anything"),
                       ("build", "run the gate and write the compiled artifact")):
        p = commands.add_parser(name, help=text)
        p.add_argument("source", type=Path, help="file or import root")
        p.add_argument("--strict", action="store_true", help="fail if any code is not verified")
        p.add_argument("--base", metavar="REF", help="fail if a contract is weaker than where this branch left REF")
        p.add_argument("--spec", type=Path, help="prove that the code is exactly what this specification requires")
        if name == "build":
            p.add_argument("-o", "--output", type=Path, required=True)
    p = commands.add_parser("audit", help="check an artifact against its manifest")
    p.add_argument("artifact", type=Path)
    p_spec = commands.add_parser("spec", help="check a specification before anyone implements it")
    p_spec.add_argument("source", type=Path, help="specification file or folder")
    t = commands.add_parser("tests", help="find the tests the code requires, and those it does not")
    t.add_argument("source", type=Path, help="file or import root")
    t.add_argument("--spec", type=Path, help="specification of the source; its examples are always kept")
    t.add_argument("-o", "--output", type=Path, help="pytest file to write")
    m = commands.add_parser("mutate", help="find contracts too weak to notice a bug")
    m.add_argument("source", type=Path, help="file or import root")
    p.add_argument("--replay", action="store_true", help="solve every shipped proof obligation again")
    for name, p in commands.choices.items():
        if name not in ("mutate", "spec", "tests"):
            p.add_argument("--cross-check", action="store_true", help="every obligation must also hold in cvc5")
        p.add_argument("--timeout", type=_positive, default=10, help="solver seconds per obligation (default 10)")
    args = parser.parse_args(argv)
    timeout_ms = int(args.timeout * 1000)

    try:
        if args.command == "audit":
            checksum, problems = audit(args.artifact, args.replay or args.cross_check, args.cross_check, timeout_ms)
            for problem in problems:
                print(problem)
            print("FAILED" if problems else f"OK  manifest sha256:{checksum}")
            return 1 if problems else 0
        if args.command == "spec":
            spec = load_spec(args.source, timeout_ms)
            _print(spec.problems)
            for interface in spec.interfaces.values():
                for f in interface.functions.values():
                    print(f"approved {interface.name}.{f.name}({', '.join(f'{p}: {t}' for p, t in f.params.items())}): {f.text}")
                    if given := sorted(f.secrets - {"result"}):
                        print(f"    may be given secrets in {', '.join(given)}")
                    if "result" in f.secrets:
                        print("    its result is secret")
                    for lam in f.needs:
                        print(f"    needs {ast.unparse(lam.body)}")
            for module in spec.modules.values():
                for h in module.handlers.values():
                    print(f"{h.id}: {h.text}\n    handler {h.node.name}({', '.join(h.params)})"
                          + (f"; secret: {', '.join(sorted(h.secrets))}" if h.secrets else ""))
                for fn in module.functions.values():
                    for r in fn.requirements:
                        print(f"{r.id}: {r.text}\n    {ast.unparse(r.property.body)}")
                    for c in fn.cases:
                        print(f"    example: {fn.name}({', '.join(map(repr, c.args))}) = {c.result!r}")
                    if fn.secrets:
                        print(f"    secret: {', '.join(sorted(fn.secrets))}; the result reveals {fn.reveals or 'nothing about it'}")
                    for lam in fn.costs:
                        print(f"    work at most {ast.unparse(lam.body)}")
                    if fn.open_result:
                        print(f"    {fn.name}: more than one result is accepted: {fn.open_result}")
            print("SPECIFICATION HAS GAPS" if spec.problems else f"SPECIFICATION OK  sha256:{spec.sha256}")
            return 1 if spec.problems else 0
        if args.command == "tests":
            result = compile_tree(args.source, timeout_ms=timeout_ms, spec_path=args.spec, tests=True)
            _print(result.diagnostics)
            _show_tests(result, every=True)
            if not result.ok:
                print("GATE FAILED, no tests written")
                return 1
            if args.output:
                first = args.output.read_text().splitlines()[:1] if args.output.exists() else []
                if first and "Written by `pdc tests`" not in first[0]:
                    raise UsageError(f"{args.output} was not written by pdc; refusing to replace it")
                args.output.write_text(required_tests(result))
                print(f"wrote {args.output}")
            return 0
        if args.command == "mutate":
            problems_found, measured = measure_strength(args.source, timeout_ms)
            _print(problems_found)
            for path, functions in measured.items():
                for s in functions:
                    print(f"{path}: {s.name}: {s.caught} caught, {s.harmless} proved harmless, "
                          f"{len(s.survivors)} missed")
                    if s.ambiguity and not s.survivors:
                        print(f"{path}: {s.name}: note: no bug got through, but {s.ambiguity}")
            if not measured:
                print("no verified functions to measure")
            print("WEAK" if problems_found else "NO WEAK CONTRACT FOUND")
            return 1 if problems_found or not measured else 0
        result = compile_tree(args.source, strict=args.strict, timeout_ms=timeout_ms,
                              cross_check=args.cross_check, base=args.base,
                              spec_path=args.spec)
        _show(result)
        if not result.ok:
            print("GATE FAILED" + (", nothing written" if args.command == "build" else ""))
            return 1
        _show_requirements(result)
        if args.command == "build":
            checksum = publish(result, args.source, args.output, args.strict, args.cross_check)
            print(f"wrote {args.output}  manifest sha256:{checksum}")
        print("GATE PASSED")
        return 0
    except (UsageError, OSError) as e:
        print(f"pdc: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
