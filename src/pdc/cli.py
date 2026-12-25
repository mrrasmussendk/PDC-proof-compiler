"""Exit codes: 0 = gate passed, 1 = gate failed, 2 = PDC could not run."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import __version__
from .build import Result, UsageError, audit, compile_tree, publish


def _escape(text: str, prop: bool = False) -> str:
    text = text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    return text.replace(":", "%3A").replace(",", "%2C") if prop else text


def _show(result: Result) -> None:
    for d in result.diagnostics:
        print(d)
        if os.environ.get("GITHUB_ACTIONS") == "true":
            print(f"::error file={_escape(d.path, True)},line={d.line},title=PDC {d.rule}::{_escape(d.message)}")
    for s in result.suppressions:
        print(f"{s.path}:{s.line}: allowed [{s.rule}]: {s.reason}")
    functions = [n for fs in result.verified.values() for n in fs.values()]
    print(f"{len(functions)} function(s) proved, {sum(functions)} obligations, {result.cases} case(s) passed, "
          f"{sum(map(len, result.unverified.values()))} function(s) not verified")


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
        p.add_argument("--strict", action="store_true", help="fail if any function is not verified")
        if name == "build":
            p.add_argument("-o", "--output", type=Path, required=True)
    p = commands.add_parser("audit", help="check an artifact against its manifest")
    p.add_argument("artifact", type=Path)
    p.add_argument("--replay", action="store_true", help="solve every shipped proof obligation again")
    for p in commands.choices.values():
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
        result = compile_tree(args.source, strict=args.strict, timeout_ms=timeout_ms,
                              cross_check=args.cross_check)
        _show(result)
        if not result.ok:
            print("GATE FAILED" + (", nothing written" if args.command == "build" else ""))
            return 1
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
