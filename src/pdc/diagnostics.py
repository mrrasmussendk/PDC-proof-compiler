from __future__ import annotations

import ast
from dataclasses import dataclass


@dataclass(frozen=True)
class Diagnostic:
    path: str
    line: int
    rule: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: [{self.rule}] {self.message}"


class Unsupported(Exception):
    """The code is outside what PDC can prove. Always fails the gate."""

    def __init__(self, node: ast.AST | None, message: str):
        super().__init__(message)
        self.line = getattr(node, "lineno", None)
        self.message = message
