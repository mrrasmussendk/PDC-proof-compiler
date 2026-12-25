"""Contracts and fixed-width integer types understood by the PDC compiler."""

from .runtime import (
    ContractError,
    case,
    decreases,
    ensures,
    i8,
    i16,
    i32,
    i64,
    invariant,
    open_result,
    requirement,
    requires,
    secret,
    u8,
    u16,
    u32,
    u64,
    verify,
)

__version__ = "0.1.0"

__all__ = [
    "ContractError", "case", "decreases", "ensures", "invariant", "requires", "verify",
    "open_result", "requirement", "secret",
    "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64",
]
