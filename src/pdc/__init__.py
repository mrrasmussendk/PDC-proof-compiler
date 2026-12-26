"""Contracts and fixed-width integer types understood by the PDC compiler."""

from .runtime import (
    ContractError,
    Fixed,
    approved,
    case,
    comes_from,
    cost,
    decreases,
    ensures,
    handler,
    i8,
    i16,
    i32,
    i64,
    invariant,
    needs,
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
    "ContractError", "case", "cost", "decreases", "ensures", "invariant", "requires", "verify",
    "open_result", "requirement", "secret",
    "Fixed", "approved", "comes_from", "handler", "needs",
    "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64",
]
