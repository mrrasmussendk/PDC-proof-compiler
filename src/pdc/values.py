"""Exact Python integer arithmetic on bitvectors.

Python integers do not wrap. Each symbolic integer therefore carries an interval
that is guaranteed to contain it, and every operation is computed at a width large
enough for its exact result. Nothing is lost, so masks, shifts and arithmetic mean
precisely what CPython computes. Fitting a u32 is then something to *prove*.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable

import z3

from .diagnostics import Unsupported

MAX_WIDTH = 1024

INT_TYPES: dict[str, tuple[int, int]] = {}
for _bits in (8, 16, 32, 64):
    INT_TYPES[f"u{_bits}"] = (0, (1 << _bits) - 1)
    INT_TYPES[f"i{_bits}"] = (-(1 << (_bits - 1)), (1 << (_bits - 1)) - 1)


def signed_width(lo: int, hi: int) -> int:
    """Bits needed for every value of [lo, hi] in two's complement."""
    return max((n if n >= 0 else ~n).bit_length() + 1 for n in (lo, hi))


@dataclass(frozen=True)
class IntV:
    expr: Any  # a z3 bitvector of exactly `width` bits, read as signed
    lo: int
    hi: int

    @property
    def width(self) -> int:
        return signed_width(self.lo, self.hi)

    def at(self, width: int) -> Any:
        if width > self.width:
            return z3.SignExt(width - self.width, self.expr)
        if width < self.width:
            return z3.Extract(width - 1, 0, self.expr)
        return self.expr


def const(n: int) -> IntV:
    if signed_width(n, n) > MAX_WIDTH:
        raise Unsupported(None, f"integer needs more than {MAX_WIDTH} bits")
    return IntV(z3.BitVecVal(n, signed_width(n, n)), n, n)


def fresh(name: str, lo: int, hi: int) -> tuple[IntV, Any]:
    """An arbitrary integer in [lo, hi], and the constraint that says so. The name must be unused."""
    v = IntV(z3.BitVec(name, signed_width(lo, hi)), lo, hi)
    return v, in_range(v, lo, hi)


def _make(lo: int, hi: int, build: Callable[[int], Any], *operands: IntV) -> IntV:
    if lo == hi:
        return const(lo)
    width = max(signed_width(lo, hi), *(v.width for v in operands))
    if width > MAX_WIDTH:
        raise Unsupported(None, f"intermediate value may need {width} bits (limit {MAX_WIDTH}); "
                                "mask it or store it in a fixed-width variable")
    expr, need = build(width), signed_width(lo, hi)
    return IntV(z3.Extract(need - 1, 0, expr) if need < width else expr, lo, hi)


def narrow(v: IntV, lo: int, hi: int) -> IntV:
    """Restate v with a tighter interval. Only valid once v is known to be in [lo, hi]."""
    lo, hi = max(v.lo, lo), min(v.hi, hi)
    if lo > hi:  # contradictory; the caller's obligation has already failed
        return v
    return IntV(v.at(signed_width(lo, hi)), lo, hi)


def in_range(v: IntV, lo: int, hi: int) -> Any:
    return z3.And(compare("<=", const(lo), v), compare("<=", v, const(hi)))


def compare(op: str, a: IntV, b: IntV) -> Any:
    width = max(a.width, b.width)
    x, y = a.at(width), b.at(width)
    return {"<": lambda: x < y, "<=": lambda: x <= y, ">": lambda: x > y,
            ">=": lambda: x >= y, "==": lambda: x == y, "!=": lambda: x != y}[op]()


def ite(cond: Any, a: IntV, b: IntV) -> IntV:
    return _make(min(a.lo, b.lo), max(a.hi, b.hi), lambda w: z3.If(cond, a.at(w), b.at(w)), a, b)


def add(a: IntV, b: IntV) -> IntV:
    return _make(a.lo + b.lo, a.hi + b.hi, lambda w: a.at(w) + b.at(w), a, b)


def sub(a: IntV, b: IntV) -> IntV:
    return _make(a.lo - b.hi, a.hi - b.lo, lambda w: a.at(w) - b.at(w), a, b)


def mul(a: IntV, b: IntV) -> IntV:
    corners = [x * y for x in (a.lo, a.hi) for y in (b.lo, b.hi)]
    return _make(min(corners), max(corners), lambda w: a.at(w) * b.at(w), a, b)


def invert(a: IntV) -> IntV:
    return _make(~a.hi, ~a.lo, lambda w: ~a.at(w), a)


def _full(a: IntV, b: IntV) -> tuple[int, int]:
    half = 1 << (max(a.width, b.width) - 1)
    return -half, half - 1


def bit_and(a: IntV, b: IntV) -> IntV:
    nonneg = [v.hi for v in (a, b) if v.lo >= 0]
    lo, hi = (0, min(nonneg)) if nonneg else _full(a, b)
    return _make(lo, hi, lambda w: a.at(w) & b.at(w), a, b)


def bit_or(a: IntV, b: IntV) -> IntV:
    lo, hi = _full(a, b)
    if a.lo >= 0 and b.lo >= 0:
        lo = max(a.lo, b.lo)
    return _make(lo, hi, lambda w: a.at(w) | b.at(w), a, b)


def bit_xor(a: IntV, b: IntV) -> IntV:
    lo, hi = _full(a, b)
    if a.lo >= 0 and b.lo >= 0:
        lo = 0
    return _make(lo, hi, lambda w: a.at(w) ^ b.at(w), a, b)


def _amount(n: IntV) -> IntV:
    if n.hi < 0:
        raise Unsupported(None, "shift amount is always negative")
    return narrow(n, 0, n.hi)


def shift_left(a: IntV, n: IntV) -> IntV:
    """Requires n >= 0."""
    n = _amount(n)
    if n.hi >= MAX_WIDTH:
        raise Unsupported(None, "shift amount may be very large; use a u8 amount")
    ends = [a.lo << n.lo, a.lo << n.hi, a.hi << n.lo, a.hi << n.hi]
    return _make(min(ends), max(ends), lambda w: a.at(w) << n.at(w), a, n)


def shift_right(a: IntV, n: IntV) -> IntV:
    """Requires n >= 0. bvashr sign-fills for large amounts, exactly like Python."""
    n = _amount(n)
    ends = [a.lo >> n.lo, a.lo >> n.hi, a.hi >> n.lo, a.hi >> n.hi]
    return _make(min(ends), max(ends), lambda w: a.at(w) >> n.at(w), a, n)


def floor_div(a: IntV, b: IntV) -> IntV:
    """Requires b != 0. Rounds toward minus infinity, like Python."""
    if a.lo >= 0 and b.lo >= 0:
        lo, hi = 0, a.hi // max(b.lo, 1)
    else:
        hi = max(abs(a.lo), abs(a.hi))
        lo = -hi
    if lo == hi:
        return const(lo)
    width = max(a.width, b.width) + 1
    x, y = a.at(width), b.at(width)
    # z3's bitvector % is smod (sign follows the divisor), which is Python's %.
    # Without negative operands, unsigned division means the same and is far easier to solve.
    quotient = z3.UDiv(x, y) if a.lo >= 0 and b.lo >= 0 else (x - x % y) / y
    need = signed_width(lo, hi)
    return IntV(z3.Extract(need - 1, 0, quotient) if need < width else quotient, lo, hi)


def modulo(a: IntV, b: IntV) -> IntV:
    """Requires b != 0."""
    lo = 0 if b.lo >= 0 else min(b.lo + 1, 0)
    hi = max(b.hi - 1, 0)
    if a.lo >= 0 and b.lo >= 0:
        hi = min(hi, a.hi)
    unsigned = a.lo >= 0 and b.lo >= 0
    return _make(lo, hi, lambda w: z3.URem(a.at(w), b.at(w)) if unsigned else a.at(w) % b.at(w), a, b)


# -- byte buffers ------------------------------------------------------------

INDEX = 64
MAX_LEN = (1 << (INDEX - 1)) - 1  # CPython's own limit, sys.maxsize


@dataclass(frozen=True)
class BytesV:
    """A buffer of any length: `length` bytes of `array`, starting at `offset`.

    Like every value here it never changes; writing makes a new one. Slices are views,
    so they cost the solver nothing.
    """

    array: Any
    offset: IntV
    length: IntV
    mutable: bool = False  # a bytearray

    def position(self, index: IntV) -> Any:
        """Requires 0 <= index <= length."""
        at = index.at(INDEX) if index.width <= INDEX else narrow(index, 0, MAX_LEN).at(INDEX)
        return at if self.offset.lo == self.offset.hi == 0 else self.offset.at(INDEX) + at

    def read(self, index: IntV) -> IntV:
        return IntV(z3.ZeroExt(1, z3.Select(self.array, self.position(index))), 0, 255)

    def write(self, index: IntV, value: IntV) -> BytesV:
        """Requires 0 <= value <= 255."""
        return replace(self, array=z3.Store(self.array, self.position(index), value.at(8)))

    def slice(self, start: IntV, stop: IntV) -> BytesV:
        """Requires 0 <= start <= stop <= length."""
        return replace(self, offset=narrow(add(self.offset, start), 0, MAX_LEN),
                       length=narrow(sub(stop, start), 0, MAX_LEN))


def buffer(name: str) -> Any:
    return z3.Array(name, z3.BitVecSort(INDEX), z3.BitVecSort(8))


def zeros(length: IntV, mutable: bool) -> BytesV:
    return BytesV(z3.K(z3.BitVecSort(INDEX), z3.BitVecVal(0, 8)), const(0), length, mutable)
