"""What contracts do when *uncompiled* source runs (e.g. under pytest).

They are checked dynamically, so tests and proofs exercise the same contracts.
The compiler proves them and erases them from its output.
"""

from __future__ import annotations

import functools
import inspect
from typing import Annotated, Any, Callable, TypeVar

F = TypeVar("F", bound=Callable[..., Any])


class ContractError(AssertionError):
    """A contract was violated while running uncompiled source."""


u8 = Annotated[int, "u8"]
u16 = Annotated[int, "u16"]
u32 = Annotated[int, "u32"]
u64 = Annotated[int, "u64"]
i8 = Annotated[int, "i8"]
i16 = Annotated[int, "i16"]
i32 = Annotated[int, "i32"]
i64 = Annotated[int, "i64"]


def _holds(predicate: Callable[..., bool], values: dict[str, Any]) -> bool:
    return predicate(**{name: values[name] for name in inspect.signature(predicate).parameters})


def requires(predicate: Callable[..., bool]) -> Callable[[F], F]:
    """Precondition. The lambda names the function parameters it needs."""

    def decorate(fn: F) -> F:
        signature = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if not _holds(predicate, signature.bind(*args, **kwargs).arguments):
                raise ContractError(f"{fn.__name__}: precondition violated")
            return fn(*args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorate


def ensures(predicate: Callable[..., bool]) -> Callable[[F], F]:
    """Postcondition. ``result`` is the return value; parameters have their entry values."""

    def decorate(fn: F) -> F:
        signature = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            result = fn(*args, **kwargs)
            values = signature.bind(*args, **kwargs).arguments
            if not _holds(predicate, {**values, "result": result}):
                raise ContractError(f"{fn.__name__}: postcondition violated")
            return result

        return wrapper  # type: ignore[return-value]

    return decorate


def case(*args: Any, result: Any) -> Callable[[F], F]:
    """Verification case: the compiled function must return ``result`` for ``args``."""
    return lambda fn: fn


def requirement(id: str, text: str, property: Callable[..., bool]) -> Callable[[F], F]:
    """Specification files only: one numbered requirement, in words and as a formula."""
    return lambda fn: fn


def cost(limit: Callable[..., int]) -> Callable[[F], F]:
    """The most work the function may do: loop rounds, calls, and bytes copied, reserved
    or compared. Proved, not counted."""
    return lambda fn: fn


def secret(*names: str, reveals: str | None = None) -> Callable[[F], F]:
    """Specification and interface files only: these parameters, or "result", must not leak.

    In a proved function they may not decide which operations run, nor change the result unless
    reveals says what the result tells about them. An approved function may be given secrets
    only in the parameters named here.
    """
    return lambda fn: fn


def open_result(reason: str) -> Callable[[F], F]:
    """Specification files only: accept that more than one result is correct."""
    return lambda fn: fn


Fixed = Annotated[str, "Fixed"]  # interface files only: a text that the caller's code spells out


def approved(text: str) -> Callable[[F], F]:
    """Interface files only: handlers may call this function. The text says what it does."""
    return lambda fn: fn


def needs(condition: Callable[..., bool]) -> Callable[[F], F]:
    """Interface files only: what callers must have checked, about the same values."""
    return lambda fn: fn


def comes_from(value: Any, function: Callable[..., Any]) -> bool:
    """Only inside needs(...): the value is what the approved function returned."""
    raise ContractError("comes_from is checked by PDC, not at run time")


def handler(id: str, text: str, returns: str | None = None) -> Callable[[F], F]:
    """Specification files only: a function that may use approved interfaces.

    returns names the approved function that must have made the result.
    """
    return lambda fn: fn


def verify(fn: F) -> F:
    """Verify a function that has no other contract."""
    return fn


def invariant(condition: bool) -> None:
    """Loop invariant; must be at the top of the loop body."""
    if not condition:
        raise ContractError("loop invariant violated")


def decreases(measure: int) -> None:
    """Termination measure of a ``while`` loop; must be at the top of the loop body."""
    if measure < 0:
        raise ContractError("termination measure is negative")
