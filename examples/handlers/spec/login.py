"""What we require of signing in."""

from pdc import case, cost, handler, requirement, secret, u64


@requirement("LOGIN-1", "Accept only if every byte is the same.",
             lambda result, expected, given: result == (expected == given))
@secret("expected", "given", reveals="whether the password was right")
@cost(lambda expected, given: len(given))
@case(b"abc", b"abc", result=True)
@case(b"abc", b"abd", result=False)
@case(b"abc", b"ab", result=False)
def same(expected: bytes, given: bytes) -> bool: ...


@handler("LOGIN-2", "Sign in, and log every attempt.")
@secret("password")
def login(user: u64, password: str) -> str: ...
