"""What the agent built."""

from gateway import hash_password, log, stored_hash
from pdc import invariant, u8, u64


def same(expected: bytes, given: bytes) -> bool:
    if len(expected) != len(given):
        return False
    difference: u8 = 0
    for i in range(len(given)):
        invariant(difference != 0 or all(expected[j] == given[j] for j in range(i)))
        invariant(difference == 0 or not all(expected[j] == given[j] for j in range(i)))
        difference = difference | (expected[i] ^ given[i])
    return difference == 0


def login(user: u64, password: str) -> str:
    ok = same(stored_hash(user), hash_password(user, password))
    log(f"sign-in of user {user}: {'accepted' if ok else 'refused'}")
    if not ok:
        return "wrong user or password"
    return "welcome"
