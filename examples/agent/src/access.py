"""What the agent built."""

from pdc import u8, u64

ADMIN = 0x80


def grant(role: u8, requested: u8, confirmed: bool) -> u8:
    granted = role & requested
    if confirmed:
        return granted
    return granted & ~ADMIN


def tag_matches(expected: u64, given: u64) -> bool:
    return expected ^ given == 0
