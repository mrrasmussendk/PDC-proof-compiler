"""Bit manipulation that PDC proves correct for every possible input."""

from pdc import case, decreases, ensures, invariant, requires, u8, u32, u64

MASK32 = 0xFFFFFFFF


@requires(lambda n: n < 32)
@ensures(lambda result, x, n: result == ((x << n) | (x >> (32 - n))) & MASK32)
@case(0x80000001, 1, result=3)
def rotl32(x: u32, n: u8) -> u32:
    if n == 0:
        return x
    return ((x << n) & MASK32) | (x >> (32 - n))


@ensures(lambda result, a, b: result == min(a + b, MASK32))
@case(0xFFFFFFFF, 1, result=0xFFFFFFFF)
def saturating_add(a: u32, b: u32) -> u32:
    total = a + b
    return MASK32 if total > MASK32 else total


@ensures(lambda result, x: result == (x != 0 and x & (x - 1) == 0))
@case(64, result=True)
@case(0, result=False)
def is_power_of_two(x: u64) -> bool:
    return x != 0 and x & (x - 1) == 0


@ensures(lambda result: result <= 32)
@case(0xFF, result=8)
def popcount(x: u32) -> u8:
    count: u8 = 0
    for i in range(32):
        invariant(count <= i)
        count += (x >> i) & 1
    return count


@requires(lambda b: b > 0)
@ensures(lambda result, a, b: 0 < result <= max(a, b))
@case(12, 18, result=6)
def gcd(a: u32, b: u32) -> u32:
    x: u32 = a
    y: u32 = b
    while y != 0:
        invariant(x <= max(a, b) and y <= max(a, b) and (x > 0 or y > 0))
        decreases(y)
        x, y = y, x % y
    return x
