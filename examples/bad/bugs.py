"""Bugs that PDC stops at the gate. `pdc check examples/bad` must fail."""

import os

from pdc import ensures, u8, u32, verify


@verify
def midpoint_sum(a: u32, b: u32) -> u32:
    return a + b  # overflows


@ensures(lambda result, x: result == x * 2)
def double(x: u8) -> u32:
    return (x << 1) & 0xFF  # mask drops the top bit


@verify
def average(total: u32, count: u32) -> u32:
    return total // count  # count may be 0


@verify
def low_bits(x: u32, n: u8) -> u32:
    return x >> (32 - n)  # negative shift when n > 32


def run(command: str) -> None:
    os.system(command)
