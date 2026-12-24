"""How sure can we be? A range for one score, and a fair test between two."""

from __future__ import annotations

import math
from dataclasses import dataclass


def wilson(k: int, n: int) -> tuple[float, float]:
    """The 95% range for a share of k out of n (Wilson's method, which behaves near 0 and 1)."""
    if n <= 0:
        raise ValueError("no messages to score")
    z, p = 1.96, k / n
    d = 1 + z * z / n
    middle = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (0.0 if k == 0 else middle - half, 1.0 if k == n else middle + half)


@dataclass(frozen=True)
class Paired:
    only_a: int
    only_b: int
    p: float


def paired(a_ok: list[bool], b_ok: list[bool]) -> Paired:
    """Compare two setups on the same messages, using only those where exactly one was right.

    If the setups were equally good, each such message would be a coin toss. `p` is how often
    fair tosses would split at least this unevenly.
    """
    if len(a_ok) != len(b_ok):
        raise ValueError(f"different numbers of messages: {len(a_ok)} and {len(b_ok)}")
    a = sum(x and not y for x, y in zip(a_ok, b_ok))
    b = sum(y and not x for x, y in zip(a_ok, b_ok))
    tail = sum(math.comb(a + b, i) for i in range(min(a, b) + 1)) / 2 ** (a + b)
    return Paired(a, b, min(1.0, 2 * tail))
