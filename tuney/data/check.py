"""Two checks to run before any training: is the data balanced, and does any message cross sets?"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from functools import cache
from itertools import combinations

from . import Example


@cache
def trigrams(text: str) -> set[str]:
    """Every 3-letter group, ignoring case, punctuation and which digits a number has."""
    text = re.sub(r"\d+", "#", re.sub(r"[^\w\s]|_", " ", text.lower()))
    text = " ".join(text.split())
    return {text[i:i + 3] for i in range(max(1, len(text) - 2))}


def similarity(a: str, b: str) -> float:
    """Shared groups divided by all groups: 1.0 is the same text, 0.0 shares nothing."""
    x, y = trigrams(a), trigrams(b)
    return len(x & y) / len(x | y)


@dataclass(frozen=True)
class Leak:
    a: tuple[str, str]  # (set, id)
    b: tuple[str, str]
    similarity: float


def leaks(sets: dict[str, list[Example]], limit: float = 0.6) -> list[Leak]:
    found = []
    for (na, xs), (nb, ys) in combinations(sets.items(), 2):
        for x in xs:
            for y in ys:
                s = similarity(x.message, y.message)
                if s >= limit:
                    found.append(Leak((na, x.id), (nb, y.id), s))
    return found


def balance(examples: list[Example]) -> dict:
    return {"n": len(examples),
            "intent": dict(Counter(e.intent for e in examples)),
            "urgency": dict(Counter(e.urgency for e in examples)),
            "no_order_id": sum(e.order_id is None for e in examples)}
