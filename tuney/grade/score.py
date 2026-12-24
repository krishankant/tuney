"""Score saved replies against the right labels."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass

from ..data import FIELDS, INTENTS, Example
from .parse import Parsed, parse_reply

MISSING = object()


@dataclass(frozen=True)
class Reply:
    id: str
    text: str
    finish: str  # "stop", or "length" when the model hit the token limit mid-answer
    seconds: float


@dataclass(frozen=True)
class Score:
    n: int
    all_three: int
    intent: int
    order_id: int
    urgency: int
    urgent_caught: int
    urgent_total: int
    false_alarms: int
    clean: int
    unreadable: int
    cut_off: int
    confusion: dict[tuple[str, str], int]


def matched(examples: list[Example], replies: list[Reply]) -> list[tuple[Example, Reply, Parsed]]:
    """Pair every message with its one reply, or say which id is missing, extra or repeated."""
    counts = Counter(r.id for r in replies)
    bad = sorted({i for i, c in counts.items() if c > 1} | set(counts) ^ {e.id for e in examples})
    if bad:
        raise ValueError(f"replies don't match the messages; check id {bad[0]!r} ({len(bad)} in all)")
    by_id = {r.id: r for r in replies}
    return [(e, by_id[e.id], parse_reply(by_id[e.id].text)) for e in examples]


def field_ok(e: Example, p: Parsed, field: str) -> bool:
    return (p.label or {}).get(field, MISSING) == e.label[field]


def correct(examples: list[Example], replies: list[Reply]) -> list[bool]:
    """For each message, in order: were all three fields right?"""
    return [all(field_ok(e, p, f) for f in FIELDS) for e, _, p in matched(examples, replies)]


def answered_intent(p: Parsed) -> str:
    if p.label is None or "intent" not in p.label:
        return "(none)"
    value = p.label["intent"]
    return value if isinstance(value, str) and value in INTENTS else "(other)"


def score(examples: list[Example], replies: list[Reply]) -> Score:
    rows = matched(examples, replies)
    said_high = [(e.urgency == "high", (p.label or {}).get("urgency") == "high") for e, _, p in rows]
    return Score(
        n=len(rows),
        all_three=sum(all(field_ok(e, p, f) for f in FIELDS) for e, _, p in rows),
        **{f: sum(field_ok(e, p, f) for e, _, p in rows) for f in FIELDS},
        urgent_caught=sum(real and said for real, said in said_high),
        urgent_total=sum(real for real, _ in said_high),
        false_alarms=sum(said and not real for real, said in said_high),
        clean=sum(p.clean for _, _, p in rows),
        unreadable=sum(p.label is None for _, _, p in rows),
        cut_off=sum(r.finish == "length" for _, r, _ in rows),
        confusion=dict(Counter((e.intent, answered_intent(p)) for e, _, p in rows)),
    )


def by_intent(examples: list[Example], replies: list[Reply]) -> dict[str, Score]:
    """The same scores, for one kind of message at a time."""
    rows = matched(examples, replies)
    return {i: score([e for e, _, _ in rows if e.intent == i], [r for e, r, _ in rows if e.intent == i])
            for i in INTENTS if any(e.intent == i for e in examples)}


def constant_baseline(examples: list[Example]) -> Score:
    """What you'd score by giving every message the same answer: the commonest value of each field."""
    label = {f: Counter(e.label[f] for e in examples).most_common(1)[0][0] for f in FIELDS}
    return score(examples, [Reply(e.id, json.dumps(label), "stop", 0.0) for e in examples])
