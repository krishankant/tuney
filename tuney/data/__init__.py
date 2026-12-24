"""Labelled messages: one JSON object per line, read and checked in one place."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

INTENTS = ("order_status", "return_request", "damaged_item", "wrong_item", "product_question", "cancel_order")
URGENCIES = ("high", "normal")
FIELDS = ("intent", "order_id", "urgency")
DATA = Path(__file__).parents[2] / "data"


class DataError(ValueError):
    """A data file breaks a rule; the message says which file and line."""


@dataclass(frozen=True)
class Example:
    id: str
    message: str
    intent: str
    order_id: str | None
    urgency: str

    @property
    def label(self) -> dict:
        return {k: getattr(self, k) for k in FIELDS}

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)


def problem(row: object) -> str | None:
    """What is wrong with one row, or None."""
    if not isinstance(row, dict) or set(row) != set(Example.__dataclass_fields__):
        return f"expected exactly the keys {', '.join(Example.__dataclass_fields__)}"
    for key in ("id", "message"):
        if not isinstance(row[key], str) or not row[key].strip():
            return f"{key} must be text"
    if row["intent"] not in INTENTS:
        return f"unknown intent {row['intent']!r}"
    if row["urgency"] not in URGENCIES:
        return f"urgency must be high or normal, not {row['urgency']!r}"
    oid = row["order_id"]
    if oid is not None and not (isinstance(oid, str) and oid.isascii() and oid.isdigit()):
        return f"order_id must be digits as text, or null, not {oid!r}"
    return None


def load(path: Path | str) -> list[Example]:
    path, out, seen = Path(path), [], set()
    for n, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as e:
            raise DataError(f"{path}:{n}: not JSON: {e}") from None
        why = problem(row) or (f"id {row['id']!r} is used twice" if row["id"] in seen else None)
        if why:
            raise DataError(f"{path}:{n}: {why}")
        seen.add(row["id"])
        out.append(Example(**row))
    return out


def load_set(name: str, folder: Path | None = None) -> list[Example]:
    """A named set from data/, with any corrections from its label review applied."""
    from .review import apply_review, read_decisions
    folder = folder or DATA
    return apply_review(load(folder / f"{name}.jsonl"), read_decisions(folder / f"{name}.review.jsonl"))
