"""A person checks each proposed label. Decisions go in their own file; the data file is never edited."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from . import FIELDS, INTENTS, DataError, Example, problem


@dataclass(frozen=True)
class Status:
    checked: int
    changed: int
    skipped: int
    total: int


def read_decisions(path: Path) -> list[dict]:
    """Rows of {"id", "label"}; a label of null means skipped for now."""
    if not path.exists():
        return []
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            row = json.loads(line)
        except ValueError:
            row = None
        if not isinstance(row, dict) or set(row) != {"id", "label"}:
            raise DataError(f"{path}:{n}: not a review decision")
        rows.append(row)
    return rows


def latest(examples: list[Example], decisions: list[dict]) -> dict[str, dict | None]:
    by_id, out = {e.id: e for e in examples}, {}
    for d in decisions:
        if d["id"] not in by_id:
            raise DataError(f"review decision for unknown message {d['id']!r}")
        label = d["label"]
        if label is not None:
            why = ("a label needs " + ", ".join(FIELDS)
                   if not isinstance(label, dict) or set(label) != set(FIELDS)
                   else problem({**asdict(by_id[d["id"]]), **label}))
            if why:
                raise DataError(f"review decision for {d['id']}: {why}")
        out[d["id"]] = label
    return out


def apply_review(examples: list[Example], decisions: list[dict]) -> list[Example]:
    labels = latest(examples, decisions)
    return [replace(e, **(labels.get(e.id) or {})) for e in examples]


def review_status(examples: list[Example], path: Path) -> Status:
    labels = latest(examples, read_decisions(path))
    checked = [e for e in examples if labels.get(e.id)]
    return Status(len(checked), sum(labels[e.id] != e.label for e in checked),
                  sum(v is None for v in labels.values()), len(examples))


def ask_intent(ask, say) -> str:
    while True:
        say("  " + "   ".join(f"{i} {name}" for i, name in enumerate(INTENTS, 1)))
        answer = ask("  number: ").strip()
        if answer in {str(i) for i in range(1, len(INTENTS) + 1)}:
            return INTENTS[int(answer) - 1]


def ask_order_id(ask) -> str | None:
    while True:
        answer = ask("  order number, or none: ").strip()
        if answer.lower() == "none":
            return None
        if answer.isascii() and answer.isdigit():
            return answer


def review(examples: list[Example], path: Path, ask=input, say=print) -> None:
    """Show every message that hasn't been checked. Stopping at any point keeps what was done."""
    labels = latest(examples, read_decisions(path))
    todo = [(n, e) for n, e in enumerate(examples, 1) if not labels.get(e.id)]
    try:
        with path.open("a", encoding="utf-8") as f:
            for n, e in todo:
                now, choice = e, "?"
                while choice not in ("", "s"):
                    say(f"\n[{n}/{len(examples)}] {e.message}")
                    say(f"  intent: {now.intent}   order id: {now.order_id or 'none'}   urgency: {now.urgency}")
                    choice = ask("  Enter = right, i/o/u = change intent/order id/urgency, s = skip, q = quit: ").strip().lower()
                    if choice == "q":
                        return
                    if choice == "i":
                        now = replace(now, intent=ask_intent(ask, say))
                    elif choice == "o":
                        now = replace(now, order_id=ask_order_id(ask))
                    elif choice == "u":
                        now = replace(now, urgency="normal" if now.urgency == "high" else "high")
                f.write(json.dumps({"id": e.id, "label": None if choice == "s" else now.label}) + "\n")
                f.flush()
    except (KeyboardInterrupt, EOFError):
        say("")
