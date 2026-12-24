"""A person checks each proposed label. Decisions go in their own file; the data file is never edited."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

from ..lines import DamagedFile, adding_to, read_lines
from . import FIELDS, INTENTS, DataError, Example, problem


@dataclass(frozen=True)
class Status:
    checked: int
    changed: int
    skipped: int
    total: int
    accepted: int = 0  # taken as they were, without anyone checking each one


def read_decisions(path: Path) -> list[dict]:
    """Rows of {"id", "message", "label"}; a label of null means skipped for now.

    `"accepted": true` marks a label that was accepted without an individual check.
    """
    if not path.exists():
        return []
    try:
        rows = read_lines(path, '{"id"')
    except DamagedFile as e:
        raise DataError(f"not a review file, or a damaged one: {e}") from None
    for n, row in rows:
        if (not isinstance(row, dict) or set(row) - {"accepted"} != {"id", "message", "label"}
                or row.get("accepted", True) is not True or ("accepted" in row and row["label"] is None)):
            raise DataError(f"{path}:{n}: not a review decision")
    return [row for _, row in rows]


def latest(examples: list[Example], decisions: list[dict]) -> dict[str, dict]:
    """The last decision for each message. One made about different wording doesn't count."""
    by_id, out = {e.id: e for e in examples}, {}
    for d in decisions:
        if d["id"] not in by_id:
            raise DataError(f"review decision for unknown message {d['id']!r}")
        label, e = d["label"], by_id[d["id"]]
        if label is not None:
            why = ("a label needs " + ", ".join(FIELDS)
                   if not isinstance(label, dict) or set(label) != set(FIELDS)
                   else problem({**asdict(e), **label}))
            if why:
                raise DataError(f"review decision for {d['id']}: {why}")
        if d["message"] == e.message:
            out[d["id"]] = d
    return out


def apply_review(examples: list[Example], decisions: list[dict]) -> list[Example]:
    last = latest(examples, decisions)
    return [replace(e, **label_in(last.get(e.id))) for e in examples]


def label_in(decision: dict | None) -> dict:
    return (decision or {}).get("label") or {}


def is_checked(decision: dict | None) -> bool:
    return bool(label_in(decision)) and not decision.get("accepted")


def review_status(examples: list[Example], path: Path) -> Status:
    last = latest(examples, read_decisions(path))
    checked = [e for e in examples if is_checked(last.get(e.id))]
    return Status(len(checked), sum(label_in(last[e.id]) != e.label for e in checked),
                  sum(d["label"] is None for d in last.values()), len(examples),
                  sum(d.get("accepted", False) for d in last.values()))


def accept_rest(examples: list[Example], path: Path) -> None:
    """Accept every label nobody has checked, and record that nobody did."""
    last = latest(examples, read_decisions(path))
    with adding_to(path) as add:
        for e in examples:
            if not label_in(last.get(e.id)):
                add({"id": e.id, "message": e.message, "label": e.label, "accepted": True})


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


def decide(e: Example, n: int, total: int, ask, say) -> Example | str:
    """The checked label, or "s" (skip), "b" (back) or "q" (quit)."""
    while True:
        say(f"\n[{n}/{total}] {e.message}")
        say(f"  intent: {e.intent}   order id: {e.order_id or 'none'}   urgency: {e.urgency}")
        choice = ask("  Enter = right, i/o/u = change intent/order id/urgency, b = back, s = skip, q = quit: ").strip().lower()
        if choice == "":
            return e
        if choice in ("s", "b", "q"):
            return choice
        if choice == "i":
            e = replace(e, intent=ask_intent(ask, say))
        elif choice == "o":
            e = replace(e, order_id=ask_order_id(ask))
        elif choice == "u":
            e = replace(e, urgency="normal" if e.urgency == "high" else "high")


def review(examples: list[Example], path: Path, ask=input, say=print, only: str | None = None) -> None:
    """Show every message that hasn't been checked. Stopping at any point keeps what was done.

    `only` shows one message again, checked or not.
    """
    last = latest(examples, read_decisions(path))
    passed: set[str] = set()  # skipped in this sitting

    def next_from(start: int) -> int | None:
        return next((i for i in range(start, len(examples))
                     if not is_checked(last.get(examples[i].id)) and examples[i].id not in passed), None)

    if only is None:
        at = next_from(0)
    else:
        at = next((i for i, e in enumerate(examples) if e.id == only), None)
        if at is None:
            raise DataError(f"no message with id {only!r}")
    try:
        with adding_to(path) as add:
            while at is not None:
                e = examples[at]
                got = decide(replace(e, **label_in(last.get(e.id))), at + 1, len(examples), ask, say)
                if got == "q":
                    return
                if got == "b":
                    at = max(0, at - 1)
                    continue
                if got == "s":
                    passed.add(e.id)
                last[e.id] = {"id": e.id, "message": e.message, "label": None if got == "s" else got.label}
                add(last[e.id])
                at = None if only else next_from(at + 1)
    except (KeyboardInterrupt, EOFError):
        say("")
