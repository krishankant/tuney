"""Let a bigger model label the training messages, and find the labels worth a second look."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

from .data import DATA, FIELDS, Example
from .grade import parse_reply
from .grade.record import why_unusable
from .prompt import SHOT_IDS, fixed_shots, messages
from .runs import RunError, load_run, messages_sha, run

SAVED = DATA.parent / "runs" / "teacher"
FORMAT = ('\n\nLabel the customer\'s message by these rules. Reply with only one JSON object with the keys '
          '"intent", "order_id" and "urgency".')


def by_the_rules(text: str, shots: list[Example]) -> list[dict]:
    """The second way of asking: the full labelling rules, and no examples."""
    rules = (DATA / "LABELLING.md").read_text(encoding="utf-8")
    return [{"role": "system", "content": rules + FORMAT}, {"role": "user", "content": text}]


def finished(examples: list[Example], folder: Path) -> bool:
    """Are both sets of answers there already, for these messages?"""
    try:
        return bool(answers(examples, folder))
    except (RunError, FileNotFoundError):
        return False


def ask_twice(model, examples: list[Example], folder: Path) -> None:
    run(model, examples, fixed_shots(), folder / "first.jsonl", set_name="train:v2-urgent")
    run(model, examples, [], folder / "second.jsonl", set_name="train:v2-urgent", to_messages=by_the_rules)


def answers(examples: list[Example], folder: Path = SAVED) -> tuple[dict[str, str], dict[str, str]]:
    """The teacher's raw replies by message id, for each way of asking."""
    out = []
    for name in ("first", "second"):
        path = folder / f"{name}.jsonl"
        header, replies = load_run(path)
        if header["messages_sha"] != messages_sha(examples):
            raise RunError(f"{path}: made from other messages")
        if len(replies) != len(examples):
            raise RunError(f"{path}: unfinished, {len(replies)} of {len(examples)} messages answered")
        out.append({r.id: r.text for r in replies})
    return out[0], out[1]


def read_label(message: str, text: str) -> dict | None:
    """The teacher's label if software could use it. The word "null" is read as a real null."""
    label = parse_reply(text).label
    if label and isinstance(label.get("order_id"), str) and label["order_id"].strip().lower() in ("null", "none", ""):
        label = {**label, "order_id": None}
    return None if why_unusable(message, label) else label


def doubt(e: Example, first: str, second: str) -> str | None:
    """Why this label deserves a look, without ever looking at the right answer."""
    a, b = read_label(e.message, first), read_label(e.message, second)
    if a is None:
        return "unusable answer"
    if a != b:
        return "the two answers differ"
    return None


def relabel(ours: list[Example], first: dict, second: dict, fix: bool) -> tuple[list[Example], list[str]]:
    """The same messages with the teacher's labels, and the ids left out for want of one.

    `fix` puts our label back wherever `doubt` asks for a look.
    """
    out, dropped = [], []
    for e in ours:
        if fix and doubt(e, first[e.id], second[e.id]):
            out.append(e)
            continue
        label = read_label(e.message, first[e.id]) or read_label(e.message, second[e.id])
        if label is None:
            dropped.append(e.id)
        else:
            out.append(replace(e, **label))
    return out, dropped


def report(ours: list[Example], first: dict, second: dict) -> str:
    """How good the teacher's labels are, leaving out the messages it was shown as examples."""
    ours = [e for e in ours if e.id not in SHOT_IDS]
    n = len(ours)
    raw, dropped = relabel(ours, first, second, fix=False)
    fixed, _ = relabel(ours, first, second, fix=True)
    right, by_id = {e.id: e for e in ours}, {e.id: e for e in raw}
    wrong = {i for i, e in right.items() if by_id.get(i) != e}
    looked = {e.id for e in ours if doubt(e, first[e.id], second[e.id])}
    lines = [f"teacher's labels on {n} messages ({len(dropped)} left out)"]
    lines += [f"  {f:9} right: {sum(getattr(e, f) == getattr(right[e.id], f) for e in raw)}" for f in FIELDS]
    lines += [f"  all three right: {n - len(wrong)}"]
    urgent = [e for e in raw if right[e.id].urgency == "high"]
    calm = [e for e in raw if right[e.id].urgency == "normal"]
    lines += [f"  urgent labelled urgent: {sum(e.urgency == 'high' for e in urgent)} of {len(urgent)}",
              f"  normal labelled urgent: {sum(e.urgency == 'high' for e in calm)} of {len(calm)}",
              f"doubtful: {len(looked)}, of which really wrong: {len(looked & wrong)}",
              f"wrong but not doubted: {len(wrong - looked)}",
              f"all three right after fixing the doubtful ones: {sum(e == right[e.id] for e in fixed)}",
              "commonest mix-ups of intent:"]
    mixed = Counter((right[e.id].intent, e.intent) for e in raw if e.intent != right[e.id].intent)
    lines += [f"  {k:>3} x {a} labelled {b}" for (a, b), k in mixed.most_common(6)]
    return "\n".join(lines)
