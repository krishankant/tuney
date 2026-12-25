"""The training mixes a run can use, by name."""

from __future__ import annotations

from . import INTENTS, Example, load_set

# For each intent: how many urgent and how many normal messages.
SHAPES = {"v2-same": {"high": 9, "normal": 36}, "v2-urgent": {"high": 18, "normal": 27}}


def load_mix(name: str) -> list[Example]:
    """`v1`, or a larger mix that contains all of v1 and is topped up from train-v2 in file order."""
    if name == "v1":
        return load_set("train-v1")
    if name in ("teacher", "teacher-fixed"):  # the v2-urgent messages, labelled by a bigger model
        from ..teach import answers, relabel
        ours = load_mix("v2-urgent")
        return relabel(ours, *answers(ours), fix=name == "teacher-fixed")[0]
    if name not in SHAPES:
        raise ValueError(f"unknown training mix {name!r}: use v1, {', '.join(SHAPES)}, teacher or teacher-fixed")
    pool = load_set("train-v1") + load_set("train-v2")
    return [e for intent in INTENTS for urgency, n in SHAPES[name].items()
            for e in [x for x in pool if (x.intent, x.urgency) == (intent, urgency)][:n]]
