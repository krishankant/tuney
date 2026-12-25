"""Ask the running service a few questions we know the answers to."""

from __future__ import annotations

import httpx

from .data import Example

MIN_RIGHT, MIN_URGENT = 8, 3  # of 10 messages, 4 of them urgent


def passes(right: int, urgent: int) -> bool:
    return right >= MIN_RIGHT and urgent >= MIN_URGENT


def ask_all(url: str, examples: list[Example]) -> tuple[list[dict], str | None]:
    """The service's answer to each message, in order, and any problem it reports about itself."""
    with httpx.Client(timeout=120) as client:
        try:
            answers = [client.post(f"{url}/label", json={"message": e.message}).json() for e in examples]
            return answers, client.get(f"{url}/health").json().get("problem")
        except httpx.HTTPError as e:
            raise ValueError(f"no answer from {url} ({e}). Start it with: uv run tuney serve") from None


def report(examples: list[Example], answers: list[dict], problem: str | None = None) -> tuple[str, bool]:
    lines, right, urgent = [], 0, 0
    for e, a in zip(examples, answers, strict=True):
        record = a.get("record") or {}
        good = record == e.label
        right += good
        urgent += e.urgency == "high" and record.get("urgency") == "high"
        if not good:
            lines.append(f"  wrong: {e.message}\n         got {record or a.get('why')}")
    total = sum(e.urgency == "high" for e in examples)
    ok = passes(right, urgent) and not problem
    if problem:
        lines.append(f"  the live version could not be loaded, so an older one answered: {problem}")
    versions = ", ".join(sorted({str(a.get("version")) for a in answers}))
    return "\n".join([f"version {versions}: {right}/{len(examples)} right, {urgent}/{total} urgent caught", *lines,
                      "PASS" if ok else "FAIL: roll back with: uv run tuney versions back"]), ok
