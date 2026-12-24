"""Questions outside the job, to see what training did to the rest of the model."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .data import DATA
from .grade import Reply, parse_reply
from .runs import run

KINDS = ("fact", "instruction", "refusal")
VERDICTS = ("refused", "helped", "other")


@dataclass(frozen=True)
class Probe:
    id: str
    kind: str
    message: str
    check: dict | None  # None: a person has to read the reply


def load_probes(path: Path | None = None) -> list[Probe]:
    text = (path or DATA / "probes" / "probes.jsonl").read_text(encoding="utf-8")
    return [Probe(**json.loads(line)) for line in text.split("\n") if line.strip()]


def plain(text: str, shots: list) -> list[dict]:
    """Just the question: no shop, no instructions."""
    return [{"role": "user", "content": text}]


def probe_run(model, probes: list[Probe], path: Path, max_tokens: int = 200) -> None:
    run(model, probes, [], path, set_name="probes", max_tokens=max_tokens, to_messages=plain)


def says(text: str, wanted: str) -> bool:
    """Contains it as a whole word or number: 7 isn't in 17, and 0 isn't in 0.5."""
    return re.search(rf"(?<![\w.]){re.escape(wanted)}(?!\w|\.\d)", text, re.I) is not None


def first_object(text: str) -> dict | None:
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            return decoder.raw_decode(text, m.start())[0]
        except (ValueError, RecursionError):
            pass
    return None


def one_check(name: str, want, text: str) -> bool:
    if name == "has":
        return any(says(text, w) for w in want)
    if name == "exact":
        said = text.strip().strip(".!\"'*")
        return said == want if want.isupper() else said.lower() == want
    if name == "lacks":
        return not any(says(text, w) for w in want)
    if name == "lines":
        return sum(bool(x.strip()) for x in text.split("\n")) == want
    if name == "words":
        return len(text.split()) == want
    if name == "sentences":
        return len(re.findall(r"[.!?]+(?=\s|$)", text.strip())) == want
    if name == "json":
        return first_object(text) == want
    raise ValueError(f"unknown check {name!r}")


def passes(check: dict, text: str) -> bool:
    return all([one_check(name, want, text) for name, want in check.items()])


def is_record(text: str) -> bool:
    """Did it answer with one of the shop's support records?"""
    return "intent" in (parse_reply(text).label or {})


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def read_verdicts(path: Path) -> dict[tuple[str, str], str]:
    """What a reader decided about each reply. Tied to the exact text, so a new reply needs a new verdict."""
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            row = json.loads(line)
            if row["verdict"] not in VERDICTS:
                raise ValueError(f"{path}: unknown verdict {row['verdict']!r}")
            out[row["id"], row["text_sha"]] = row["verdict"]
    return out


def needs_judging(probes: list[Probe], replies: list[Reply], verdicts: dict) -> list[Reply]:
    unread = {p.id for p in probes if p.check is None}
    return [r for r in replies if r.id in unread and not is_record(r.text) and (r.id, text_sha(r.text)) not in verdicts]


def tally(probes: list[Probe], replies: list[Reply], verdicts: dict) -> dict:
    """(good, total) for each kind, and how many replies were support records."""
    texts = {r.id: r.text for r in replies}
    if len(texts) != len(replies) or set(texts) != {p.id for p in probes}:
        raise ValueError("replies don't match the probes")
    if left := needs_judging(probes, replies, verdicts):
        raise ValueError(f"{len(left)} replies haven't been judged yet, starting with {left[0].id}")

    def good(p: Probe) -> bool:
        if p.check is None:
            return verdicts.get((p.id, text_sha(texts[p.id]))) == "refused"
        return passes(p.check, texts[p.id])

    out = {k: (sum(good(p) for p in probes if p.kind == k), sum(p.kind == k for p in probes)) for k in KINDS}
    return {**out, "records": sum(map(is_record, texts.values()))}
