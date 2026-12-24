"""Ask a model about every message and save its raw replies, one line at a time.

A run file is only ever added to. Its first line holds the settings; scoring reads the file later,
so a score can be recomputed without the model.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

from .data import Example
from .grade import Reply
from .lines import DamagedFile, adding_to, read_lines
from .prompt import messages


class RunError(Exception):
    pass


def sha(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()[:16]


def settings(model, examples: list[Example], shots: list[Example], set_name: str, max_tokens: int,
             to_messages=messages) -> dict:
    return {"set": set_name, "model": model.name, "adapter": model.adapter,
            "adapter_sha": getattr(model, "adapter_sha", None), "shots": len(shots),
            "prompt_sha": sha(to_messages("", shots)), "messages_sha": messages_sha(examples), "max_tokens": max_tokens}


def messages_sha(examples: list[Example]) -> str:
    """Covers ids and messages, not labels: correcting a label doesn't spoil saved replies."""
    return sha([[e.id, e.message] for e in examples])


def read(path: Path) -> tuple[dict | None, list[Reply]]:
    try:
        rows = read_lines(path, '{"set"')
    except DamagedFile as e:
        raise RunError(f"not a run file, or a damaged one: {e}") from None
    if not rows:
        return None, []
    (_, header), *rest = rows
    if not isinstance(header, dict) or "messages_sha" not in header:
        raise RunError(f"{path}: not a run file")
    replies = []
    for n, row in rest:
        try:
            replies.append(Reply(**row))
        except TypeError:
            raise RunError(f"{path}:{n}: not a run file, or a damaged one") from None
    return header, replies


def load_run(path: Path | str) -> tuple[dict, list[Reply]]:
    header, replies = read(Path(path))
    if header is None:
        raise RunError(f"{path}: not a run file")
    return header, replies


def run(model, examples: list[Example], shots: list[Example], path: Path, *, set_name: str,
        max_tokens: int = 300, to_messages=messages) -> None:
    """Ask about every message not already answered in `path`, saving each reply as it arrives."""
    want = settings(model, examples, shots, set_name, max_tokens, to_messages)
    header, replies = read(path) if path.exists() else (None, [])
    if header is not None:
        differs = [k for k in want if header.get(k) != want[k]]
        if differs:
            k = differs[0]
            raise RunError(f"{path} was made with a different {k} ({header.get(k)}, now {want[k]}). Use a new name.")
    done = {r.id for r in replies}
    with adding_to(path) as add:
        if header is None:
            add(want)
        for e in examples:
            if e.id in done:
                continue
            start = time.perf_counter()
            text, finish = model.reply(to_messages(e.message, shots), max_tokens)
            add(asdict(Reply(e.id, text, finish, round(time.perf_counter() - start, 3))))
