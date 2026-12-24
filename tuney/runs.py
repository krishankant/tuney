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
from .prompt import messages

RESUMED = {"resumed": True}  # follows a line that was cut off when a run was interrupted


class RunError(Exception):
    pass


def sha(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()[:16]


def settings(model, examples: list[Example], shots: list[Example], set_name: str, max_tokens: int) -> dict:
    return {"set": set_name, "model": model.name, "adapter": model.adapter, "shots": len(shots),
            "prompt_sha": sha(messages("", shots)), "messages_sha": messages_sha(examples), "max_tokens": max_tokens}


def messages_sha(examples: list[Example]) -> str:
    """Covers ids and messages, not labels: correcting a label doesn't spoil saved replies."""
    return sha([[e.id, e.message] for e in examples])


def read(path: Path) -> tuple[dict | None, list[Reply]]:
    header, replies, lines = None, [], path.read_text(encoding="utf-8", errors="replace").splitlines()
    rows: list[object] = []
    for line in lines:
        try:
            rows.append(json.loads(line))
        except ValueError:
            rows.append(None)
    for n, row in enumerate(rows):
        if row is None:
            cut_off = n + 1 == len(rows) or rows[n + 1] == RESUMED
            if not cut_off or (header is None and not lines[n].startswith('{"set"')):
                raise RunError(f"{path}:{n + 1}: not a run file, or a damaged one")
        elif row == RESUMED:
            continue
        elif header is None:
            if not isinstance(row, dict) or "messages_sha" not in row:
                raise RunError(f"{path}: not a run file")
            header = row
        else:
            try:
                replies.append(Reply(**row))
            except TypeError:
                raise RunError(f"{path}:{n + 1}: not a run file, or a damaged one") from None
    return header, replies


def load_run(path: Path | str) -> tuple[dict, list[Reply]]:
    header, replies = read(Path(path))
    if header is None:
        raise RunError(f"{path}: not a run file")
    return header, replies


def run(model, examples: list[Example], shots: list[Example], path: Path, *, set_name: str,
        max_tokens: int = 300) -> None:
    """Ask about every message not already answered in `path`, saving each reply as it arrives."""
    want = settings(model, examples, shots, set_name, max_tokens)
    header, replies = read(path) if path.exists() else (None, [])
    if header is not None:
        differs = [k for k in want if header.get(k) != want[k]]
        if differs:
            k = differs[0]
            raise RunError(f"{path} was made with a different {k} ({header.get(k)}, now {want[k]}). Use a new name.")
    done = {r.id for r in replies}
    old = path.read_bytes() if path.exists() else b""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        def add(row: dict) -> None:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
        if old and not old.endswith(b"\n"):
            f.write("\n")
            add(RESUMED)
        if header is None:
            add(want)
        for e in examples:
            if e.id in done:
                continue
            start = time.perf_counter()
            text, finish = model.reply(messages(e.message, shots), max_tokens)
            add(asdict(Reply(e.id, text, finish, round(time.perf_counter() - start, 3))))
