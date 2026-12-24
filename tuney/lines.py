"""Files with one JSON object per line that are only ever added to, and survive being cut off.

If a program stops halfway through writing a line, that line is unreadable. It is left where it is
and followed by a `{"resumed": true}` line, so a reader can tell it from real damage.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

RESUMED = {"resumed": True}


class DamagedFile(Exception):
    pass


def _rows(path: Path) -> list[tuple[int, str, object]]:
    """(line number, text, value) for each line that isn't empty; value is None if unreadable."""
    out = []
    # Not splitlines(): that also breaks lines at rare characters a message may contain.
    for n, line in enumerate(path.read_text(encoding="utf-8", errors="replace").split("\n"), 1):
        if line.strip():
            try:
                out.append((n, line, json.loads(line)))
            except ValueError:
                out.append((n, line, None))
    return out


def read_lines(path: Path, starts: str) -> list[tuple[int, object]]:
    """The readable rows. `starts` is how this kind of file begins, so other files are refused."""
    rows, out = _rows(path), []
    for i, (n, line, value) in enumerate(rows):
        if value is None:
            rest = next((v for _, _, v in rows[i:] if v is not None), RESUMED)
            known = out or any(k.startswith(line[:len(k)]) for k in (starts, '{"resumed"'))
            if rest != RESUMED or not known:
                raise DamagedFile(f"{path}:{n}: damaged, or not this kind of file")
        elif value != RESUMED:
            out.append((n, value))
    return out


@contextmanager
def adding_to(path: Path):
    """Yields a function that adds one row and saves it at once."""
    path.parent.mkdir(parents=True, exist_ok=True)
    old = path.read_bytes() if path.exists() else b""
    rows = _rows(path) if old else []
    with path.open("a", encoding="utf-8") as f:
        def add(row: dict) -> None:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
        if old and not old.endswith(b"\n"):
            f.write("\n")
        if rows and rows[-1][2] is None:
            add(RESUMED)
        yield add
