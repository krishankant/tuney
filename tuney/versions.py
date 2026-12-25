"""Which trained version is live, and how to go back. One small JSON file, no model needed."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path

from .models import SMALL
from .train import TrainError, adapter_sha


class VersionError(ValueError):
    pass


class Versions:
    """`live` in the file is a stack: the last name is live, the one before it is where a roll-back goes."""

    def __init__(self, path: Path | str):
        self.path = Path(path)

    def read(self) -> dict:
        if not self.path.exists():
            return {"versions": {}, "live": [], "log": []}
        try:
            state = json.loads(self.path.read_text(encoding="utf-8"))
            if not (all(isinstance(v["adapter"], str) and isinstance(v["adapter_sha"], str) and isinstance(v["model"], str)
                        for v in state["versions"].values())
                    and all(n in state["versions"] for n in state["live"]) and isinstance(state["log"], list)):
                raise ValueError
        except (ValueError, KeyError, TypeError, AttributeError):
            raise VersionError(f"{self.path} is damaged; restore it from a copy, or delete it and add the versions again") from None
        return state

    def write(self, state: dict, what: str) -> None:
        state["log"].append({"when": datetime.now().isoformat(timespec="seconds"), "what": what})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = self.path.with_name(self.path.name + ".new")
        new.write_text(json.dumps(state, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(new, self.path)  # readers see the old file or the new one, never half of one

    def add(self, name: str, adapter: Path | str, note: str = "", model: str = SMALL) -> None:
        state = self.read()
        if not re.fullmatch(r"\w[\w.-]*", name):
            raise VersionError(f"a version needs a plain name, not {name!r}")
        if name in state["versions"]:
            raise VersionError(f"there is already a version {name!r}; versions never change, so use a new name")
        state["versions"][name] = {"model": model, "adapter": str(adapter), "adapter_sha": weights(adapter), "note": note}
        self.write(state, f"added {name}")

    def live(self) -> dict | None:
        state = self.read()
        return {"name": state["live"][-1], **state["versions"][state["live"][-1]]} if state["live"] else None

    def go_live(self, name: str) -> None:
        state = self.read()
        if name not in state["versions"]:
            raise VersionError(f"no version {name!r}; there is {', '.join(state['versions']) or 'none yet'}")
        check_unchanged(name, state["versions"][name])
        if state["live"][-1:] != [name]:
            state["live"].append(name)
            self.write(state, f"{name} went live")

    def roll_back(self) -> str:
        state = self.read()
        if len(state["live"]) < 2:
            raise VersionError("nothing to go back to: no other version has been live")
        bad, good = state["live"].pop(), state["live"][-1]
        check_unchanged(good, state["versions"][good])
        self.write(state, f"rolled back from {bad} to {good}")
        return good


def weights(adapter: Path | str) -> str:
    try:
        return adapter_sha(adapter)
    except TrainError as e:
        raise VersionError(str(e)) from None


def check_unchanged(name: str, version: dict) -> None:
    if weights(version["adapter"]) != version["adapter_sha"]:
        raise VersionError(f"the adapter in {version['adapter']} has changed since {name} was added")
