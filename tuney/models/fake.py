from __future__ import annotations


class FakeModel:
    """Gives (or raises) each scripted item in turn, and records what it was asked."""

    def __init__(self, script: list[tuple[str, str] | BaseException], name: str = "fake", adapter: str | None = None):
        self.script, self.name, self.adapter = list(script), name, adapter
        self.seen: list[list[dict]] = []

    def reply(self, messages: list[dict], max_tokens: int) -> tuple[str, str]:
        self.seen.append(messages)
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item
