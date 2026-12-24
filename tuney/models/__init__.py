"""One interface to every model: give it messages, get back the text and why it stopped."""

from __future__ import annotations

from typing import Protocol

SMALL = "mlx-community/Qwen3-0.6B-4bit"
BIG = "llama3.2:3b"


class ModelUnavailable(Exception):
    """The model can't be used at all. The message says what to do about it."""


class Model(Protocol):
    name: str
    adapter: str | None

    def reply(self, messages: list[dict], max_tokens: int) -> tuple[str, str]:
        """The reply, and "stop" if the model finished or "length" if it ran out of tokens."""
        ...


from .fake import FakeModel  # noqa: E402


def open_model(name: str, adapter: str | None = None) -> Model:
    """`small`, `big`, `mlx:REPO` or `ollama:NAME`."""
    kind, _, rest = {"small": f"mlx:{SMALL}", "big": f"ollama:{BIG}"}.get(name, name).partition(":")
    if kind == "mlx" and rest:
        from .mlx import MlxModel
        return MlxModel(rest, adapter)
    if kind == "ollama" and rest:
        if adapter:
            raise ValueError("an adapter only works with an mlx: model")
        from .ollama import OllamaModel
        return OllamaModel(rest)
    raise ValueError(f"unknown model {name!r}: use small, big, mlx:REPO or ollama:NAME")


__all__ = ["BIG", "SMALL", "FakeModel", "Model", "ModelUnavailable", "open_model"]
