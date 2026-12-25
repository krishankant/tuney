from __future__ import annotations

from pathlib import Path

from . import ModelUnavailable


class MlxModel:
    """A model running in this process with Apple's MLX. Needs an Apple Silicon Mac."""

    def __init__(self, name: str, adapter: str | None = None):
        try:
            from mlx_lm import load, stream_generate
        except ImportError:
            raise ModelUnavailable("This model needs MLX, on an Apple Silicon Mac: uv sync --extra mlx") from None
        self.name, self.adapter, self._stream = name, adapter, stream_generate
        if adapter:
            from ..train import adapter_sha
            self.adapter_sha = adapter_sha(adapter)
        elif Path(name).is_dir():  # a merged model: its name alone doesn't say which weights it has
            from ..train import weights_sha
            self.adapter_sha = weights_sha(name)
        self._model, self._tokenizer = load(name, adapter_path=adapter)

    def reply(self, messages: list[dict], max_tokens: int) -> tuple[str, str]:
        prompt = self._tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
        text, finish = "", "stop"
        # With no sampler given, MLX always takes the likeliest token: the same as temperature 0.
        for part in self._stream(self._model, self._tokenizer, prompt, max_tokens=max_tokens):
            text += part.text
            finish = part.finish_reason or finish
        return text, finish
