from __future__ import annotations

import httpx

from . import ModelUnavailable


class OllamaModel:
    """A model served by Ollama on this computer."""

    adapter = None

    def __init__(self, name: str, url: str = "http://localhost:11434", client: httpx.Client | None = None):
        self.name, self.url = name, url
        self._client = client or httpx.Client(timeout=300)

    def reply(self, messages: list[dict], max_tokens: int) -> tuple[str, str]:
        body = {"model": self.name, "messages": messages, "stream": False,
                "options": {"temperature": 0, "num_predict": max_tokens, "num_ctx": 2048}}
        try:
            r = self._client.post(f"{self.url}/api/chat", json=body)
        except httpx.HTTPError as e:
            raise ModelUnavailable(f"Ollama is not reachable at {self.url} ({e}). Start it with: ollama serve") from None
        if r.status_code == 404:
            raise ModelUnavailable(f"Ollama doesn't have {self.name}. Get it with: ollama pull {self.name}")
        try:
            data = r.raise_for_status().json()
            return data["message"]["content"], "length" if data.get("done_reason") == "length" else "stop"
        except (httpx.HTTPStatusError, ValueError, KeyError, TypeError):
            raise ModelUnavailable(f"Ollama gave an unexpected answer ({r.status_code}): {r.text[:200]}") from None
