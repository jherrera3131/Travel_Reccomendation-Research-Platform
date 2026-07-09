from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List
from urllib import error, request


@dataclass
class LLMResponse:
    provider: str
    model: str
    content: str


class OllamaClient:
    """
    Minimal Ollama chat client using only the Python standard library.

    Ollama defaults to http://localhost:11434. The model and timeout can be
    changed with OLLAMA_MODEL and OLLAMA_TIMEOUT without touching project code.
    """

    def __init__(self, host: str | None = None, model: str | None = None, timeout: float | None = None) -> None:
        self.host = (host or os.getenv("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        self.model = model or os.getenv("OLLAMA_MODEL") or "llama3.2:3b"
        self.timeout = timeout if timeout is not None else self._timeout_from_env()

    @staticmethod
    def _timeout_from_env() -> float:
        raw = os.getenv("OLLAMA_TIMEOUT", "120")
        try:
            return float(raw)
        except ValueError:
            return 120.0

    def chat(self, messages: List[Dict[str, str]], options: Dict[str, Any] | None = None) -> LLMResponse:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": "json",
            "options": options or {"temperature": 0.2},
        }

        body = json.dumps(payload).encode("utf-8")
        req = request.Request(
            f"{self.host}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
        except error.URLError as exc:
            raise RuntimeError(f"Ollama request failed: {exc}") from exc
        except TimeoutError as exc:
            raise RuntimeError("Ollama request timed out") from exc

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError("Ollama returned non-JSON HTTP response") from exc

        content = ""
        if isinstance(data.get("message"), dict):
            content = str(data["message"].get("content", ""))
        elif "response" in data:
            content = str(data.get("response", ""))

        if not content.strip():
            raise RuntimeError("Ollama returned an empty response")

        return LLMResponse(provider="ollama", model=self.model, content=content)
