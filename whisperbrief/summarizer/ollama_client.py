"""Ollama HTTP client. Localhost-only; explicit, no DNS lookup."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Iterator

import httpx

logger = logging.getLogger(__name__)


class OllamaError(RuntimeError):
    pass


class OllamaUnreachable(OllamaError):
    pass


@dataclass
class OllamaClient:
    host: str  # e.g. "http://localhost:11434"
    timeout: float = 120.0

    def __post_init__(self) -> None:
        self._client = httpx.Client(base_url=self.host, timeout=self.timeout)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "OllamaClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def ping(self) -> bool:
        try:
            r = self._client.get("/api/tags")
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    def chat(
        self,
        model: str,
        system: str,
        user: str,
        *,
        stream: bool = False,
        options: dict | None = None,
    ) -> str:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": stream,
            "options": options or {},
        }
        try:
            if stream:
                return self._chat_streaming(payload)
            r = self._client.post("/api/chat", json=payload)
            r.raise_for_status()
            data = r.json()
            return (data.get("message") or {}).get("content", "").strip()
        except httpx.ConnectError as e:
            raise OllamaUnreachable(
                f"Ollama unreachable at {self.host}. Run `ollama serve`."
            ) from e
        except httpx.HTTPError as e:
            raise OllamaError(f"Ollama HTTP error: {e}") from e

    def _chat_streaming(self, payload: dict) -> str:
        chunks: list[str] = []
        try:
            with self._client.stream("POST", "/api/chat", json=payload) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    obj = json.loads(line)
                    msg = obj.get("message") or {}
                    if "content" in msg:
                        chunks.append(msg["content"])
                    if obj.get("done"):
                        break
        except httpx.ConnectError as e:
            raise OllamaUnreachable(
                f"Ollama unreachable at {self.host}. Run `ollama serve`."
            ) from e
        return "".join(chunks).strip()

    def stream_chat(
        self,
        model: str,
        system: str,
        user: str,
        *,
        options: dict | None = None,
    ) -> Iterator[str]:
        """Yield content tokens as they arrive."""
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": True,
            "options": options or {},
        }
        try:
            with self._client.stream("POST", "/api/chat", json=payload) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    obj = json.loads(line)
                    msg = obj.get("message") or {}
                    content = msg.get("content")
                    if content:
                        yield content
                    if obj.get("done"):
                        break
        except httpx.ConnectError as e:
            raise OllamaUnreachable(
                f"Ollama unreachable at {self.host}. Run `ollama serve`."
            ) from e
