"""Client for Ollama's native chat API (/api/chat).

Prefer this over Ollama's OpenAI-compatible endpoint: only the native API
sets the context window per request (`num_ctx`). Ollama's default window is
a few thousand tokens and it silently drops the start of longer prompts; a
planning prompt plus a couple of repair rounds needs more than that, and a
reasoning model's thinking counts against the same window.
Structured output uses `format` (a JSON schema, Ollama 0.5+). Standard
library only.

    base_url: http://localhost:11434
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from maroc.llm.base import LLMError, LLMResponse, LLMTruncated


class OllamaClient:
    provider = "ollama"

    def __init__(self, model: str, base_url: str = "http://localhost:11434",
                 num_ctx: int = 32768, json_mode: str = "schema", timeout_s: float = 600.0,
                 temperature: float | None = 0.0, think: bool | None = None):
        if json_mode not in ("schema", "object", "none"):
            raise ValueError("json_mode must be one of ('schema', 'object', 'none')")
        self.base_url = base_url.rstrip("/").removesuffix("/v1")
        self.model = model
        self.num_ctx = num_ctx
        self.json_mode = json_mode
        self.timeout_s = timeout_s
        self.temperature = temperature
        self.think = think   # None: model default; False turns reasoning off (Qwen3 etc.)

    def _get(self, path: str) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(f"{self.base_url}{path}", timeout=30) as r:
                return json.loads(r.read())
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            raise LLMError(f"cannot reach Ollama at {self.base_url}: {e}") from e

    def fingerprint(self) -> dict[str, Any]:
        """What decides the replies besides the request and the settings: the
        model's weights (digest) and the server build. A reply cache keys on
        it, so a model pulled again or a new server version asks afresh."""
        names = {self.model, self.model if ":" in self.model else f"{self.model}:latest"}
        digest = next((m.get("digest") for m in self._get("/api/tags").get("models", [])
                       if m.get("name") in names or m.get("model") in names), None)
        if digest is None:
            raise LLMError(f"model {self.model!r} is not on the Ollama server at {self.base_url}")
        return {"digest": digest, "server": self._get("/api/version").get("version")}

    def complete(self, system: str, messages: list[dict[str, str]], *,
                 schema: dict[str, Any] | None = None, max_tokens: int = 8000,
                 temperature: float | None = None, seed: int | None = None) -> LLMResponse:
        options: dict[str, Any] = {"num_ctx": self.num_ctx, "num_predict": max_tokens}
        temperature = self.temperature if temperature is None else temperature
        if temperature is not None:
            options["temperature"] = temperature
        if seed is not None:
            options["seed"] = seed
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "stream": False,
            "options": options,
        }
        if schema is not None and self.json_mode == "schema":
            body["format"] = schema
        elif schema is not None and self.json_mode == "object":
            body["format"] = "json"
        if self.think is not None:
            body["think"] = self.think
        req = urllib.request.Request(f"{self.base_url}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                data = json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            raise LLMError(f"HTTP {e.code} from {self.base_url}: {detail}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            raise LLMError(f"cannot reach Ollama at {self.base_url}: {e}") from e
        latency = time.perf_counter() - t0
        try:
            text = data["message"].get("content") or ""
            thinking = data["message"].get("thinking") or ""
        except (KeyError, AttributeError) as e:
            raise LLMError(f"unexpected response shape: {str(data)[:300]}") from e
        if data.get("done_reason") == "length":
            raise LLMTruncated("reply truncated at max_tokens (num_predict)",
                               data.get("eval_count"), latency)
        prompt_tokens = data.get("prompt_eval_count")
        if prompt_tokens and prompt_tokens >= self.num_ctx:
            raise LLMError(f"prompt filled the whole context window ({prompt_tokens} tokens); "
                           "raise num_ctx")
        return LLMResponse(text=text, model=data.get("model", self.model),
                           input_tokens=prompt_tokens, output_tokens=data.get("eval_count"),
                           latency_s=latency, raw=data, thinking=thinking)
