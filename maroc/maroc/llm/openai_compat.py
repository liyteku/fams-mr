"""Client for OpenAI-compatible chat-completions servers.

Covers local runtimes (Ollama, vLLM, LM Studio, llama.cpp server, SGLang) and
hosted OpenAI-compatible endpoints. Standard library only, so a local setup
needs no extra packages.

    base_url examples: http://localhost:11434/v1   (Ollama)
                       http://localhost:8000/v1    (vLLM / SGLang)
                       http://localhost:1234/v1    (LM Studio)
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from maroc.llm.base import LLMError, LLMResponse, LLMTruncated

# How to ask for JSON. Servers differ in what they accept, so it is a setting:
#   "schema" - response_format json_schema (vLLM, LM Studio, recent Ollama)
#   "object" - response_format json_object (broadly supported)
#   "none"   - rely on the prompt; the caller extracts JSON from the text
JSON_MODES = ("schema", "object", "none")


class OpenAICompatClient:
    provider = "openai-compatible"

    def __init__(self, base_url: str, model: str, api_key: str | None = None,
                 json_mode: str = "none", timeout_s: float = 300.0,
                 temperature: float | None = 0.0):
        if json_mode not in JSON_MODES:
            raise ValueError(f"json_mode must be one of {JSON_MODES}")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.json_mode = json_mode
        self.timeout_s = timeout_s
        self.temperature = temperature

    def complete(self, system: str, messages: list[dict[str, str]], *,
                 schema: dict[str, Any] | None = None, max_tokens: int = 8000,
                 temperature: float | None = None, seed: int | None = None) -> LLMResponse:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "max_tokens": max_tokens,
        }
        temperature = self.temperature if temperature is None else temperature
        if temperature is not None:
            body["temperature"] = temperature
        if seed is not None:
            body["seed"] = seed
        if schema is not None and self.json_mode == "schema":
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "maroc", "schema": schema}}
        elif schema is not None and self.json_mode == "object":
            body["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(f"{self.base_url}/chat/completions",
                                     data=json.dumps(body).encode(), headers=headers, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                data = json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            raise LLMError(f"HTTP {e.code} from {self.base_url}: {detail}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            raise LLMError(f"cannot reach {self.base_url}: {e}") from e
        latency = time.perf_counter() - t0
        try:
            choice = data["choices"][0]
            text = choice["message"].get("content") or ""
            # vLLM / SGLang put reasoning in reasoning_content, LM Studio in reasoning.
            thinking = (choice["message"].get("reasoning_content")
                        or choice["message"].get("reasoning") or "")
        except (KeyError, IndexError) as e:
            raise LLMError(f"unexpected response shape: {str(data)[:300]}") from e
        usage = data.get("usage") or {}
        if choice.get("finish_reason") == "length":
            raise LLMTruncated("reply truncated at max_tokens", usage.get("completion_tokens"),
                               latency)
        return LLMResponse(text=text, model=data.get("model", self.model),
                           input_tokens=usage.get("prompt_tokens"),
                           output_tokens=usage.get("completion_tokens"),
                           latency_s=latency, raw=data, thinking=thinking)
