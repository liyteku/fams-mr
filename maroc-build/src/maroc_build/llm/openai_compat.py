"""OpenAI-compatible chat-completions client (DeepSeek, OpenRouter, Bailian, vLLM, etc.)."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from maroc_build.llm.base import LLMError, LLMResponse, LLMTruncated

JSON_MODES = ("schema", "object", "none")

PRESETS: dict[str, dict[str, str]] = {
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "env_key": "DEEPSEEK_API_KEY",
        "default_json_mode": "object",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "env_key": "OPENROUTER_API_KEY",
        "default_json_mode": "object",
    },
    "bailian": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "env_key": "DASHSCOPE_API_KEY",
        "default_json_mode": "object",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "env_key": "OPENAI_API_KEY",
        "default_json_mode": "schema",
    },
}


class OpenAICompatClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        json_mode: str = "object",
        timeout_s: float = 180.0,
        temperature: float | None = 0.0,
        provider: str = "openai-compatible",
        extra_headers: dict[str, str] | None = None,
    ):
        if json_mode not in JSON_MODES:
            raise ValueError(f"json_mode must be one of {JSON_MODES}")
        self.provider = provider
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.json_mode = json_mode
        self.timeout_s = timeout_s
        self.temperature = temperature
        self.extra_headers = dict(extra_headers or {})

    @classmethod
    def from_preset(
        cls,
        preset: str,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        json_mode: str | None = None,
        timeout_s: float = 180.0,
        temperature: float | None = 0.0,
    ) -> OpenAICompatClient:
        if preset not in PRESETS:
            raise ValueError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
        info = PRESETS[preset]
        key = api_key or os.environ.get(info["env_key"])
        if not key:
            raise LLMError(f"missing API key for {preset}: set {info['env_key']}")
        extra = (
            {"HTTP-Referer": "https://github.com/liyteku/fams-mr", "X-Title": "maroc-build"}
            if preset == "openrouter"
            else {}
        )
        return cls(
            base_url=base_url or info["base_url"],
            model=model,
            api_key=key,
            json_mode=json_mode or info["default_json_mode"],
            timeout_s=timeout_s,
            temperature=temperature,
            provider=preset,
            extra_headers=extra,
        )

    def complete(
        self,
        system: str,
        messages: list[dict[str, str]],
        *,
        schema: dict[str, Any] | None = None,
        max_tokens: int = 4096,
        temperature: float | None = None,
        seed: int | None = None,
    ) -> LLMResponse:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "max_tokens": max_tokens,
        }
        temp = self.temperature if temperature is None else temperature
        if temp is not None:
            body["temperature"] = temp
        if seed is not None:
            body["seed"] = seed
        if schema is not None and self.json_mode == "schema":
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "maroc_build", "schema": schema, "strict": True},
            }
        elif schema is not None and self.json_mode == "object":
            body["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers=headers,
            method="POST",
        )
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
            msg = choice["message"]
            text = msg.get("content") or ""
            thinking = msg.get("reasoning_content") or msg.get("reasoning") or ""
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"unexpected response shape: {str(data)[:300]}") from e
        usage = data.get("usage") or {}
        if choice.get("finish_reason") == "length":
            raise LLMTruncated(
                "reply truncated at max_tokens", usage.get("completion_tokens"), latency
            )
        cost = usage.get("cost")
        return LLMResponse(
            text=text,
            model=data.get("model", self.model),
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
            latency_s=latency,
            raw=data,
            thinking=thinking,
            cost_usd=float(cost) if isinstance(cost, (int, float)) else None,
        )
