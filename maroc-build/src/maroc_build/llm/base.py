"""Provider-neutral LLM interface."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol


class LLMError(RuntimeError):
    """Provider failed to produce a usable answer (HTTP error, refusal, etc.)."""


class LLMTruncated(LLMError):
    """Reply hit max_tokens before completion."""

    def __init__(
        self,
        message: str,
        output_tokens: int | None = None,
        latency_s: float = 0.0,
        cached: bool = False,
    ):
        super().__init__(message)
        self.output_tokens = output_tokens
        self.latency_s = latency_s
        self.cached = cached


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_s: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict, repr=False)
    thinking: str = ""
    cached: bool = False
    cost_usd: float | None = None


class LLMClient(Protocol):
    provider: str
    model: str

    def complete(
        self,
        system: str,
        messages: list[dict[str, str]],
        *,
        schema: dict[str, Any] | None = None,
        max_tokens: int = 4096,
        temperature: float | None = None,
        seed: int | None = None,
    ) -> LLMResponse: ...


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def extract_json(text: str) -> Any:
    """Parse JSON from raw text, fenced ```json blocks, or outermost {...}."""
    text = _THINK.sub("", text)
    if "<think>" in text:
        text = text.split("<think>")[0]
    candidates = [text.strip()]
    candidates += [m.strip() for m in _FENCE.findall(text)]
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start : end + 1])
    last_error: Exception | None = None
    for c in candidates:
        try:
            return json.loads(c)
        except json.JSONDecodeError as e:
            last_error = e
    raise ValueError(f"no JSON object found in model reply ({last_error})")
