"""Provider-neutral LLM interface used by the orchestrator and chat deciders.

A client takes a system prompt plus chat messages and returns text. When a
JSON schema is given, providers that support constrained decoding use it;
the caller still parses and validates the text, so every provider works the
same way from the outside.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol


class LLMError(RuntimeError):
    """The provider could not produce a usable answer (HTTP error, refusal,
    truncated output)."""


class LLMTruncated(LLMError):
    """The reply hit the output limit before it was complete, typically a
    reasoning model thinking for too long. Unlike a failed call, the planner
    can ask again."""

    def __init__(self, message: str, output_tokens: int | None = None, latency_s: float = 0.0,
                 cached: bool = False):
        super().__init__(message)
        self.output_tokens = output_tokens
        self.latency_s = latency_s
        self.cached = cached       # replayed from a reply cache (maroc.llm.cache)


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_s: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict, repr=False)
    thinking: str = ""     # reasoning text, when the provider returns it separately
    # Answered from a reply cache (maroc.llm.cache), not the server; latency_s
    # is then that of the call that produced the reply.
    cached: bool = False


class LLMClient(Protocol):
    provider: str
    model: str

    def complete(self, system: str, messages: list[dict[str, str]], *,
                 schema: dict[str, Any] | None = None, max_tokens: int = 8000,
                 temperature: float | None = None, seed: int | None = None) -> LLMResponse:
        """temperature / seed override the client's settings for this call
        (seed where the server supports one)."""
        ...


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def extract_json(text: str) -> Any:
    """Parse the JSON object in a model reply: the whole reply, a fenced
    ```json block, or the outermost {...} span, in that order. Reasoning
    blocks (<think>...</think>, as Qwen3 / DeepSeek-R1 emit) are dropped."""
    text = _THINK.sub("", text)
    if "<think>" in text:              # unterminated: reasoning was cut off
        text = text.split("<think>")[0]
    candidates = [text.strip()]
    candidates += [m.strip() for m in _FENCE.findall(text)]
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start:end + 1])
    last_error: Exception | None = None
    for c in candidates:
        try:
            return json.loads(c)
        except json.JSONDecodeError as e:
            last_error = e
    raise ValueError(f"no JSON object found in model reply ({last_error})")
