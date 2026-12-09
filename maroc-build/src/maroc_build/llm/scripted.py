"""Deterministic scripted LLM client for offline unit testing."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from maroc_build.llm.base import LLMError, LLMResponse


class ScriptedClient:
    provider = "scripted"
    model = "scripted"

    def __init__(self, replies: Iterable[str | Exception]):
        self._replies = list(replies)
        self.calls: list[dict[str, Any]] = []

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
        self.calls.append(
            {
                "system": system,
                "messages": list(messages),
                "schema": schema,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "seed": seed,
            }
        )
        if not self._replies:
            raise LLMError("ScriptedClient ran out of scripted replies")
        nxt = self._replies.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return LLMResponse(text=nxt, model=self.model, input_tokens=0, output_tokens=0)
