"""Offline client that replays canned replies: for tests and dry runs."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from maroc.llm.base import LLMError, LLMResponse

# An exception instance is raised instead of answering (e.g. LLMTruncated).
Reply = str | dict | Exception | Callable[[str, list[dict[str, str]]], str]


class ScriptedClient:
    provider = "scripted"

    def __init__(self, replies: list[Reply], model: str = "scripted"):
        self.replies = list(replies)
        self.model = model
        self.calls: list[dict[str, Any]] = []

    def complete(self, system: str, messages: list[dict[str, str]], *,
                 schema: dict[str, Any] | None = None, max_tokens: int = 8000,
                 temperature: float | None = None, seed: int | None = None) -> LLMResponse:
        self.calls.append({"system": system, "messages": list(messages), "schema": schema,
                           "max_tokens": max_tokens, "temperature": temperature, "seed": seed})
        if not self.replies:
            raise LLMError("scripted client ran out of replies")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if callable(reply):
            reply = reply(system, messages)
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return LLMResponse(text=text, model=self.model, input_tokens=0, output_tokens=0)
