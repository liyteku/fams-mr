"""Client for Claude through the official Anthropic SDK (`pip install anthropic`).

Credentials come from the environment the SDK reads (ANTHROPIC_API_KEY, or an
`ant auth login` profile). Requests opt into server-side refusal fallback
(`fallbacks="default"`), so a request a safety classifier declines is re-run
on Anthropic's recommended fallback model instead of failing the plan.
"""

from __future__ import annotations

import time
from typing import Any

from maroc.llm.base import LLMError, LLMResponse, LLMTruncated

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ClaudeClient:
    provider = "anthropic"

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "high",
                 fallbacks: bool = True, timeout_s: float = 600.0):
        try:
            import anthropic
        except ImportError as e:  # optional dependency
            raise LLMError("the Claude client needs the anthropic SDK: "
                           "uv pip install -e '.[claude]'") from e
        self._anthropic = anthropic
        self._client = anthropic.Anthropic(timeout=timeout_s)
        self.model = model
        # Planning is reasoning-heavy, so default to high effort; lower it for
        # per-step deciders where latency matters more.
        self.effort = effort
        self.fallbacks = fallbacks

    def complete(self, system: str, messages: list[dict[str, str]], *,
                 schema: dict[str, Any] | None = None, max_tokens: int = 16000,
                 temperature: float | None = None, seed: int | None = None) -> LLMResponse:
        # The Messages API has no seed; a temperature override is not sent
        # either, since effort-based reasoning fixes sampling.
        output_config: dict[str, Any] = {"effort": self.effort}
        if schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        kwargs: dict[str, Any] = {"model": self.model, "max_tokens": max_tokens, "system": system,
                                  "messages": messages, "output_config": output_config}
        if self.fallbacks:
            kwargs.update(betas=[FALLBACK_BETA], fallbacks="default")
        a = self._anthropic
        t0 = time.perf_counter()
        try:
            resp = self._client.beta.messages.create(**kwargs)
        except a.BadRequestError as e:
            raise LLMError(f"bad request: {e.message}") from e
        except a.AuthenticationError as e:
            raise LLMError("authentication failed: set ANTHROPIC_API_KEY or run `ant auth login`") from e
        except a.RateLimitError as e:
            raise LLMError("rate limited (the SDK already retried)") from e
        except a.APIStatusError as e:
            raise LLMError(f"API error {e.status_code}: {e.message}") from e
        except a.APIConnectionError as e:
            raise LLMError(f"cannot reach the Anthropic API: {e}") from e
        latency = time.perf_counter() - t0
        if resp.stop_reason == "refusal":
            category = getattr(resp.stop_details, "category", None) if resp.stop_details else None
            raise LLMError(f"model declined the request (category: {category})")
        if resp.stop_reason == "max_tokens":
            raise LLMTruncated("reply truncated at max_tokens", resp.usage.output_tokens, latency)
        text = "".join(b.text for b in resp.content if b.type == "text")
        return LLMResponse(text=text, model=resp.model,
                           input_tokens=resp.usage.input_tokens,
                           output_tokens=resp.usage.output_tokens,
                           latency_s=latency, raw={"id": resp.id})
