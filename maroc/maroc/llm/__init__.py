"""LLM clients: Ollama, OpenAI-compatible servers, Claude, and scripted."""

from __future__ import annotations

import os

from maroc.llm.base import LLMClient, LLMError, LLMResponse, LLMTruncated, extract_json

__all__ = ["PROVIDERS", "LLMClient", "LLMError", "LLMResponse", "LLMTruncated", "extract_json",
           "make_client"]

PROVIDERS = ("ollama", "openai-compatible", "anthropic")


def make_client(provider: str, model: str | None = None, base_url: str | None = None,
                api_key: str | None = None, **kw) -> LLMClient:
    """Build a client from CLI-style settings, falling back to environment
    variables (MAROC_LLM_BASE_URL, MAROC_LLM_MODEL, MAROC_LLM_API_KEY).
    Keyword arguments a provider does not take, or set to None, are dropped
    so one set of CLI flags works for every provider."""
    kw = {k: v for k, v in kw.items() if v is not None}
    model = model or os.environ.get("MAROC_LLM_MODEL")
    base_url = base_url or os.environ.get("MAROC_LLM_BASE_URL")
    if provider in ("anthropic", "claude"):
        from maroc.llm.claude import DEFAULT_MODEL, ClaudeClient

        return ClaudeClient(model or DEFAULT_MODEL, **_only(kw, "effort", "fallbacks", "timeout_s"))
    if not model:
        raise LLMError("set --llm-model (or MAROC_LLM_MODEL) to the model your server serves")
    if provider == "ollama":
        from maroc.llm.ollama import OllamaClient

        return OllamaClient(model, base_url or "http://localhost:11434",
                            **_only(kw, "num_ctx", "json_mode", "timeout_s", "temperature", "think"))
    if provider in ("openai", "openai-compatible", "local"):
        from maroc.llm.openai_compat import OpenAICompatClient

        return OpenAICompatClient(base_url or "http://localhost:8000/v1", model,
                                  api_key=api_key or os.environ.get("MAROC_LLM_API_KEY"),
                                  **_only(kw, "json_mode", "timeout_s", "temperature"))
    raise LLMError(f"unknown LLM provider {provider!r}; choose from {PROVIDERS}")


def _only(kw: dict, *names: str) -> dict:
    return {k: v for k, v in kw.items() if k in names}
