"""Factory for LLM clients (DeepSeek, OpenRouter, Bailian, Ollama, OpenAI-compat)."""

from __future__ import annotations

from maroc_build.config import LLMConfig, load_dotenv
from maroc_build.llm.base import LLMClient, LLMError, LLMResponse, LLMTruncated, extract_json
from maroc_build.llm.cache import CachedClient, ReplyCache
from maroc_build.llm.ollama import OllamaClient
from maroc_build.llm.openai_compat import PRESETS, OpenAICompatClient
from maroc_build.llm.scripted import ScriptedClient


def make_client(cfg: LLMConfig) -> LLMClient:
    """Build an LLMClient from an immutable LLMConfig, loading .env if needed."""
    load_dotenv()
    p = cfg.provider.lower()
    if p in PRESETS:
        client: LLMClient = OpenAICompatClient.from_preset(
            p,
            cfg.model,
            api_key=cfg.api_key,
            base_url=cfg.base_url,
            json_mode=cfg.json_mode,
            timeout_s=cfg.timeout_s,
            temperature=cfg.temperature,
        )
    elif p in ("openai-compat", "openai-compatible"):
        if not cfg.base_url:
            raise LLMError("openai-compatible provider requires base_url")
        client = OpenAICompatClient(
            base_url=cfg.base_url,
            model=cfg.model,
            api_key=cfg.api_key,
            json_mode=cfg.json_mode,
            timeout_s=cfg.timeout_s,
            temperature=cfg.temperature,
        )
    elif p == "ollama":
        client = OllamaClient(
            model=cfg.model,
            base_url=cfg.base_url or "http://localhost:11434",
            num_ctx=cfg.num_ctx,
            json_mode=cfg.json_mode,
            timeout_s=cfg.timeout_s,
            temperature=cfg.temperature,
            think=cfg.think,
        )
    else:
        raise LLMError(f"unsupported LLM provider: {cfg.provider!r}")
    if cfg.cache_path:
        return CachedClient(client, cfg.cache_path)
    return client


__all__ = [
    "CachedClient",
    "LLMClient",
    "LLMError",
    "LLMResponse",
    "LLMTruncated",
    "OllamaClient",
    "OpenAICompatClient",
    "ReplyCache",
    "ScriptedClient",
    "extract_json",
    "make_client",
]
