"""Unit tests for LLM base utilities and SQLite reply cache."""

from __future__ import annotations

from maroc_build.llm.base import extract_json
from maroc_build.llm.cache import CachedClient
from maroc_build.llm.scripted import ScriptedClient


def test_extract_json_handles_fences_and_thinking():
    raw = '<think>let me calculate coordinates...</think>\n```json\n{"a": 1, "b": [2, 3]}\n```'
    assert extract_json(raw) == {"a": 1, "b": [2, 3]}


def test_cached_client_replays_identical_requests(tmp_path):
    inner = ScriptedClient(['{"ok": true}'])
    cached = CachedClient(inner, tmp_path / "cache.sqlite")
    r1 = cached.complete("sys", [{"role": "user", "content": "hi"}])
    r2 = cached.complete("sys", [{"role": "user", "content": "hi"}])
    assert not r1.cached
    assert r2.cached
    assert r1.text == r2.text == '{"ok": true}'
    assert len(inner.calls) == 1
    assert cached.hits == 1 and cached.misses == 1
