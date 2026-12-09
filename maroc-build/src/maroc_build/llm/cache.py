"""SQLite reply cache for reproducible, zero-waste LLM evaluation."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from maroc_build.llm.base import LLMClient, LLMError, LLMResponse, LLMTruncated

SETTINGS = ("think", "num_ctx", "temperature", "json_mode", "effort")


def client_identity(client: LLMClient) -> dict[str, Any]:
    ident: dict[str, Any] = {"provider": client.provider, "model": client.model}
    ident.update({n: getattr(client, n) for n in SETTINGS if hasattr(client, n)})
    fingerprint = getattr(client, "fingerprint", None)
    if callable(fingerprint):
        ident.update(fingerprint())
    elif hasattr(client, "base_url"):
        ident["base_url"] = client.base_url
    return ident


def request_key(
    identity: dict[str, Any],
    system: str,
    messages: list[dict[str, str]],
    schema: dict[str, Any] | None,
    max_tokens: int | None,
    temperature: float | None,
    seed: int | None,
) -> str:
    blob = json.dumps(
        {
            "client": identity,
            "system": system,
            "messages": messages,
            "schema": schema,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class ReplyCache:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path, timeout=120)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, "
            "reply TEXT NOT NULL, client TEXT NOT NULL, source TEXT NOT NULL, "
            "created REAL NOT NULL)"
        )
        self._db.commit()

    def get(self, key: str) -> dict[str, Any] | None:
        row = self._db.execute("SELECT reply FROM replies WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(
        self, key: str, reply: dict[str, Any], client: dict[str, Any], source: str = "call"
    ) -> bool:
        cur = self._db.execute(
            "INSERT OR IGNORE INTO replies VALUES (?, ?, ?, ?, ?)",
            (
                key,
                json.dumps(reply, ensure_ascii=False),
                json.dumps(client, sort_keys=True, ensure_ascii=False),
                source,
                time.time(),
            ),
        )
        self._db.commit()
        return cur.rowcount == 1

    def __len__(self) -> int:
        return int(self._db.execute("SELECT COUNT(*) FROM replies").fetchone()[0])

    def close(self) -> None:
        self._db.close()


def _reply_record(resp: LLMResponse) -> dict[str, Any]:
    return {
        "text": resp.text,
        "model": resp.model,
        "input_tokens": resp.input_tokens,
        "output_tokens": resp.output_tokens,
        "latency_s": resp.latency_s,
        "thinking": resp.thinking,
        "cost_usd": resp.cost_usd,
    }


def _replay(record: dict[str, Any]) -> LLMResponse:
    if "truncated" in record:
        raise LLMTruncated(
            record["truncated"],
            record.get("output_tokens"),
            record.get("latency_s") or 0.0,
            cached=True,
        )
    return LLMResponse(
        text=record["text"],
        model=record["model"],
        input_tokens=record.get("input_tokens"),
        output_tokens=record.get("output_tokens"),
        latency_s=record.get("latency_s") or 0.0,
        thinking=record.get("thinking") or "",
        cost_usd=record.get("cost_usd"),
        cached=True,
    )


class CachedClient:
    def __init__(self, inner: LLMClient, cache: ReplyCache | str | Path, only: bool = False):
        self.inner = inner
        self.cache = cache if isinstance(cache, ReplyCache) else ReplyCache(cache)
        self.only = only
        self.identity = client_identity(inner)
        self.hits = 0
        self.misses = 0

    @property
    def provider(self) -> str:
        return self.inner.provider

    @property
    def model(self) -> str:
        return self.inner.model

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
        key = request_key(self.identity, system, messages, schema, max_tokens, temperature, seed)
        record = self.cache.get(key)
        if record is not None:
            self.hits += 1
            return _replay(record)
        if self.only:
            raise LLMError(f"cache miss in {self.cache.path} (cache-only mode)")
        self.misses += 1
        try:
            resp = self.inner.complete(
                system,
                messages,
                schema=schema,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
            )
        except LLMTruncated as e:
            self.cache.put(
                key,
                {"truncated": str(e), "output_tokens": e.output_tokens, "latency_s": e.latency_s},
                self.identity,
            )
            raise
        self.cache.put(key, _reply_record(resp), self.identity)
        return resp
