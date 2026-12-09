"""Replies kept on disk: a request asked before is answered from the file.

At temperature 0, and at the seed the planner fixes for each sampled draft,
the server gives the same reply to the same request (in our runs 100 first
drafts came back word for word the same, and a rerun changed only the
episodes whose requests changed). Most requests of an evaluation are ones an earlier
run already asked, word for word: the prompt and the layouts are the same.
Answering those from a file leaves the server only the new ones, and an
ablation that drops a layer of the planner (its calls are a prefix of the
full planner's) needs almost none.

The key holds everything that can change the reply: the provider and model
(with the model's digest and the server's version where the server reports
them), the client settings that change what a model writes, the system
prompt, the messages, the schema, the output budget, the temperature and the
seed. A cut-off reply is kept too (it repeats like any other, and costs the
most); a call that failed is not.

A reply from the file says so (`cached`) and carries the latency of the call
that produced it, so planning time reads as it would against the server.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from maroc.llm.base import LLMClient, LLMError, LLMResponse, LLMTruncated

# Client attributes that change what a model writes (the names
# maroc.eval.cli_common.llm_settings records with each run).
SETTINGS = ("think", "num_ctx", "temperature", "json_mode", "effort")


def client_identity(client: LLMClient) -> dict[str, Any]:
    """What besides the request decides a client's replies. A client with a
    `fingerprint()` (Ollama: model digest, server version) adds it; others
    add their server URL."""
    ident: dict[str, Any] = {"provider": client.provider, "model": client.model}
    ident.update({n: getattr(client, n) for n in SETTINGS if hasattr(client, n)})
    fingerprint = getattr(client, "fingerprint", None)
    if callable(fingerprint):
        ident.update(fingerprint())
    elif hasattr(client, "base_url"):
        ident["base_url"] = client.base_url
    return ident


def request_key(identity: dict[str, Any], system: str, messages: list[dict[str, str]],
                schema: dict[str, Any] | None, max_tokens: int | None,
                temperature: float | None, seed: int | None) -> str:
    blob = json.dumps({"client": identity, "system": system, "messages": messages,
                       "schema": schema, "max_tokens": max_tokens,
                       "temperature": temperature, "seed": seed},
                      sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class ReplyCache:
    """Replies by request key, in an SQLite file that runs can share (one
    writer at a time; SQLite does the locking)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path, timeout=120)
        self._db.execute("PRAGMA journal_mode=WAL")
        # source: 'call' (asked by a run) or 'trace:<run>' (read back from a
        # run's traces, maroc-cache import)
        self._db.execute("CREATE TABLE IF NOT EXISTS replies (key TEXT PRIMARY KEY, "
                         "reply TEXT NOT NULL, client TEXT NOT NULL, source TEXT NOT NULL, "
                         "created REAL NOT NULL)")
        self._db.commit()

    def get(self, key: str) -> dict[str, Any] | None:
        row = self._db.execute("SELECT reply FROM replies WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, reply: dict[str, Any], client: dict[str, Any],
            source: str = "call") -> bool:
        """Keep a reply unless the key has one already; True if it was new."""
        cur = self._db.execute(
            "INSERT OR IGNORE INTO replies VALUES (?, ?, ?, ?, ?)",
            (key, json.dumps(reply, ensure_ascii=False),
             json.dumps(client, sort_keys=True, ensure_ascii=False), source, time.time()))
        self._db.commit()
        return cur.rowcount == 1

    def __len__(self) -> int:
        return self._db.execute("SELECT COUNT(*) FROM replies").fetchone()[0]

    def counts(self) -> dict[str, int]:
        """Replies kept, by source."""
        rows = self._db.execute("SELECT source, COUNT(*) FROM replies GROUP BY source")
        return dict(rows.fetchall())

    def close(self) -> None:
        self._db.close()


def reply_record(resp: LLMResponse) -> dict[str, Any]:
    return {"text": resp.text, "model": resp.model, "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens, "latency_s": resp.latency_s,
            "thinking": resp.thinking}


def truncated_record(e: LLMTruncated) -> dict[str, Any]:
    return {"truncated": str(e), "output_tokens": e.output_tokens, "latency_s": e.latency_s}


def replay(record: dict[str, Any]) -> LLMResponse:
    """The reply a record holds; raises LLMTruncated for a cut-off one."""
    if "truncated" in record:
        raise LLMTruncated(record["truncated"], record.get("output_tokens"),
                           record.get("latency_s") or 0.0, cached=True)
    return LLMResponse(text=record["text"], model=record["model"],
                       input_tokens=record.get("input_tokens"),
                       output_tokens=record.get("output_tokens"),
                       latency_s=record.get("latency_s") or 0.0,
                       thinking=record.get("thinking") or "", cached=True)


class CachedClient:
    """An LLM client that answers requests asked before from a ReplyCache and
    passes the others on to `inner`, keeping their replies. With `only`, it
    never calls the server: a request not in the file raises LLMError."""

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

    def __getattr__(self, name: str) -> Any:
        # The client's settings (think, num_ctx, ...) read through, so a run
        # records the same settings with or without the cache.
        inner = self.__dict__.get("inner")
        if inner is None or name.startswith("__"):
            raise AttributeError(name)
        return getattr(inner, name)

    def complete(self, system: str, messages: list[dict[str, str]], *,
                 schema: dict[str, Any] | None = None, max_tokens: int = 8000,
                 temperature: float | None = None, seed: int | None = None) -> LLMResponse:
        key = request_key(self.identity, system, messages, schema, max_tokens, temperature, seed)
        record = self.cache.get(key)
        if record is not None:
            self.hits += 1
            return replay(record)
        if self.only:
            raise LLMError(f"no reply in the cache {self.cache.path} for this request, and the "
                           "cache is the only source")
        self.misses += 1
        try:
            resp = self.inner.complete(system, messages, schema=schema, max_tokens=max_tokens,
                                       temperature=temperature, seed=seed)
        except LLMTruncated as e:
            self.cache.put(key, truncated_record(e), self.identity)
            raise
        self.cache.put(key, reply_record(resp), self.identity)
        return resp
