from types import SimpleNamespace

import pytest

from maroc.llm import LLMError, LLMTruncated, extract_json, make_client
from maroc.llm.ollama import OllamaClient
from maroc.llm.openai_compat import OpenAICompatClient
from maroc.llm.scripted import ScriptedClient

SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
MSGS = [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize("text", [
    '{"ok": true}',
    'Sure:\n```json\n{"ok": true}\n```',
    'Here is the plan {"ok": true} hope it helps',
    '<think>maybe {"ok": false}? no.</think>\n{"ok": true}',
])
def test_extract_json_finds_the_object(text):
    assert extract_json(text) == {"ok": True}


def test_extract_json_rejects_cut_off_reasoning():
    with pytest.raises(ValueError):
        extract_json('<think>the plan is {"ok": true} or')


def test_openai_compatible_request_and_reply(stub_server):
    srv = stub_server(lambda path, body: (200, {
        "model": "qwen-test", "usage": {"prompt_tokens": 11, "completion_tokens": 3},
        "choices": [{"message": {"content": '{"ok": true}', "reasoning_content": "hmm"},
                     "finish_reason": "stop"}]}))
    client = OpenAICompatClient(srv.url + "/v1", "qwen-test", api_key="k", json_mode="schema")
    resp = client.complete("sys", MSGS, schema=SCHEMA)
    assert extract_json(resp.text) == {"ok": True} and resp.thinking == "hmm"
    assert (resp.model, resp.input_tokens, resp.output_tokens) == ("qwen-test", 11, 3)
    path, body, headers = srv.requests[0]
    assert path == "/v1/chat/completions"
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert body["response_format"]["json_schema"]["schema"] == SCHEMA
    assert headers["Authorization"] == "Bearer k"


def test_openai_compatible_errors(stub_server):
    srv = stub_server(lambda path, body: (200, {
        "choices": [{"message": {"content": "{"}, "finish_reason": "length"}]}))
    with pytest.raises(LLMError, match="truncated"):
        OpenAICompatClient(srv.url, "m").complete("s", MSGS)
    bad = stub_server(lambda path, body: (500, {"error": "boom"}))
    with pytest.raises(LLMError, match="HTTP 500"):
        OpenAICompatClient(bad.url, "m").complete("s", MSGS)
    with pytest.raises(LLMError, match="cannot reach"):
        OpenAICompatClient("http://127.0.0.1:9", "m", timeout_s=2).complete("s", MSGS)


def test_ollama_native_request(stub_server):
    srv = stub_server(lambda path, body: (200, {
        "model": "qwen3:14b", "message": {"role": "assistant", "content": '{"ok": true}',
                                          "thinking": "A reaches the bar."},
        "done_reason": "stop", "prompt_eval_count": 120, "eval_count": 9}))
    client = OllamaClient("qwen3:14b", srv.url + "/v1", num_ctx=8192, think=False)
    resp = client.complete("sys", MSGS, schema=SCHEMA, max_tokens=500)
    assert resp.input_tokens == 120 and extract_json(resp.text) == {"ok": True}
    assert resp.thinking == "A reaches the bar."
    path, body, _ = srv.requests[0]
    assert path == "/api/chat"            # the /v1 suffix is dropped
    assert body["format"] == SCHEMA and body["stream"] is False and body["think"] is False
    assert body["options"] == {"num_ctx": 8192, "num_predict": 500, "temperature": 0.0}
    client.complete("sys", MSGS, schema=SCHEMA, max_tokens=500, temperature=0.7, seed=42)
    assert srv.requests[1][1]["options"] == {"num_ctx": 8192, "num_predict": 500,
                                             "temperature": 0.7, "seed": 42}


def test_ollama_detects_truncation_and_full_context(stub_server):
    srv = stub_server(lambda path, body: (200, {"message": {"content": "{"}, "done_reason": "length",
                                                "eval_count": 8000}))
    with pytest.raises(LLMTruncated, match="truncated") as cut:
        OllamaClient("m", srv.url).complete("s", MSGS)
    assert cut.value.output_tokens == 8000
    full = stub_server(lambda path, body: (200, {"message": {"content": "{}"}, "done_reason": "stop",
                                                 "prompt_eval_count": 4096}))
    with pytest.raises(LLMError, match="num_ctx"):
        OllamaClient("m", full.url, num_ctx=4096).complete("s", MSGS)


def test_make_client_routes_and_filters_flags(monkeypatch):
    monkeypatch.delenv("MAROC_LLM_MODEL", raising=False)
    monkeypatch.delenv("MAROC_LLM_BASE_URL", raising=False)
    c = make_client("ollama", "qwen3:8b", num_ctx=4096, json_mode=None, effort="low")
    assert isinstance(c, OllamaClient) and c.num_ctx == 4096 and c.json_mode == "schema"
    c = make_client("openai-compatible", "m", "http://h:1/v1", num_ctx=4096, think=True)
    assert isinstance(c, OpenAICompatClient) and c.base_url == "http://h:1/v1"
    with pytest.raises(LLMError, match="llm-model"):
        make_client("ollama")
    with pytest.raises(LLMError, match="unknown"):
        make_client("nope", "m")


def test_scripted_client_replays_in_order():
    c = ScriptedClient(["a", {"b": 1}, lambda system, messages: messages[-1]["content"]])
    assert [c.complete("s", MSGS).text for _ in range(3)] == ["a", '{"b": 1}', "hi"]
    with pytest.raises(LLMError):
        c.complete("s", MSGS)


class _FakeMessages:
    def __init__(self, resp):
        self.resp, self.kwargs = resp, None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.resp


def _claude(monkeypatch, stop_reason="end_turn", text='{"ok": true}'):
    pytest.importorskip("anthropic")
    from maroc.llm.claude import ClaudeClient

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    client = ClaudeClient()
    resp = SimpleNamespace(stop_reason=stop_reason, stop_details=None, id="msg_1",
                           model="claude-opus-5-5",
                           content=[SimpleNamespace(type="text", text=text)],
                           usage=SimpleNamespace(input_tokens=5, output_tokens=7))
    fake = _FakeMessages(resp)
    client._client = SimpleNamespace(beta=SimpleNamespace(messages=fake))
    return client, fake


def test_claude_request_uses_structured_output_and_fallbacks(monkeypatch):
    client, fake = _claude(monkeypatch)
    resp = client.complete("sys", MSGS, schema=SCHEMA)
    assert extract_json(resp.text) == {"ok": True} and resp.output_tokens == 7
    kw = fake.kwargs
    assert kw["model"] == "claude-opus-5-5" and kw["system"] == "sys"
    assert kw["output_config"] == {"effort": "high",
                                   "format": {"type": "json_schema", "schema": SCHEMA}}
    assert kw["fallbacks"] == "default" and kw["betas"] == ["server-side-fallback-2026-07-01"]


@pytest.mark.parametrize("stop_reason,match", [("refusal", "declined"), ("max_tokens", "truncated")])
def test_claude_unusable_replies_raise(monkeypatch, stop_reason, match):
    client, _ = _claude(monkeypatch, stop_reason=stop_reason)
    with pytest.raises(LLMError, match=match):
        client.complete("sys", MSGS)
