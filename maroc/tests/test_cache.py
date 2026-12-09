import json

import pytest

from maroc.eval.episode import run_episode
from maroc.eval.run import summarise
from maroc.llm import LLMError, LLMResponse, LLMTruncated
from maroc.llm.cache import CachedClient, ReplyCache
from tests.test_orchestrator import HANDOVER

MSGS = [{"role": "user", "content": "hi"}]


class Fake:
    """Numbers its replies, so a reply from the server and one from the file
    can be told apart; 'long' is cut off, 'down' fails."""
    provider, model = "fake", "m"

    def __init__(self, think: bool = False, reply: str | None = None):
        self.think = think
        self.reply = reply
        self.calls = 0

    def complete(self, system, messages, *, schema=None, max_tokens=8000, temperature=None,
                 seed=None):
        self.calls += 1
        content = messages[-1]["content"]
        if content == "long":
            raise LLMTruncated("reply truncated at max_tokens", 100, 9.0)
        if content == "down":
            raise LLMError("cannot reach the server")
        return LLMResponse(self.reply or f"reply {self.calls}", "m", input_tokens=5,
                           output_tokens=7, latency_s=12.5, thinking="t")


def test_a_request_asked_before_is_answered_from_the_file(tmp_path):
    fake = Fake()
    client = CachedClient(fake, tmp_path / "replies.sqlite")
    first = client.complete("sys", MSGS, max_tokens=100)
    again = client.complete("sys", MSGS, max_tokens=100)
    assert fake.calls == 1 and (client.hits, client.misses) == (1, 1)
    assert not first.cached and again.cached
    assert (again.text, again.input_tokens, again.output_tokens, again.latency_s,
            again.thinking) == ("reply 1", 5, 7, 12.5, "t")
    # The file outlives the client.
    later = CachedClient(Fake(), tmp_path / "replies.sqlite")
    assert later.complete("sys", MSGS, max_tokens=100).text == "reply 1"
    assert later.inner.calls == 0


@pytest.mark.parametrize("change", [
    {"system": "other"}, {"messages": [{"role": "user", "content": "hello"}]},
    {"schema": {"type": "object"}}, {"max_tokens": 200}, {"temperature": 0.7},
    {"seed": 3}])
def test_anything_that_can_change_the_reply_asks_again(tmp_path, change):
    fake = Fake()
    client = CachedClient(fake, tmp_path / "replies.sqlite")
    base = {"system": "sys", "messages": MSGS, "schema": None, "max_tokens": 100,
            "temperature": None, "seed": None}
    client.complete(base["system"], base["messages"], **{k: v for k, v in base.items()
                                                         if k not in ("system", "messages")})
    req = {**base, **change}
    resp = client.complete(req.pop("system"), req.pop("messages"), **req)
    assert fake.calls == 2 and not resp.cached


def test_settings_and_model_are_part_of_the_key(tmp_path):
    path = tmp_path / "replies.sqlite"
    CachedClient(Fake(think=False), path).complete("sys", MSGS)
    on = CachedClient(Fake(think=True), path)
    assert not on.complete("sys", MSGS).cached
    assert on.think is True and on.provider == "fake" and on.model == "m"


def test_cut_off_replies_are_kept_and_failed_calls_are_not(tmp_path):
    fake = Fake()
    client = CachedClient(fake, tmp_path / "replies.sqlite")
    for _ in range(2):
        with pytest.raises(LLMTruncated) as cut:
            client.complete("sys", [{"role": "user", "content": "long"}])
    assert fake.calls == 1 and cut.value.cached
    assert (cut.value.output_tokens, cut.value.latency_s) == (100, 9.0)
    for _ in range(2):
        with pytest.raises(LLMError, match="cannot reach"):
            client.complete("sys", [{"role": "user", "content": "down"}])
    assert fake.calls == 3 and len(client.cache) == 1


def test_the_cache_alone_never_calls_the_server(tmp_path):
    path = tmp_path / "replies.sqlite"
    CachedClient(Fake(), path).complete("sys", MSGS)
    fake = Fake()
    only = CachedClient(fake, path, only=True)
    assert only.complete("sys", MSGS).cached
    with pytest.raises(LLMError, match="no reply in the cache"):
        only.complete("sys", [{"role": "user", "content": "new"}])
    assert fake.calls == 0


def test_a_kept_reply_is_never_replaced(tmp_path):
    cache = ReplyCache(tmp_path / "replies.sqlite")
    assert cache.put("k", {"text": "a"}, {}) is True
    assert cache.put("k", {"text": "b"}, {}, source="trace:x") is False
    assert cache.get("k") == {"text": "a"} and cache.counts() == {"call": 1}


def test_an_episode_from_the_cache_reports_the_planning_time_of_the_call(tmp_path):
    """The second run asks nothing: same plan, same execution, and planning
    time counts the 12.5 s the call took when it was made."""
    path = tmp_path / "replies.sqlite"
    runs = []
    for _ in range(2):
        fake = Fake(reply=json.dumps(HANDOVER))
        runs.append((fake, run_episode("handover", 0, planner="llm",
                                       llm=CachedClient(fake, path), dry_run=False)))
    (f1, r1), (f2, r2) = runs
    assert (f1.calls, f2.calls) == (1, 0)
    assert (r1["llm_cache_hits"], r2["llm_cache_hits"]) == (0, 1)
    assert r1["success"] and (r1["status"], r1["sim_time"]) == (r2["status"], r2["sim_time"])
    assert r1["llm_latency_s"] == r2["llm_latency_s"] == 12.5
    assert r1["planning_s"] < 12.5 <= r2["planning_s"]
    assert r2["total_s"] == pytest.approx(r2["planning_s"] + r2["sim_time"], abs=0.02)
    s = summarise([r1, r2])
    assert s["llm_cache_hits"] == 1 and s["p95_planning_s"] == r2["planning_s"]
    assert s["p50_total_s_success"] == r1["total_s"]


def test_the_planner_calls_are_rebuilt_from_a_trace(tmp_path):
    """What maroc-cache import rebuilds from a trace is what the planner
    sent: every call of a run with a format error, a cut-off draft, repairs
    and fresh drafts has the key of a reply the run kept."""
    from maroc.eval.cachetool import planner_calls, reply_of
    from maroc.llm.cache import request_key
    from maroc.llm.scripted import ScriptedClient
    from maroc.orchestrator.plan import PLAN_SCHEMA
    from maroc.orchestrator.planner import LLMPlanner
    from maroc.orchestrator.prompt import SYSTEM_PROMPT
    from maroc.trace import Trace
    from tests.test_orchestrator import plan, step, world_for

    bad = plan(step("s1", arm="B", skill="pick", obj="red_bar"),
               step("s2", arm="B", skill="place", obj="red_bar", target="plate", after=["s1"]))
    cut = LLMTruncated("reply truncated at max_tokens", 100, 5.0)
    script = ["not a plan", cut, bad, bad, cut, HANDOVER]
    client = CachedClient(ScriptedClient(script), tmp_path / "replies.sqlite")
    trace = Trace()
    LLMPlanner(client, dry_run=False, trace=trace, samples=4, max_tokens=900).plan(
        "put it on the plate", world_for("handover"))
    # Traces before this kept no sampling for cut-off calls: it follows from
    # the request and the run's settings.
    for e in trace.events:
        if e.get("truncated"):
            e.pop("sampling_temperature", None), e.pop("sampling_seed", None)
    calls = planner_calls(trace.events, sample_temperature=0.7)
    assert [(e["attempt"], e.get("sample")) for _, _, e in calls] == \
        [(0, None), (1, None), (2, None), (3, None), (4, 1), (5, 2)]
    assert [len(m) for m, _, _ in calls] == [1, 3, 4, 6, 1, 1]
    for messages, sampling, e in calls:
        key = request_key(client.identity, SYSTEM_PROMPT, messages, PLAN_SCHEMA, 900,
                          sampling.get("temperature"), sampling.get("seed"))
        kept = client.cache.get(key)
        assert kept is not None, e["attempt"]
        assert kept.get("text") == reply_of(e).get("text")
        assert kept.get("truncated") == reply_of(e).get("truncated")


def test_a_cell_s_own_prompt_and_schema_key_the_imported_calls(tmp_path, monkeypatch):
    """A cell with a baseplate (holes, rails, a cell's own skills: l3-v13 on)
    has its own system prompt and plan schema: maroc-cache import keys each
    call with those of the episode's cell, as the planner sent it."""
    import maroc.eval.cachetool as ct
    from maroc.eval.tasks import TASKS
    from maroc.llm.scripted import ScriptedClient
    from maroc.orchestrator.checks import World
    from maroc.orchestrator.plan import PLAN_SCHEMA, plan_schema
    from maroc.orchestrator.planner import LLMPlanner, PlanningFailed
    from maroc.orchestrator.prompt import SYSTEM_PROMPT, system_prompt
    from maroc.perception.predicates import PredicateEngine
    from maroc.sim.reach import reach_maps_for_scene
    from maroc.sim.scene import build_scene
    from maroc.trace import Trace

    scene = build_scene(TASKS["lego_bridge"].layout(100))
    reach = reach_maps_for_scene(scene)
    world = World(scene, PredicateEngine(scene, reach), reach)
    assert system_prompt(world) != SYSTEM_PROMPT and plan_schema(scene) != PLAN_SCHEMA
    run = tmp_path / "run"
    trace = Trace(run / "lego_bridge" / "seed_100",
                  meta={"task": "lego_bridge", "seed": 100, "instruction": "build the bridge"})
    client = CachedClient(ScriptedClient(["not a plan", "still not a plan"]),
                          tmp_path / "asked.sqlite")
    with pytest.raises(PlanningFailed):
        LLMPlanner(client, dry_run=False, trace=trace, max_repairs=1).plan("build", world)
    trace.save({})
    (run / "lego_bridge" / "summary.json").write_text(json.dumps({"summary": {
        "code_version": "0000000", "planner": "llm", "llm": "scripted:scripted",
        "llm_settings": {}}}))

    def probe(sha, reviews, cells=()):
        # What the probe reads at a commit with l3-v13's wording.
        return {"system": SYSTEM_PROMPT, "schema": PLAN_SCHEMA, "reviews": [],
                "cells": [{"task": t, "seed": s, "system": system_prompt(world),
                           "schema": plan_schema(scene)} for t, s in cells]}

    monkeypatch.setattr(ct, "probe", probe)
    monkeypatch.setattr(ct, "make_client", lambda provider, model, **kw: ScriptedClient([]))
    imported = ReplyCache(tmp_path / "imported.sqlite")
    out = ct.import_runs(imported, [run])
    assert out["imported plan"] == 2 and not out.get("conflicts")
    asked = {k for (k,) in client.cache._db.execute("SELECT key FROM replies")}
    assert asked == {k for (k,) in imported._db.execute("SELECT key FROM replies")}


def test_the_probe_words_each_cell_s_prompts_as_the_planner_and_reviewer_do():
    """What the import's probe reads at a commit (here, the code checked
    out) is what the planner and the reviewer send in that cell: the system
    prompt, the plan schema, the review's system prompt and request."""
    import subprocess
    import sys

    from maroc.assets import REPO_ROOT
    from maroc.eval.cachetool import _PROBE
    from maroc.eval.tasks import TASKS
    from maroc.orchestrator.checks import World
    from maroc.orchestrator.plan import plan_schema
    from maroc.orchestrator.prompt import system_prompt
    from maroc.orchestrator.review import Cell, review_request, review_system
    from maroc.perception.predicates import PredicateEngine
    from maroc.sim.reach import reach_maps_for_scene
    from maroc.sim.scene import build_scene

    asked = {"reviews": [["lego_bridge", 100, "build the bridge"]], "cells": [["lego_bridge", 100]]}
    p = subprocess.run([sys.executable, "-c", _PROBE], cwd=REPO_ROOT, input=json.dumps(asked),
                       capture_output=True, text=True, check=True)
    out = json.loads(p.stdout.strip().splitlines()[-1])
    scene = build_scene(TASKS["lego_bridge"].layout(100))
    reach = reach_maps_for_scene(scene)
    world = World(scene, PredicateEngine(scene, reach), reach)
    cell = Cell.from_world(world)
    assert out["cells"][0]["system"] == system_prompt(world)
    assert out["cells"][0]["schema"] == json.loads(json.dumps(plan_schema(scene)))
    assert out["reviews"][0]["system"] == review_system(cell)
    assert out["reviews"][0]["text"] == review_request("build the bridge", cell)
    # A review asked a second time (review-v12) is keyed with its own request.
    assert out["reviews"][0]["text_again"] == review_request("build the bridge", cell, True)


def test_calls_after_a_set_aside_repair_are_rebuilt_from_a_trace(tmp_path, monkeypatch):
    """l3-v26 (off by default): after a repair set aside, the
    next call carries on from the furthest draft's conversation; maroc-cache
    import rebuilds it so, for the traces of runs made with it on."""
    import maroc.orchestrator.planner as P
    monkeypatch.setattr(P, "BACK_TO_FURTHEST", True)
    from maroc.eval.cachetool import planner_calls, reply_of
    from maroc.llm.cache import request_key
    from maroc.llm.scripted import ScriptedClient
    from maroc.orchestrator.plan import PLAN_SCHEMA
    from maroc.orchestrator.planner import LLMPlanner
    from maroc.orchestrator.prompt import SYSTEM_PROMPT
    from maroc.trace import Trace
    from tests.test_orchestrator import plan, step, world_for

    wrong_goal = plan(*HANDOVER["steps"], goal=["holding(B,red_bar)"])
    unknown_arm = plan(step("s1", arm="Z", skill="pick", obj="red_bar"))
    client = CachedClient(ScriptedClient([wrong_goal, unknown_arm, HANDOVER]),
                          tmp_path / "replies.sqlite")
    trace = Trace()
    LLMPlanner(client, dry_run=False, trace=trace, max_tokens=900).plan(
        "put it on the plate", world_for("handover"))
    assert trace.of_type("set_aside")
    calls = planner_calls(trace.events)
    assert [len(m) for m, _, _ in calls] == [1, 3, 3]
    for messages, sampling, e in calls:
        key = request_key(client.identity, SYSTEM_PROMPT, messages, PLAN_SCHEMA, 900, None, None)
        kept = client.cache.get(key)
        assert kept is not None and kept.get("text") == reply_of(e).get("text"), e["attempt"]
