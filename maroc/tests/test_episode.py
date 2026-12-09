import pytest

from maroc.agents.base import Decision, DecisionPoint
from maroc.eval.episode import run_episode
from maroc.eval.replay import timeline
from maroc.trace import load


@pytest.mark.parametrize("task", ["handover", "relay"])
def test_rule_baseline_succeeds_and_trace_replays(task, tmp_path):
    result = run_episode(task, seed=0, out_dir=tmp_path)
    assert result["success"], result
    assert set(result["node_state"].values()) == {"DONE"}

    meta, events, frames, saved = load(tmp_path)
    assert meta["task"] == task and saved["status"] == "success"
    assert frames["qpos"].shape[0] == frames["t"].shape[0] > 100
    kinds = {e["type"] for e in events}
    assert {"decision", "skill_start", "skill_end", "node_end", "episode_end"} <= kinds
    decision = next(e for e in events if e["type"] == "decision")
    assert decision["candidates"] and decision["state_text"]
    assert timeline(events)


def test_air_handover_runs_the_full_handshake():
    from maroc.agents.rule import RulePolicy
    from maroc.coord.executor import Coordinator
    from maroc.eval.tasks import TASKS
    from maroc.sim.scene import build_scene
    from maroc.trace import Trace

    spec = TASKS["handover"]
    scene = build_scene(spec.layout(1))
    trace = Trace()
    coord = Coordinator(scene, spec.template(scene), RulePolicy(), trace)
    assert coord.run().success
    phases = [e["phase"] for e in trace.of_type("handover")]
    assert phases == ["GIVER_STABLE", "TAKER_GRASPED", "GIVER_RELEASED", "DONE"]
    leases = [(e["action"], e["zones"]) for e in trace.of_type("lease")]
    assert leases == [("acquire", ["H"]), ("release", ["H"])]


class EscalatingPolicy:
    name = "always-escalate"

    def decide(self, dp: DecisionPoint) -> Decision:
        return Decision(choice="escalate", escalate=True, source=self.name)


def test_escalation_stops_the_episode():
    result = run_episode("handover", seed=0, policy=EscalatingPolicy())
    assert result["status"] == "escalated"
    assert result["node_state"]["n1"] == "FAILED"


def test_episodes_report_whether_the_plan_used_the_requested_method():
    """Success only judges the end state; the transfer method the instruction
    asks for (air handover, or relay through H on the table) is reported."""
    from maroc.eval.run import summarise

    rows = [run_episode("relay", 0, planner="template"), run_episode("relay", 0, planner="oracle"),
            run_episode("handover", 0, planner="template")]
    rows[2] = {**rows[2], "follows_method": False}   # as if it had relayed instead
    assert [(r["method"], r["follows_method"]) for r in rows[:2]] == [("table", True)] * 2
    assert all(r["success"] for r in rows)
    s = summarise(rows)
    assert s["methods"] == {"air": 1, "table": 2} and s["follows_method"] == 2
    assert s["successes_as_instructed"] == 2
    free = run_episode("distractor", 0, planner="oracle")
    assert free["method"] == "air" and free["follows_method"] is None
    assert "follows_method" not in summarise([free])


def test_counterfactual_labels_replay_the_base_run_and_branch_each_option():
    """glare, a seed with strong glare: the look rule looks twice before
    grasping. Replaying the base choices reproduces the base run, and each
    other option at each decision point gets its own outcome."""
    from maroc.agents.rule import RulePolicy
    from maroc.eval.counterfactual import Replay, label_seed
    from maroc.eval.tasks import glare_views

    seed = next(s for s in range(100) if "glare" in glare_views(s)["red_bar"].why)
    records = label_seed("glare", seed, "template", lambda: RulePolicy(look_mm=5))
    decisions, summary = records[:-1], records[-1]
    assert summary["kind"] == "seed" and summary["base"]["success"]
    assert [d["base_choice"] for d in decisions[:3]] == ["look_again", "look_again", "grasp_n"]
    first = decisions[0]
    assert "under strong glare" in first["instructions"]
    by_id = {o["id"]: o for o in first["options"]}
    assert by_id["look_again"]["base"] and by_id["escalate"]["success"] is False
    assert set(first["request"]["questions"]["act"]["criteria"]) == set(by_id)
    # Replaying every base choice reproduces the base outcome exactly.
    replay = Replay([d["base_choice"] for d in decisions], RulePolicy(look_mm=5))
    again = run_episode("glare", seed, planner="template", policy=replay)
    assert (again["success"], again["sim_time"]) == (summary["base"]["success"],
                                                     summary["base"]["sim_time"])


def test_a_decider_can_be_scored_offline_against_labels(stub_server):
    """maroc-score rebuilds each labelled decision point and asks the
    decider with its real decide(): the base decider reproduces its own
    choices, and a System One decider gets a gate summary."""
    from maroc.agents.rule import RulePolicy
    from maroc.agents.systemone import SystemOneClient, SystemOnePolicy
    from maroc.eval.counterfactual import label_seed
    from maroc.eval.score import score, summary
    from maroc.eval.tasks import glare_views

    seed = next(s for s in range(100) if "glare" in glare_views(s)["red_bar"].why)
    records = label_seed("glare", seed, "template", lambda: RulePolicy(look_mm=5))
    rows = score(records, RulePolicy(look_mm=5))
    assert [r["choice"] for r in rows] == [r["base"] for r in rows]
    s = summary(rows)
    assert s["choice_succeeds"] == s["base_choice_succeeds"] and "gate" not in s

    def kev(path, body):   # always the first action, with probability 0.7
        q = next(iter(body["questions"]))
        if body["questions"][q]["type"] == "noul":
            return 200, {"answers": {q: {"type": "noul", "noul": 0.9}}}
        ids = list(body["questions"][q]["criteria"])
        probs = {k: (0.7 if i == 0 else 0.3 / max(len(ids) - 1, 1)) for i, k in enumerate(ids)}
        return 200, {"answers": {q: {"type": "choice", "probabilities": probs}}}

    rows = score(records, SystemOnePolicy(SystemOneClient(stub_server(kev).url)))
    s = summary(rows)
    assert s["gate"]["0.8"]["left_to_decider"] == sum(r["p"] >= 0.8 for r in rows) > 0
    assert s["gate"]["0"]["left_to_decider"] == len(rows)


def test_labels_become_kev_training_records_in_the_policy_request_shape():
    """The request is what SystemOnePolicy sends (no escalate option; a
    yes/no question with one action left), the label the fastest option
    that succeeds."""
    from maroc.agents.rule import RulePolicy
    from maroc.eval.counterfactual import label_seed
    from maroc.eval.kevdata import training_record
    from maroc.eval.tasks import glare_views

    seed = next(s for s in range(100) if "glare" in glare_views(s)["red_bar"].why)
    records = [r for r in label_seed("glare", seed, "template", lambda: RulePolicy(look_mm=5))
               if r["kind"] == "decision"]
    out = [training_record(r) for r in records]
    for rec, tr in zip(records, out):
        q = tr["questions"][rec["question"]]
        if q["type"] == "choice":
            assert "escalate" not in q["criteria"] and q["label"] in q["criteria"]
            best = min((o for o in rec["options"] if o["success"] and o["id"] != "escalate"),
                       key=lambda o: o["sim_time"])
            assert q["label"] == best["id"]
            # A tolerance keeps the first-listed option that is nearly as fast.
            soonest = best["sim_time"]
            listed = [o for o in rec["options"] if o["success"] and o["id"] != "escalate"]
            first = next(o["id"] for o in listed if o["sim_time"] <= soonest + 2.0)
            assert training_record(rec, 2.0)["questions"][rec["question"]]["label"] == first
        else:
            assert q["type"] == "noul" and isinstance(q["label"], bool)
            assert "The only option left is" in q["instructions"]


def test_temperature_fit_sharpens_underconfident_probabilities(stub_server):
    """A server that is right 9 times in 10 but gives the right option only
    0.6: the fitted temperature is below 1 (sharper) and lowers the NLL."""
    from maroc.agents.systemone import SystemOneClient
    from maroc.eval.kevdata import fit_temperature

    records = [{"state": f"s{i}", "questions": {"act": {
        "type": "choice", "instructions": "pick", "criteria": {"a": "A", "b": "B"},
        "label": "a" if i < 9 else "b"}}} for i in range(10)]

    def kev(path, body):
        return 200, {"answers": {"act": {"type": "choice", "probabilities": {"a": 0.6, "b": 0.4}}}}

    fit = fit_temperature(records, SystemOneClient(stub_server(kev).url))
    assert fit["temperature"] < 1 and fit["nll_fitted"] < fit["nll_at_1"]
    assert fit["accuracy"] == 0.9


def test_the_threshold_keeps_the_error_bound_within_the_budget():
    from maroc.eval.kevdata import choose_threshold, upper_bound

    assert 0.0 < upper_bound(0, 100) < 0.031 and upper_bound(5, 100) > 0.05
    # Confident and right, then a band of mistakes below 0.7.
    scored = [(0.95, True)] * 150 + [(0.8, True)] * 100 + [(0.6, False)] * 30 + [(0.6, True)] * 30
    out = choose_threshold(scored, alpha=0.05)
    assert out["threshold"] == 0.61 and out["automated"] == 250 and out["errors"] == 0
    assert choose_threshold([(0.9, False)] * 10, alpha=0.05)["threshold"] is None


def test_gif_captions_tell_what_happens_from_the_events(tmp_path):
    """Captions come from the trace: who picks, looks again, turns the bar,
    which end the physics says is held, the handover and the end; the line
    below says what is special about the task."""
    from maroc.agents.base import Decision
    from maroc.agents.rule import RulePolicy
    from maroc.eval.replay import _mark, context_line, narrate
    from maroc.eval.tasks import TASKS
    from maroc.trace import load

    class TurnWhenOffered:
        name = "turn-when-offered"

        def decide(self, dp):
            turn = next((c for c in dp.candidates if c.id.startswith("turn_then_") and c.feasible),
                        None)
            return Decision(turn.id, source=self.name) if turn else RulePolicy().decide(dp)

    run_episode("tape", 0, planner="template", policy=TurnWhenOffered(), out_dir=tmp_path)
    meta, events, _, result = load(tmp_path)
    captions = [c for _, c in narrate(events, result["status"])]
    # The step starts and the arm decides at once: the decision is what shows.
    assert captions[0] == "A 先把长条在原地调个头，再握缠胶带的一端"
    assert "A 握住了缠胶带的一端" in captions
    assert "A 在 H 区上方把长条递给 B" in captions and "B 把长条放到盘子上" in captions
    assert captions[-1] == "完成：长条在盘子上，两臂回到原位"
    assert context_line(meta).endswith(meta["note"]["text"])
    assert _mark(meta) == ("red_bar", TASKS["tape"].note(0).mark.end)

    glare = {"task": "glare", "seed": next(s for s in range(50) if "glare" in
                                         TASKS["glare"].views(s)["red_bar"].why)}
    assert context_line(glare).startswith("视野：强反光") and _mark(glare) is None
    assert context_line({"task": "blocked", "seed": 0}).startswith("H 区桌面被")
