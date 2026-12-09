import json

from maroc.eval.compare import differences, load_rows, report, sign_test, strict, wilson


def _row(task, seed, success=True, **kw):
    return {"task": task, "seed": seed, "success": success, "status": "success" if success
            else "planning_failed", "llm_calls": 1, "planning_wall_s": 2.0, **kw}


def test_strict_success_needs_the_asked_for_method_and_end():
    assert strict(_row("blocked", 0, follows_method=None))
    assert not strict(_row("relay", 0, follows_method=False))
    assert not strict(_row("tape", 0, follows_note=False))
    assert not strict(_row("relay", 0, success=False, follows_method=True))


def test_runs_load_from_episode_dirs_and_summary_files_alike(tmp_path):
    rows = [_row("relay", 0, method="table", follows_method=True),
            _row("relay", 1, method="air", follows_method=False)]
    for r in rows:
        d = tmp_path / "run" / r["task"] / f"seed_{r['seed']:03d}"
        d.mkdir(parents=True)
        (d / "result.json").write_text(json.dumps(r))
    (tmp_path / "sums").mkdir()
    (tmp_path / "sums" / "relay.json").write_text(json.dumps({"summary": {}, "episodes": rows}))
    assert load_rows(tmp_path / "run") == load_rows(tmp_path / "sums")


def test_differences_are_paired_by_episode(tmp_path):
    ref = {("relay", 0): _row("relay", 0, follows_method=False),
           ("relay", 1): _row("relay", 1), ("blocked", 2): _row("blocked", 2, success=False)}
    new = {("relay", 0): _row("relay", 0, follows_method=True),
           ("relay", 1): _row("relay", 1), ("blocked", 2): _row("blocked", 2)}
    lines, wins, losses, shared = differences(ref, new)
    assert (wins, losses, shared) == (2, 0, 3) and len(lines) == 2
    assert sign_test(2, 0) == 0.5 and sign_test(0, 0) == 1.0
    assert abs(sign_test(8, 1) - 0.0390625) < 1e-12
    for name, rows in (("a", ref), ("b", new)):
        (tmp_path / f"{name}.json").write_text(json.dumps({"episodes": list(rows.values())}))
    text = report([str(tmp_path / "a.json"), str(tmp_path / "b.json")], ["A", "B"])
    assert "**1/3**" in text and "**3/3**" in text and "2 better, 0 worse" in text


def test_reviewcheck_labels_recorded_and_oracle_plans_and_reuses_reviews(tmp_path, monkeypatch):
    from maroc.coord.taskgraph import TaskGraph
    from maroc.eval import reviewcheck
    from maroc.eval.tasks import TASKS
    from maroc.llm.scripted import ScriptedClient
    from maroc.orchestrator.plan import graph_to_plan
    from maroc.sim.scene import config_to_dict

    plans = reviewcheck.oracle_plans([0])
    labels = {(p["task"], p["method"]): p["label"] for p in plans}
    assert labels == {("handover", "air"): True, ("handover", "table"): False,
                      ("relay", "air"): False, ("relay", "table"): True,
                      ("relay3", "air"): True, ("relay3", "table"): True,
                      ("stack3", "direct"): True}
    assert plans[0]["cell"]["arms"] == ["A", "B"] and plans[0]["cell"]["start"] == {"red_bar": None}

    # A recorded episode: the checks passed an air relay, which the reviewer
    # turned down, then a table relay, which it let through.
    by_method = {p["method"]: p for p in plans if p["task"] == "relay"}
    d = tmp_path / "run" / "relay" / "seed_003"
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({
        "task": "relay", "seed": 3, "instruction": TASKS["relay"].instruction,
        "graph": by_method["table"]["graph"], "layout": config_to_dict(TASKS["relay"].layout(3))}))
    events = []
    for attempt, (method, follows) in enumerate((("air", False), ("table", True))):
        reply = json.dumps(graph_to_plan(TaskGraph.from_dict(by_method[method]["graph"])))
        events += [{"type": "llm_call", "purpose": "plan", "attempt": attempt, "ok": True,
                    "reply": reply},
                   {"type": "llm_call", "purpose": "review", "attempt": attempt, "ok": True,
                    "reply": "{}"},
                   {"type": "plan_review", "purpose": "plan", "attempt": attempt,
                    "follows": follows}]
    (d / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events))
    recorded = reviewcheck.recorded_plans([str(tmp_path / "run")])
    assert [(r["method"], r["label"], r["logged_verdict"]) for r in recorded] == [
        ("air", False, False), ("table", True, True)]

    asked = {"goal": [{"object": "red_bar", "on": "plate"}], "arms": [], "transfers": [
        {"words": "放到 H 区的桌面上", "object": "red_bar", "how": "on the table", "zone": "H"}]}
    client = ScriptedClient([asked])
    monkeypatch.setattr(reviewcheck, "planner_client", lambda args: client)
    out = tmp_path / "reviews.jsonl"
    reviewcheck.main([str(tmp_path / "run"), "--out", str(out), "--llm-model", "x"])
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["verdict"] for r in rows] == [False, True] and len(client.calls) == 1
    reviewcheck.main([str(tmp_path / "run"), "--out", str(out), "--llm-model", "x"])
    assert len(out.read_text().splitlines()) == 2   # already reviewed: nothing asked again


def test_the_paraphrase_plans_do_what_their_names_say():
    from maroc.eval.paraphrases import PARAPHRASES, PLANS, steps_graph
    from maroc.eval.reviewcheck import paraphrase_plans
    from maroc.eval.tasks import transfer_method
    from maroc.orchestrator.review import plan_facts

    def graph(cell, name):
        return steps_graph(*PLANS[cell][name])

    assert [transfer_method(graph("pair", m), {"H"}) for m in ("air", "table", "short")] == [
        "air", "table", "table"]
    mixed = plan_facts(graph("row", "mixed"), {"H1", "H2"})
    assert [(p.giver, p.taker, p.how) for p in mixed.passes] == [
        ("A", "B", "in the air"), ("B", "C", "on the table")]
    assert plan_facts(graph("row", "short"), {"H1", "H2"}).end["red_bar"][:2] == ("in", "H2")
    swapped = plan_facts(graph("tower", "swapped"), {"S"}).end
    assert swapped["mid_block"][:2] == ("on", "small_block")
    assert all(set(verdicts) == set(PLANS[cell]) for cell, _, _, verdicts in PARAPHRASES)
    rows = paraphrase_plans()
    assert len(rows) == sum(len(v) for *_, v in PARAPHRASES) == 79
    assert sum(r["label"] for r in rows) == 33
    assert rows[0]["cell"]["start"] == {"red_bar": None}


def test_the_tower_orders_are_judged_on_all_six_orders():
    from maroc.coord.taskgraph import TaskGraph
    from maroc.eval.paraphrases import ORDER_PARAPHRASES, ORDER_PLANS
    from maroc.eval.reviewcheck import _cell, order_plans
    from maroc.llm.scripted import ScriptedClient
    from maroc.orchestrator.review import Reviewer

    rows = order_plans()
    assert len(rows) == 14 * 7 and sum(r["label"] for r in rows) == 26
    assert not any(r["label"] for r in rows if r["plan"] == "short")
    assert all(follow and follow <= set(ORDER_PLANS) for _, _, follow in ORDER_PARAPHRASES)
    # The plan names are the orders from the bottom up.
    graph = TaskGraph.from_dict(next(r["graph"] for r in rows if r["plan"] == "mid-big-small"))
    assert [n.args["target"] for n in graph.nodes if n.skill == "place"] == [
        "pad", "mid_block", "big_block"]
    # Written down as the instruction gives it, the order picks out its plan.
    i, (_, text, follow) = 2, ORDER_PARAPHRASES[2]
    assert follow == {"mid-big-small"}
    asked = {"goal": [], "arms": [], "transfers": [], "towers": [
        {"words": "底层是绿色中积木，中间是橙色大积木，顶层是紫色小积木", "on": "pad",
         "bottom_to_top": ["mid_block", "big_block", "small_block"]}]}
    reviewer = Reviewer(ScriptedClient([asked]))
    mine = [r for r in rows if r["seed"] == i]
    got = {r["plan"]: reviewer.review(text, TaskGraph.from_dict(r["graph"]),
                                      _cell(r["cell"])).follows for r in mine}
    assert {p for p, ok in got.items() if ok} == follow


def test_the_ablation_table_pairs_each_row_with_the_one_before(tmp_path):
    from maroc.eval.ablation import load, tables

    oracle = {("stack3", s): {"success": True, "sim_time": 20.0} for s in (0, 1, 2)}
    l0 = {("stack3", 0): _row("stack3", 0, success=False, sim_time=0.0),
          ("stack3", 1): _row("stack3", 1, sim_time=40.0, planning_s=10.0, total_s=50.0),
          # asked the cache for a replan it did not have: left out of the pairing
          ("stack3", 2): _row("stack3", 2, success=False, sim_time=0.0, _missed=True)}
    l1 = {("stack3", 0): _row("stack3", 0, sim_time=25.0, planning_s=30.0, total_s=55.0),
          ("stack3", 1): _row("stack3", 1, sim_time=20.0, planning_s=12.0, total_s=32.0),
          ("stack3", 2): _row("stack3", 2, success=False, sim_time=0.0)}
    text = tables({"L0": l0, "L1": l1}, oracle)
    assert "| L0 | 1/3 [6, 79] | 0 | 0.17 | 10 / 10 | 50 / 50 | 1.0 | 0 | 1 |" in text
    assert "| L1 | 2/3 [21, 94] | 0 | 0.60 | 12 / 30 | 32 / 55 |" in text
    assert "L0 -> L1: 2 episodes, 1 better, 0 worse" in text
    # From a run directory, a miss is read from the trace.
    ep = tmp_path / "run" / "stack3" / "seed_002"
    ep.mkdir(parents=True)
    (ep / "result.json").write_text(json.dumps(_row("stack3", 2, success=False)))
    (ep / "events.jsonl").write_text(json.dumps(
        {"type": "replan_failed", "reason": "LLM call failed: no reply in the cache x"}) + "\n")
    assert load(str(tmp_path / "run"))[("stack3", 2)]["_missed"] is True


def test_each_plan_kind_of_the_paraphrase_cells_is_what_transfer_kind_says():
    from maroc.eval.paraphrases import KIND_OF_PLAN, PLANS, steps_graph
    from maroc.eval.tasks import transfer_kind

    zones = {"pair": {"H"}, "row": {"H1", "H2"}, "tower": {"S"}}
    for cell, plans in PLANS.items():
        for name, steps in plans.items():
            if name in KIND_OF_PLAN:
                assert transfer_kind(steps_graph(*steps), zones[cell]) == KIND_OF_PLAN[name]


def test_a_paraphrase_runs_as_its_own_task_and_is_held_to_its_transfers(tmp_path):
    from maroc.eval.episode import run_episode
    from maroc.eval.paraphrases import variants
    from maroc.llm.scripted import ScriptedClient
    from tests.test_orchestrator import HANDOVER

    tag, _, text, allowed = next(v for v in variants("handover") if v[3] == {"table"})
    client = ScriptedClient([HANDOVER])
    r = run_episode("handover", 0, planner="llm", llm=client, out_dir=tmp_path,
                    dry_run=False, instruction=text, name=f"handover@{tag}", allowed=allowed)
    assert text in client.calls[0]["messages"][0]["content"]
    assert r["task"] == f"handover@{tag}" and r["success"]
    assert (r["transfers"], r["follows_method"], strict(r)) == ("air", False, False)
    assert json.loads((tmp_path / "meta.json").read_text())["instruction"] == text


def test_an_ablation_row_is_written_with_its_redone_episodes_in_place(tmp_path):
    from maroc.eval.ablation import load, tables, write

    rows = {("stack3", 0): _row("stack3", 0, sim_time=20.0),
            ("stack3", 1): _row("stack3", 1, success=False, sim_time=0.0, _missed=True)}
    redone = {("stack3", 1): _row("stack3", 1, sim_time=25.0)}
    write(tmp_path, {"L0": {**rows, **redone}, "L1": rows}, {"L0": "a+b", "L1": "a"})
    back = load(str(tmp_path / "L0.json"))
    assert [r["success"] for _, r in sorted(back.items())] == [True, True]
    l1 = json.loads((tmp_path / "L1.json").read_text())
    assert l1["summary"]["missed_cache"] == 1 and l1["summary"]["sources"] == ["a"]
    assert l1["episodes"][1]["missed_cache"] is True and "_missed" not in l1["episodes"][1]
    line = next(x for x in tables({"L1": load(str(tmp_path / "L1.json"))}, {}).splitlines()
                if x.startswith("| L1"))
    assert line.startswith("| L1 | 1/2 [9, 91] | 0 |") and line.endswith("| 1 |")   # one missed


def test_the_wilson_interval_of_43_of_50():
    lo, hi = wilson(43, 50)
    assert round(lo, 3) == 0.738 and round(hi, 3) == 0.930
    assert wilson(0, 50)[0] == 0.0 and wilson(50, 50)[1] == 1.0


def test_the_paraphrase_report_pairs_each_episode_with_the_own_instruction(tmp_path):
    from maroc.eval.paraphrases import report

    def put(run, name, seed, row):
        d = tmp_path / run / name / f"seed_{seed:03d}"
        d.mkdir(parents=True)
        (d / "result.json").write_text(json.dumps({"task": name, "seed": seed, **row}))

    put("para", "handover@p00", 100, {"success": True, "status": "success",
                                      "transfers": "air", "follows_method": True})
    put("para", "handover@p01", 100, {"success": True, "status": "success",
                                      "transfers": "air", "follows_method": False})
    put("orig", "handover", 100, {"success": True, "status": "success", "transfers": "air",
                                  "follows_method": True})
    text = report([str(tmp_path / "para")], [str(tmp_path / "orig")])
    assert "| p00 | handover | zh | air | 1/1 | air |" in text
    assert "| p01 | handover | zh | table | 0/1 | air |" in text
    assert "| handover method named | 1/2 |" in text and "| handover own instruction | 1/1 |" in text
    assert "0 better, 1 worse" in text
