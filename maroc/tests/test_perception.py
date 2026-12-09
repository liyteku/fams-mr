import math

import numpy as np

from maroc.agents.rule import RulePolicy
from maroc.eval.episode import run_episode
from maroc.eval.tasks import GLARE_VIEWS, TASKS, glare_views
from maroc.perception.estimate import Perception, View
from maroc.sim.scene import build_scene
from maroc.trace import load


def _bar(task="glare", seed=0):
    scene = build_scene(TASKS[task].layout(seed))
    return scene, scene.model.geom("red_bar").id


def test_without_a_view_the_estimate_is_the_true_pose():
    scene, g = _bar("handover")
    p, R = Perception().estimate(scene.data, g, "A", "red_bar", attempt=0, looks=1)
    assert np.array_equal(p, scene.data.geom_xpos[g])
    assert np.array_equal(R, scene.data.geom_xmat[g].reshape(3, 3))


def test_estimates_are_reproducible_and_closer_looks_halve_the_error():
    scene, g = _bar()
    view = View(0.02, math.radians(20), "under glare")
    a, b = Perception({"red_bar": view}, seed=7), Perception({"red_bar": view}, seed=7)
    assert [a.begin("A", "red_bar") for _ in range(2)] == [0, 1]
    first = a.estimate(scene.data, g, "A", "red_bar", attempt=0, looks=1)
    same = b.estimate(scene.data, g, "A", "red_bar", attempt=0, looks=1)
    other = a.estimate(scene.data, g, "A", "red_bar", attempt=1, looks=1)
    assert np.array_equal(first[0], same[0]) and not np.array_equal(first[0], other[0])
    assert a.uncertainty("red_bar", 1) == (0.02, math.radians(20))
    assert a.uncertainty("red_bar", 3) == (0.005, math.radians(5))
    # Over many attempts the error of a closer look is half as large.
    true = scene.data.geom_xpos[g][:2]
    err = [np.std([np.linalg.norm(a.estimate(scene.data, g, "A", "red_bar", k, n)[0][:2] - true)
                   for k in range(400)]) for n in (1, 2)]
    assert 0.4 < err[1] / err[0] < 0.6


def test_glare_seeds_cover_every_viewing_condition():
    seen = {glare_views(s)["red_bar"].why for s in range(50)}
    assert seen == {v.why for _, v in GLARE_VIEWS}


def _first_glare_seed(why: str) -> int:
    return next(s for s in range(100) if why in glare_views(s)["red_bar"].why)


def test_the_look_rule_looks_under_glare_and_not_in_a_clear_view(tmp_path):
    looks = {}
    for why in ("glare", "clear"):
        seed = _first_glare_seed(why)
        run_episode("glare", seed, planner="template", policy=RulePolicy(look_mm=5),
                    out_dir=tmp_path / why)
        _, events, _, _ = load(tmp_path / why)
        picks = [e for e in events if e["type"] == "decision" and e["node"] == "n1"
                 and e["question"] == "act"]
        assert "look_again" in {c["id"] for c in picks[0]["candidates"]}
        assert "its position is known to about ±" in picks[0]["instructions"]
        looks[why] = sum(e["choice"] == "look_again" for e in picks)
    assert looks == {"glare": 2, "clear": 0}   # 20 mm -> 10 -> 5 mm; 2 mm is already fine


def test_the_plain_rule_never_looks_and_tasks_without_noise_offer_no_look(tmp_path):
    run_episode("glare", _first_glare_seed("glare"), planner="template", out_dir=tmp_path / "g")
    run_episode("handover", 0, planner="template", out_dir=tmp_path / "h")
    for name, offered in (("g", True), ("h", False)):
        _, events, _, _ = load(tmp_path / name)
        picks = [e for e in events if e["type"] == "decision" and e["node"] == "n1"
                 and e["question"] == "act"]
        assert all(e["choice"] != "look_again" for e in picks)
        assert ("look_again" in {c["id"] for c in picks[0]["candidates"]}) is offered


def test_escalating_after_a_closer_look_fails_the_step_like_escalating_at_first():
    """An escalation is the decider's call wherever it comes: after a closer
    look it must not turn into a failure that the agent then retries."""
    from maroc.agents.base import Decision

    class LookThenEscalate:
        name = "look-then-escalate"

        def __init__(self):
            self.looked = False

        def decide(self, dp):
            if dp.question == "act" and dp.node == "n1":
                if not self.looked:
                    self.looked = True
                    return Decision("look_again", source=self.name)
                return Decision("escalate", source=self.name, escalate=True)
            return RulePolicy().decide(dp)

    r = run_episode("glare", _first_glare_seed("glare"), planner="template",
                    policy=LookThenEscalate())
    assert not r["success"] and r["retries"] == 0 and r["status"] == "escalated"


def test_tape_says_which_end_each_grasp_is_toward_and_judges_the_end_held(tmp_path):
    """The note reaches A's pick question, each handover grasp names the
    end it is toward, and the end the physics says A holds is that end."""
    from maroc.eval.tasks import tape_note

    for seed in range(4):
        r = run_episode("tape", seed, planner="template", out_dir=tmp_path / str(seed))
        meta, events, _, _ = load(tmp_path / str(seed))
        pick = next(e for e in events if e["type"] == "decision" and e["node"] == "n1")
        assert tape_note(seed).text in pick["instructions"]
        chosen = next(c for c in pick["candidates"] if c["id"] == pick["choice"])
        end = "taped" if chosen["description"].startswith("hold the taped end") else "bare"
        assert r["held_end"] == end and r["follows_note"] == (end == meta["note"]["want"])


def test_tasks_without_marks_or_notes_are_unchanged(tmp_path):
    r = run_episode("handover", 0, planner="template", out_dir=tmp_path)
    _, events, _, _ = load(tmp_path)
    pick = next(e for e in events if e["type"] == "decision" and e["node"] == "n1")
    assert "toward the" not in " ".join(c["description"] for c in pick["candidates"])
    assert "hold the" not in " ".join(c["description"] for c in pick["candidates"])
    assert "follows_note" not in r and "The planner adds" not in pick["instructions"]
    assert not any(c["id"].startswith("turn_then_") for c in pick["candidates"])


class _TurnWhenOffered:
    name = "turn-when-offered"

    def decide(self, dp):
        from maroc.agents.base import Decision

        turn = next((c for c in dp.candidates if c.id.startswith("turn_then_") and c.feasible),
                    None)
        return Decision(turn.id, source=self.name) if turn else RulePolicy().decide(dp)


def test_a_bar_whose_asked_for_end_cannot_be_grasped_is_turned_end_for_end(tmp_path):
    """On tape seeds 0 and 9 the grasp toward the end the note asks for is
    ruled out where the bar lies. Turning the bar first lets A hold that end:
    half a turn at once on seed 0, two quarter turns on seed 9, where the
    wrist roll cannot make half a turn. The end is judged after the turn, not
    at the centre grip that turns it, and the handover still succeeds."""
    for seed, how in ((0, "half a turn"), (9, "a quarter turn, twice")):
        r = run_episode("tape", seed, planner="template", policy=_TurnWhenOffered(),
                        out_dir=tmp_path / str(seed))
        meta, events, _, _ = load(tmp_path / str(seed))
        pick = next(e for e in events if e["type"] == "decision" and e["node"] == "n1")
        turns = [c for c in pick["candidates"] if c["id"].startswith("turn_then_")]
        assert len(turns) == 1 and turns[0]["feasible"] and how in turns[0]["description"]
        # The ruled-out direct grasp to that end is not listed next to the turn.
        assert turns[0]["id"].removeprefix("turn_then_") not in {c["id"] for c in pick["candidates"]}
        assert turns[0]["description"].startswith(f"hold the {meta['note']['want']} end: ")
        assert r["success"] and r["held_end"] == meta["note"]["want"] and r["follows_note"]
        grips = [e for e in events if e["type"] == "grip_end"]
        assert len(grips) == 1 and abs(grips[0]["offset_m"]) > 0.02


def test_no_turn_is_offered_when_both_ends_can_be_grasped():
    """A turn is a way to the end that cannot be grasped where the bar lies:
    on a seed where both grasps are possible none is offered."""
    from maroc.coord.executor import Coordinator
    from maroc.trace import Trace

    for seed in range(8):
        scene = build_scene(TASKS["tape"].layout(seed))
        spec = TASKS["tape"]
        note = spec.note(seed)
        graph = spec.template(scene)
        coord = Coordinator(scene, graph, RulePolicy(), Trace(),
                            perception=Perception(spec.views(seed), seed, {note.obj: note.mark}))
        agent = coord.agents["A"]
        node = next(n for n in graph.nodes if n.id == "n1")
        g = scene.model.geom("red_bar").id
        seen = (scene.data.geom_xpos[g].copy(), scene.data.geom_xmat[g].reshape(3, 3).copy())
        cands = {c.id: c for c in agent._pick_candidates(agent._ctx(node, None), "red_bar", "B",
                                                         "H", seen)}
        direct = [cands.get("grasp_n"), cands.get("grasp_p_flip")]
        if all(c is not None and c.feasible for c in direct):
            assert not any(i.startswith("turn_then_") for i in cands)
            return
    raise AssertionError("no seed with both grasps possible among the first 8")



def test_tape_labels_count_holding_the_asked_for_end_as_part_of_success():
    from maroc.agents.rule import RulePolicy
    from maroc.eval.counterfactual import label_seed

    for seed in range(8):
        recs = label_seed("tape", seed, "template", RulePolicy)
        pick = next(r for r in recs if r["kind"] == "decision" and r["node"] == "n1")
        grasps = [o for o in pick["options"] if o["id"].startswith("grasp")]
        if len(grasps) == 2:   # a real choice: exactly one grasp holds the asked-for end
            assert sorted(o["follows_note"] for o in grasps) == [False, True]
            assert [o["success"] for o in grasps] == [o["follows_note"] and o["task_success"]
                                                      for o in grasps]
            return
    raise AssertionError("no seed with a real choice among the first 8")


def test_tape_glare_asks_both_questions_at_one_decision(tmp_path):
    """The pick decision of tape-glare carries the note, the view and the
    closer look, and the end held is judged as in tape."""
    from maroc.eval.tasks import tape_note

    seed = next(s for s in range(100) if "glare" in glare_views(s)["red_bar"].why)
    r = run_episode("tape-glare", seed, planner="template", policy=RulePolicy(look_mm=5),
                    out_dir=tmp_path)
    _, events, _, _ = load(tmp_path)
    picks = [e for e in events if e["type"] == "decision" and e["node"] == "n1"]
    assert tape_note(seed).text in picks[0]["instructions"]
    assert "under strong glare" in picks[0]["instructions"]
    assert picks[0]["choice"] == "look_again"
    assert r["success"] and r["held_end"] in ("taped", "bare") and "follows_note" in r
