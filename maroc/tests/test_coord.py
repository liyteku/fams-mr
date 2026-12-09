import pytest

from maroc.coord.blackboard import ArmStatus, Blackboard
from maroc.coord.handover import HandoverFSM, Phase
from maroc.coord.locks import ZoneLeases
from maroc.coord.taskgraph import TaskGraph, validate
from maroc.eval.tasks import TASKS
from maroc.perception.predicates import parse
from maroc.sim.scene import build_scene
from maroc.skills.library import SKILLS


def test_leases_are_exclusive_and_all_or_nothing():
    leases = ZoneLeases(["H", "K"])
    assert leases.try_acquire(["H"], "n1", now=0.0)
    assert not leases.try_acquire(["H"], "n2", now=0.0)
    assert not leases.try_acquire(["K", "H"], "n2", now=0.0)
    assert leases.holder("K") is None  # nothing granted on a partial failure
    assert leases.try_acquire(["H", "K"], "n1", now=0.0)  # re-entrant for the holder
    assert leases.release("n1") == ["H", "K"]
    assert leases.try_acquire(["H"], "n2", now=1.0)


def test_leases_expire_unless_renewed():
    leases = ZoneLeases(["H"], default_ttl=1.0)
    leases.try_acquire(["H"], "n1", now=0.0)
    leases.renew("n1", now=0.8)
    assert leases.expire(now=1.5) == []
    assert leases.expire(now=2.0) == [("H", "n1")]
    assert leases.holder("H") is None


class FakePreds:
    def __init__(self):
        self.facts = set()

    def holding(self, arm, obj):
        return ("holding", arm, obj) in self.facts

    def in_zone(self, obj, zone):
        return ("in_zone", obj, zone) in self.facts

    def stable(self, obj):
        return ("stable", obj) in self.facts


def test_handover_fsm_gates_release_on_taker_grasp():
    fsm = HandoverFSM("n2", "A", "B", "bar", "H")
    p = FakePreds()
    p.facts |= {("holding", "A", "bar"), ("in_zone", "bar", "H"), ("stable", "bar")}
    assert not fsm.step(p, 0.0)  # giver not at its hold pose yet
    fsm.giver_at_hold = True
    assert fsm.step(p, 0.1) and fsm.phase == Phase.GIVER_STABLE
    assert not fsm.release_allowed()
    fsm.taker_closed = True
    assert not fsm.step(p, 0.2)  # taker closed on nothing
    fsm.taker_missed(0.2)
    assert fsm.phase == Phase.GIVER_STABLE and not fsm.taker_closed
    fsm.taker_closed = True
    p.facts.add(("holding", "B", "bar"))
    assert fsm.step(p, 0.3) and fsm.release_allowed()
    p.facts.discard(("holding", "A", "bar"))
    assert fsm.step(p, 0.4) and fsm.phase == Phase.GIVER_RELEASED
    fsm.giver_done = fsm.taker_done = True
    assert fsm.step(p, 0.5) and fsm.phase == Phase.DONE


@pytest.mark.parametrize("task", sorted(TASKS))
def test_task_templates_validate(task):
    scene = build_scene(TASKS[task].layout(0))
    graph = TASKS[task].template(scene)
    assert validate(graph, scene, set(SKILLS)) == []
    again = TaskGraph.from_dict(graph.to_dict())
    assert again.to_dict() == graph.to_dict()


def test_validate_catches_bad_plans(scene):
    bad = TaskGraph.from_dict({
        "goal": ["on(red_bar,plate)", "flying(A)"],
        "nodes": [
            {"id": "n1", "arm": "A", "skill": "teleport", "args": {"obj": "ghost"}},
            {"id": "n2", "type": "handover", "giver": "A", "taker": "A", "obj": "red_bar", "zone": "Z"},
            {"id": "n3", "arm": "C", "skill": "pick", "args": {"obj": "red_bar"}, "pre": ["holding(A)"]},
        ],
        "edges": [["n1", "n2"], ["n2", "n1"], ["n3", "n9"]],
    })
    errors = " | ".join(validate(bad, scene, set(SKILLS)))
    for needle in ("teleport", "ghost", "giver and taker", "unknown zone", "unknown arm",
                   "holding takes 2 args", "unknown predicate: flying", "n3->n9"):
        assert needle in errors, needle


def test_cycle_detection(scene):
    g = TaskGraph.from_dict({"goal": [], "nodes": [
        {"id": "a", "arm": "A", "skill": "home"}, {"id": "b", "arm": "A", "skill": "home"}],
        "edges": [["a", "b"], ["b", "a"]]})
    assert any("cycle" in e for e in validate(g, scene, set(SKILLS)))


def test_predicate_parsing():
    assert parse("holding(A,red_bar)") == (False, "holding", ("A", "red_bar"))
    assert parse("not gripper_empty(B)") == (True, "gripper_empty", ("B",))
    with pytest.raises(ValueError):
        parse("holding A red_bar")


def test_blackboard_messages_are_typed():
    bb = Blackboard(leases=ZoneLeases(["H"]), arms={"A": ArmStatus("A"), "B": ArmStatus("B")})
    bb.post("A", "offer_handover", to="B", obj="red_bar", zone="H")
    assert [m.kind for m in bb.inbox("B")] == ["offer_handover"]
    assert bb.inbox("A") == []
    with pytest.raises(ValueError):
        bb.post("A", "chit_chat")
