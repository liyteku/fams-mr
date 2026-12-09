"""Unit tests for Stage-1 LEGO Blueprint schema, validator, and LLM repair loop."""

from __future__ import annotations

import json

from maroc_build.blueprint.benchmark import BENCHMARK_TASKS
from maroc_build.blueprint.generator import generate_blueprint
from maroc_build.blueprint.schema import Blueprint, BrickSlot
from maroc_build.blueprint.validator import render_ascii, validate_blueprint
from maroc_build.llm.scripted import ScriptedClient


def _bp(*specs: tuple[str, str, str, int, int, int, str], plate=(8, 8)) -> Blueprint:
    return Blueprint(
        name="test",
        plate_studs=plate,
        slots=tuple(
            BrickSlot(id=s[0], size=s[1], color=s[2], i=s[3], j=s[4], k=s[5], orient=s[6])
            for s in specs
        ),
    )


def test_valid_bridge_passes_and_derives_bom_and_deps():
    # Piers at i=1..2 and i=5..6 leave 2-stud gap (3..4); wait: a 2x4 at i=2..5 covers 2 studs on each pier!
    bp = _bp(
        ("p1", "2x2", "blue", 1, 3, 0, "x"),
        ("p2", "2x2", "blue", 5, 3, 0, "x"),
        ("deck", "2x4", "red", 2, 3, 1, "x"),
    )
    rep = validate_blueprint(bp)
    assert rep.ok, rep.errors
    assert rep.bom == {("blue", "2x2"): 2, ("red", "2x4"): 1}
    assert rep.deps == {"p1": [], "p2": [], "deck": ["p1", "p2"]}
    assert rep.build_order[-1] == "deck"
    ascii_map = render_ascii(bp)
    assert "Layer k=0" in ascii_map and "Layer k=1" in ascii_map
    # Also passes the benchmark's semantic bridge check!
    bridge_task = next(t for t in BENCHMARK_TASKS if t.id == "zh_bridge")
    assert bridge_task.check(bp, rep) == []


def test_validator_rejects_out_of_bounds_overlap_floating_and_severe_cantilever():
    oob = _bp(("b1", "2x4", "red", 6, 3, 0, "x"))
    assert not validate_blueprint(oob).ok

    overlap = _bp(("b1", "2x2", "red", 2, 2, 0, "x"), ("b2", "2x2", "blue", 3, 2, 0, "x"))
    rep = validate_blueprint(overlap)
    assert not rep.ok and any("overlap" in e for e in rep.errors)

    floating = _bp(("b1", "2x2", "red", 0, 0, 0, "x"), ("b2", "2x2", "blue", 4, 4, 1, "x"))
    rep = validate_blueprint(floating)
    assert not rep.ok and any("floats" in e for e in rep.errors)

    # Severe overhang: 2x4 on k=1 resting on only 1 column (2 studs) with 3 columns sticking out!
    cantilever = _bp(("b1", "2x2", "blue", 0, 2, 0, "x"), ("b2", "2x4", "red", 1, 2, 1, "x"))
    rep = validate_blueprint(cantilever)
    assert not rep.ok and any("overhang" in e for e in rep.errors)


def test_validator_catches_sandwiched_2x4_jaw_clearance():
    # Three 2x4s stacked flush side-by-side along y: the middle one can be placed first, so
    # greedy layer ordering SHOULD succeed! Wait: if placed first (y=2), then y=0 and y=4 only have
    # 1 neighbour each (warning, not error). Now test a true 3-way trap: two bricks pre-boxing a
    # 2x4 is avoided by ordering! Instead, check that ordering puts the middle brick BEFORE outer ones.
    row3 = _bp(
        ("front", "2x4", "red", 2, 0, 0, "x"),
        ("mid", "2x4", "yellow", 2, 2, 0, "x"),
        ("back", "2x4", "blue", 2, 4, 0, "x"),
    )
    rep = validate_blueprint(row3)
    assert rep.ok
    # Order must avoid sandwiching: never place both front and back before mid!
    assert not (
        rep.build_order.index("front") < rep.build_order.index("mid")
        and rep.build_order.index("back") < rep.build_order.index("mid")
    )


def test_generator_repairs_invalid_draft_using_validator_feedback():
    bad = {
        "name": "bad_bridge",
        "notes": "too wide gap",
        "bricks": [
            {"id": "p1", "size": "2x2", "color": "blue", "i": 0, "j": 3, "k": 0, "orient": "x"},
            {"id": "p2", "size": "2x2", "color": "blue", "i": 6, "j": 3, "k": 0, "orient": "x"},
            {"id": "deck", "size": "2x4", "color": "red", "i": 2, "j": 3, "k": 1, "orient": "x"},
        ],
    }
    good = {
        "name": "good_bridge",
        "notes": "fixed piers",
        "bricks": [
            {"id": "p1", "size": "2x2", "color": "blue", "i": 1, "j": 3, "k": 0, "orient": "x"},
            {"id": "p2", "size": "2x2", "color": "blue", "i": 5, "j": 3, "k": 0, "orient": "x"},
            {"id": "deck", "size": "2x4", "color": "red", "i": 2, "j": 3, "k": 1, "orient": "x"},
        ],
    }
    client = ScriptedClient([json.dumps(bad), json.dumps(good)])
    res = generate_blueprint(client, "搭一座蓝墩红面的桥")
    assert res.ok and res.attempts == 2
    assert len(client.calls) == 2
    assert "floats" in client.calls[1]["messages"][-1]["content"]
