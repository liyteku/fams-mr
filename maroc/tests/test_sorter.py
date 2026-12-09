"""The shape sorter (shapes3): its lid, built of boxes, keeps
out of every hole and leaves no other gap, for every arrangement of holes."""

import itertools
import math

import numpy as np

from maroc.eval import layouts as L
from maroc.sim.scene import Fixture, Hole, build_scene, sorter_lid_pieces


def _in_piece(xy, piece) -> bool:
    (cx, cy), (hx, hy), yaw = piece
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = xy[0] - cx, xy[1] - cy
    u, v = c * dx + s * dy, -s * dx + c * dy
    return abs(u) <= hx and abs(v) <= hy


def _sorter(arrangement):
    holes = []
    for (_, _, half, hole, shape, _), cell, yaw in arrangement:
        h = (half[0] + L.SORT_CLEARANCE, half[1] + L.SORT_CLEARANCE)
        holes.append(Hole(hole, shape, cell, h, yaw))
    return Fixture("sorter", "sorter", (L.SORTER_HALF, L.SORTER_HALF, L.SORTER_TOP),
                   (0.0, 0.0, 0.0), holes=tuple(holes))


def _arrangements():
    for cells in itertools.permutations(L.SORT_CELLS):
        for yaws in itertools.product((0.0, math.pi / 2), repeat=2):
            it = iter(yaws)
            yield [(shape, cell, next(it) if shape[4] == "rect" else 0.0)
                   for shape, cell in zip(L.SORT_SHAPES, cells)]


def test_the_lid_keeps_out_of_the_holes_and_covers_the_rest():
    grid = np.arange(-L.SORTER_HALF + 0.001, L.SORTER_HALF, 0.002)
    for arrangement in _arrangements():
        fx = _sorter(arrangement)
        pieces = sorter_lid_pieces(fx)
        for x in grid:
            for y in grid:
                inside = [h for h in fx.holes if h.contains((x, y))]
                covered = any(_in_piece((x, y), p) for p in pieces)
                if inside:
                    # 0.2 mm in from the outline nothing of the lid may be.
                    deep = all(_shrunk(h, 0.0002).contains((x, y)) for h in inside)
                    assert not (deep and covered), (x, y, inside[0].name)
                else:
                    assert covered or _near_outline(fx, (x, y)), (x, y)


def _shrunk(hole: Hole, by: float) -> Hole:
    return Hole(hole.name, hole.shape, hole.center, (hole.half[0] - by, hole.half[1] - by), hole.yaw)


def _near_outline(fx, xy, tol=0.0003) -> bool:
    return any(_shrunk(h, -tol).contains(xy) for h in fx.holes)


def test_a_block_dropped_through_its_hole_lands_inside_and_one_on_the_lid_stays_on_it():
    import mujoco

    from maroc.sim.scene import BoxObject, SceneConfig
    holes, _ = L.sort_holes(0)
    sq = next(h for h in holes if h.name == "square_hole")
    fx = Fixture("sorter", "sorter", (L.SORTER_HALF, L.SORTER_HALF, L.SORTER_TOP), (0.0, 0.0, 0.0),
                 holes=holes)
    top = L.SORTER_TOP
    over = BoxObject("cube", (0.013, 0.013, 0.01), (sq.center[0], sq.center[1], top + 0.013))
    beside = BoxObject("cube2", (0.013, 0.013, 0.01), (0.0, 0.0, top + 0.013), yaw=math.pi / 4)
    scene = build_scene(SceneConfig(arms=(), objects=(over, beside), fixtures=(fx,),
                                    table_center=(0.0, 0.0), table_half_size=(0.2, 0.2)))
    for _ in range(400):
        mujoco.mj_step(scene.model, scene.data)
    z_in = scene.data.body("cube").xpos[2]
    z_on = scene.data.body("cube2").xpos[2]
    assert z_in < top - 0.005          # fell through and lies on the floor
    assert z_on > top                  # too big for where it was: still on the lid


def test_shapes3_plans_hand_blocks_on_over_the_lid_one_at_a_time():
    from maroc.eval.tasks import _shapes_schedule, shapes_plan
    from maroc.sim.scene import build_scene
    scene = build_scene(L.shapes3_layout(0))
    routes, order = shapes_plan(scene)
    assert sum(p != q for p, q in routes.values()) >= 1      # some block goes by way of the lid
    t, _ = _shapes_schedule(routes)
    assert t < float("inf")
    held: dict[str, str] = {}
    on_lid = None
    for _, arm, kind, block in order:                       # an arm holds one block at a time
        if kind in ("pick", "take"):
            assert arm not in held
            held[arm] = block
            if kind == "take":
                assert on_lid == block
                on_lid = None
        else:
            assert held.pop(arm) == block
            if kind == "lid":
                assert on_lid is None                       # the lid holds one block at a time
                on_lid = block


def test_shapes3_concurrent_oracle_seed_3():
    from maroc.eval.episode import run_episode
    r = run_episode("shapes3", 3, planner="oracle", concurrent=True)
    assert r["success"]
