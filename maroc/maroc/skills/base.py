"""Skill plumbing: result codes and the per-call execution context.

A skill is a generator function ``skill(ctx, **args)`` that yields once per
control tick and returns an `Outcome`. The coordinator advances every arm's
generator in lock-step with physics, so skills read like straight-line
scripts while staying cooperative.
"""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import mujoco
import numpy as np

from maroc.coord.blackboard import Blackboard
from maroc.coord.handover import HandoverFSM
from maroc.perception.predicates import PredicateEngine
from maroc.sim.arm import Arm
from maroc.sim.collision import CollisionReport
from maroc.sim.ik import IKSolver
from maroc.sim.scene import Scene


class Result(str, Enum):
    SUCCESS = "SUCCESS"
    FAIL_GRASP_MISSED = "FAIL_GRASP_MISSED"
    FAIL_DROPPED = "FAIL_DROPPED"
    FAIL_PLACE = "FAIL_PLACE"
    FAIL_IK = "FAIL_IK"
    FAIL_COLLISION_PRED = "FAIL_COLLISION_PRED"
    FAIL_LEASE_DENIED = "FAIL_LEASE_DENIED"
    TIMEOUT = "TIMEOUT"
    ABORTED = "ABORTED"


@dataclass
class Outcome:
    result: Result
    detail: str = ""
    blockers: tuple[str, ...] = ()   # arms in the way, when that is why the skill gave up
    escalated: bool = False          # the decider chose to escalate: fail without a retry decision

    @property
    def ok(self) -> bool:
        return self.result == Result.SUCCESS


SkillGen = Generator[None, None, Outcome]


class MotionService(Protocol):
    """What the coordinator offers to skills."""

    dt: float

    def now(self) -> float: ...

    def reserve(self, arm: str, path: np.ndarray, ignore_geoms: set[int],
                duration: float | None = None) -> CollisionReport: ...

    def release(self, arm: str) -> None: ...

    def pose_clear(self, arm: str, q: np.ndarray, ignore_geoms: set[int] = ...) -> bool: ...

    def path_clear(self, arm: str, path: np.ndarray, ignore_geoms: set[int] = ...,
                   others: dict[str, np.ndarray] | None = ...) -> bool: ...

    def zones_clear(self, arm: str, path: np.ndarray) -> bool: ...

    def take_zone(self, arm: str, zone: str) -> bool: ...

    def give_zone(self, arm: str, zone: str) -> None: ...

    def path_pairs(self, arm: str, path: np.ndarray,
                   ignore_geoms: set[int] = ...) -> list[tuple[str, str]] | None: ...

    def effect_done(self, arm: str) -> None: ...

    def progress(self, arm: str, phase: str) -> None: ...

    def moving_on(self, arm: str) -> bool: ...

    def blockers(self, arm: str, q: np.ndarray, ignore_geoms: set[int] = ...) -> list[str]: ...

    def fixed_in_the_way(self, arm: str, q_goal: np.ndarray,
                         ignore_geoms: set[int] = ...) -> bool: ...

    def plan_around(self, arm: str, q_goal: np.ndarray,
                    ignore_geoms: set[int] = ...) -> np.ndarray | None: ...


@dataclass
class SkillContext:
    scene: Scene
    arm: Arm
    ik: IKSolver
    preds: PredicateEngine
    bb: Blackboard
    motion: MotionService
    node_id: str
    fsm: HandoverFSM | None = None

    @property
    def data(self) -> mujoco.MjData:
        return self.scene.data

    def now(self) -> float:
        return self.motion.now()

    def geom(self, name: str) -> int:
        return mujoco.mj_name2id(self.scene.model, mujoco.mjtObj.mjOBJ_GEOM, name)
