"""Skill plumbing: result codes, cooperative generator type, and execution context."""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol

import mujoco
import numpy as np

from maroc_build.config import ExecConfig
from maroc_build.perception.predicates import PredicateEngine
from maroc_build.sim.arm import Arm
from maroc_build.sim.collision import CollisionReport
from maroc_build.sim.ik import IKSolver
from maroc_build.sim.scene import Scene

if TYPE_CHECKING:
    from maroc_build.coord.blackboard import Blackboard


class Result(StrEnum):
    SUCCESS = "SUCCESS"
    FAIL_GRASP_MISSED = "FAIL_GRASP_MISSED"
    FAIL_DROPPED = "FAIL_DROPPED"
    FAIL_PLACE = "FAIL_PLACE"
    FAIL_IK = "FAIL_IK"
    FAIL_COLLISION_PRED = "FAIL_COLLISION_PRED"
    TIMEOUT = "TIMEOUT"
    ABORTED = "ABORTED"


@dataclass
class Outcome:
    result: Result
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.result == Result.SUCCESS


SkillGen = Generator[None, None, Outcome]


class MotionService(Protocol):
    """Interface exposed by the concurrent MotionBus to cooperative skills."""

    dt: float
    cfg: ExecConfig

    def now(self) -> float: ...

    def reserve(
        self,
        arm: str,
        path: np.ndarray,
        ignore_geoms: set[int],
        duration: float | None = None,
    ) -> CollisionReport: ...

    def release(self, arm: str) -> None: ...

    def pose_clear(
        self, arm: str, q: np.ndarray, ignore_geoms: set[int] = frozenset()
    ) -> bool: ...

    def path_clear(
        self,
        arm: str,
        path: np.ndarray,
        ignore_geoms: set[int] = frozenset(),
        others: dict[str, np.ndarray] | None = None,
    ) -> bool: ...

    def path_hits(
        self, arm: str, path: np.ndarray, ignore_geoms: set[int] = frozenset()
    ) -> set[str] | None: ...

    def path_pairs(
        self, arm: str, path: np.ndarray, ignore_geoms: set[int] = frozenset()
    ) -> list[tuple[str, str]] | None: ...

    def moving_on(self, arm: str) -> bool: ...

    def fixed_in_the_way(
        self, arm: str, q_goal: np.ndarray, ignore_geoms: set[int] = frozenset()
    ) -> bool: ...

    def plan_around(
        self, arm: str, q_goal: np.ndarray, ignore_geoms: set[int] = frozenset()
    ) -> np.ndarray | None: ...

    def progress(self, arm: str, phase: str) -> None: ...

    def event(self, arm: str, kind: str, **fields) -> None: ...


@dataclass
class SkillContext:
    scene: Scene
    arm: Arm
    ik: IKSolver
    preds: PredicateEngine
    bb: Blackboard
    motion: MotionService
    task_id: str = ""

    @property
    def data(self) -> mujoco.MjData:
        return self.scene.data

    def now(self) -> float:
        return self.motion.now()

    def geom(self, name: str) -> int:
        return int(mujoco.mj_name2id(self.scene.model, mujoco.mjtObj.mjOBJ_GEOM, name))
