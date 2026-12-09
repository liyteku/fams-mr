"""Air-handover handshake state machine.

    OFFER → GIVER_STABLE → TAKER_GRASPED → GIVER_RELEASED → DONE

Every transition is gated on predicates computed from the physics state,
plus a readiness flag set by the participating skill. The giver's skill may
only open its gripper once the phase reaches TAKER_GRASPED, so releasing is
decided by code, never by a learned or language model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

from maroc.perception.predicates import PredicateEngine


class Phase(IntEnum):
    FAILED = -1
    OFFER = 0
    GIVER_STABLE = 1
    TAKER_GRASPED = 2
    GIVER_RELEASED = 3
    DONE = 4


@dataclass
class HandoverFSM:
    node_id: str
    giver: str
    taker: str
    obj: str
    zone: str
    phase: Phase = Phase.OFFER
    giver_at_hold: bool = False   # set by the giver skill once at the hold pose
    giver_arrived: bool = False   # set by the giver skill on reaching it, before the object settles
    taker_closed: bool = False    # set by the taker skill once its grasp is stable
    giver_clear: bool = False     # set by the giver skill once it has lifted away
    giver_done: bool = False
    taker_done: bool = False
    reason: str = ""
    history: list[tuple[float, str]] = field(default_factory=list)

    def _go(self, phase: Phase, t: float) -> None:
        self.phase = phase
        self.history.append((round(t, 3), phase.name))

    def step(self, preds: PredicateEngine, t: float) -> bool:
        """Advance at most one phase. Returns True if the phase changed."""
        g, k, o = self.giver, self.taker, self.obj
        before = self.phase
        if self.phase == Phase.OFFER:
            if (self.giver_at_hold and preds.holding(g, o) and preds.in_zone(o, self.zone)
                    and preds.stable(o)):
                self._go(Phase.GIVER_STABLE, t)
        elif self.phase == Phase.GIVER_STABLE:
            if self.taker_closed and preds.holding(k, o) and preds.holding(g, o):
                self._go(Phase.TAKER_GRASPED, t)
        elif self.phase == Phase.TAKER_GRASPED:
            if preds.holding(k, o) and not preds.holding(g, o):
                self._go(Phase.GIVER_RELEASED, t)
        elif self.phase == Phase.GIVER_RELEASED:
            if self.giver_done and self.taker_done:
                self._go(Phase.DONE, t)
        return self.phase != before

    def release_allowed(self) -> bool:
        return self.phase >= Phase.TAKER_GRASPED

    def taker_missed(self, t: float) -> None:
        """Taker closed on nothing: drop back so it can try again."""
        self.taker_closed = False
        if self.phase == Phase.TAKER_GRASPED:
            self._go(Phase.GIVER_STABLE, t)

    def fail(self, reason: str, t: float) -> None:
        self.reason = reason
        self._go(Phase.FAILED, t)

    def reset(self, t: float) -> None:
        self.giver_at_hold = self.taker_closed = self.giver_clear = False
        self.giver_arrived = False
        self.giver_done = self.taker_done = False
        self.reason = ""
        self._go(Phase.OFFER, t)
