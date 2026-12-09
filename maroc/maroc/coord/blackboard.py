"""Blackboard: the shared state every arm agent and the coordinator read.

Arms never talk to each other directly. They publish their status, intent
and reserved motion here, and post typed messages that the coordinator
routes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from maroc.coord.handover import HandoverFSM
from maroc.coord.locks import ZoneLeases

MESSAGE_TYPES = ("request_help", "offer_handover", "yield_zone", "ask_partner_adjust",
                 "report_blocked",
                 # Concurrent execution: a giver names the
                 # handover to the taker, which answers that it is on its way;
                 # an arm says where it waits for its next step; an arm tells
                 # one waiting on it that its step is done.
                 "meet", "meet_ok", "intent", "done",
                 # Conveyor sorting: an arm takes a thing coming
                 # along the belt for itself, or gives it up for the next one.
                 "claim", "drop_claim",
                 # Carrying together (carry2): an arm has its grip and waits
                 # for the other; the start time both move off at.
                 "carry_ready", "carry_go")


@dataclass
class ArmStatus:
    name: str
    state: str = "idle"               # idle | busy
    node: str | None = None           # task-graph node being executed
    skill: str | None = None
    intent: str = ""                  # short text, e.g. "pick red_bar at +0.03"
    generation: int = 0               # bumped on every dispatch / abort
    reserved: list[np.ndarray] = field(default_factory=list)  # joint samples
    # Concurrent execution: when the reserved motion started and how long it
    # takes (0: the arm stays where it is), for space-time checks.
    reserved_t0: float = 0.0
    reserved_span: float = 0.0
    # A carriage travelling along its rail: its positions (m),
    # one for each of `reserved`; empty while it stays where it is.
    slides: list[float] = field(default_factory=list)
    last_result: str | None = None


@dataclass
class Message:
    t: float
    sender: str
    kind: str
    args: dict[str, Any]
    to: str | None = None


@dataclass
class Blackboard:
    leases: ZoneLeases
    arms: dict[str, ArmStatus]
    handovers: dict[str, HandoverFSM] = field(default_factory=dict)
    node_state: dict[str, str] = field(default_factory=dict)
    messages: list[Message] = field(default_factory=list)
    predicates: frozenset[str] = frozenset()
    t: float = 0.0
    claims: dict[str, str] = field(default_factory=dict)   # object -> the arm that took it on
    # Carrying together (carry2): object -> what the arms carrying it agree
    # on ("ready": arm -> when it had its grip; "t0": when to move off;
    # "start": the object's pose then; "abort": why one gave up).
    joint: dict[str, dict] = field(default_factory=dict)

    def post(self, sender: str, kind: str, to: str | None = None, **args: Any) -> Message:
        if kind not in MESSAGE_TYPES:
            raise ValueError(f"unknown message type {kind!r}")
        msg = Message(self.t, sender, kind, args, to)
        self.messages.append(msg)
        return msg

    def inbox(self, arm: str, since: float = 0.0) -> list[Message]:
        return [m for m in self.messages if m.t >= since and m.to in (None, arm) and m.sender != arm]

    def partner_summary(self, arm: str) -> str:
        parts = []
        for name, s in self.arms.items():
            if name == arm:
                continue
            what = s.intent or ("idle" if s.state == "idle" else s.skill or "busy")
            parts.append(f"{name}: {what}")
        return "; ".join(parts)
