"""Shared runtime state for the four-arm coordination bus."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ArmStatus:
    """Live execution and space-time reservation state of one arm."""

    name: str
    state: str = "idle"           # "idle" | "busy"
    task_id: str | None = None
    skill: str | None = None
    intent: str = ""
    reserved: list[np.ndarray] = field(default_factory=list)
    reserved_t0: float = 0.0
    reserved_span: float = 0.0
    priority: float = 0.0         # higher priority wins critical-path yield


@dataclass
class Blackboard:
    """Minimal shared state between the four arms and the streaming scheduler."""

    arms: dict[str, ArmStatus] = field(default_factory=dict)
    claims: dict[str, str] = field(default_factory=dict)   # resource_key -> arm_name
    messages: list[dict] = field(default_factory=list)

    def post(self, sender: str, kind: str, to: str | None = None, **fields) -> None:
        self.messages.append({"sender": sender, "to": to, "kind": kind, **fields})
        if len(self.messages) > 512:
            del self.messages[:-256]

    def claim(self, key: str, arm: str) -> bool:
        holder = self.claims.get(key)
        if holder is not None and holder != arm:
            return False
        self.claims[key] = arm
        return True

    def release_claim(self, key: str, arm: str | None = None) -> None:
        if arm is None or self.claims.get(key) == arm:
            self.claims.pop(key, None)

    def release_arm_claims(self, arm: str, prefix: str = "") -> None:
        for k in [k for k, v in self.claims.items() if v == arm and k.startswith(prefix)]:
            del self.claims[k]
