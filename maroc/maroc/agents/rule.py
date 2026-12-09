"""Baseline deciders: B3 rule policy (deterministic) and a random lower bound."""

from __future__ import annotations

import random

from maroc.agents.base import Decision, DecisionPoint


class RulePolicy:
    """Take the first feasible candidate in the order the agent listed them;
    escalate when none is feasible.

    With `look_mm`, look again first while an object's position is known
    worse than that many millimetres: the hand-written rule a careful
    engineer would add once pose estimates are uncertain."""

    def __init__(self, look_mm: float | None = None):
        self.look_mm = look_mm
        self.name = "rule" if look_mm is None else f"rule-look{look_mm:g}mm"

    def decide(self, dp: DecisionPoint) -> Decision:
        if self.look_mm is not None:
            look = next((c for c in dp.options() if c.id == "look_again"), None)
            if look is not None and look.params.get("sigma_xy", 0.0) * 1000 > self.look_mm:
                return Decision(choice="look_again", source=self.name)
        for c in dp.candidates:
            if c.id != "escalate" and c.feasible:
                return Decision(choice=c.id, source=self.name)
        return Decision(choice="escalate", source=self.name, escalate=True)


class RandomPolicy:
    """B0 lower bound: a uniformly random feasible candidate (never escalates
    by choice). Also a stress test: it exercises the candidates the rule
    policy never picks, which is where latent skill failures hide."""

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.name = f"random:{seed}"

    def decide(self, dp: DecisionPoint) -> Decision:
        options = [c for c in dp.options() if c.id != "escalate"]
        if not options:
            return Decision(choice="escalate", source=self.name, escalate=True)
        return Decision(choice=self.rng.choice(options).id, source=self.name)
