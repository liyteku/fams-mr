"""Selective automation with a fallback: a System One decider (Kev) acts
when its probability for its choice reaches the threshold; below it, the
decision goes to a fallback decider (a hand-written rule) instead of being
escalated. Kev reads what rules cannot; rules get thresholds on numbers
right; the gate decides which of the two answers each decision point.

`defer` splits a decision instead of handing it over whole: when the
fallback chooses one of these candidates (say `look_again`, a threshold on
the pose error), that is what happens; otherwise the cascade decides as
above. A decision that needs both a number and a reading, such as looking
again under glare before taking the end a note asks for, then gets each
part from the decider that does it well.
"""

from __future__ import annotations

from maroc.agents.base import Decision, DecisionPoint, Policy
from maroc.agents.systemone import SystemOnePolicy


class CascadePolicy:
    def __init__(self, primary: SystemOnePolicy, fallback: Policy, threshold: float,
                 defer: frozenset[str] = frozenset()):
        self.primary, self.fallback, self.threshold = primary, fallback, threshold
        self.defer = frozenset(defer)
        primary.threshold = threshold
        self.name = (f"cascade:{primary.client.model}@{threshold:g}>{fallback.name}"
                     + (f"+defer:{','.join(sorted(self.defer))}" if self.defer else ""))

    def describe(self) -> dict:
        return {**self.primary.describe(), "fallback": self.fallback.name,
                "defer": sorted(self.defer)}

    def decide(self, dp: DecisionPoint) -> Decision:
        if self.defer:
            f = self.fallback.decide(dp)
            if f.choice in self.defer:
                return Decision(f.choice, source=f"{self.name}:deferred", escalate=f.escalate,
                                info={"deferred_to": self.fallback.name})
        d = self.primary.decide(dp)
        if not d.info.get("gated"):
            return d
        f = self.fallback.decide(dp)
        return Decision(f.choice, d.probs, source=f"{self.name}:fallback", escalate=f.escalate,
                        confidence=d.confidence,
                        info={**d.info, "fallback": self.fallback.name, "fallback_choice": f.choice})
