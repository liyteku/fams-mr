"""Decision points: the interface between arm agents and deciders.

An arm agent turns a task-graph node into a skill call. Wherever there is a
real choice (which grasp, how to recover) it builds a `DecisionPoint`:
candidate ids with text descriptions plus feasibility facts computed by
code. A `Policy` picks one: the rule policy (B3), a System One decision model
such as Kev or Jev (`maroc.agents.systemone`, whose probabilities feed the
confidence gate), or a chat LLM asked per decision (`maroc.agents.chat`, B1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class Candidate:
    id: str
    description: str
    feasible: bool = True
    params: dict[str, Any] = field(default_factory=dict)
    why: str = ""            # what rules an infeasible candidate out, in plain words


@dataclass
class DecisionPoint:
    arm: str
    node: str
    question: str            # "act" | "recovery" | ...
    instructions: str
    state_text: str
    candidates: list[Candidate]

    def candidate(self, cid: str) -> Candidate:
        for c in self.candidates:
            if c.id == cid:
                return c
        raise KeyError(cid)

    def options(self) -> list[Candidate]:
        """Candidates a decider may choose: the feasible ones (escalate is
        always feasible). Feasibility is code's call, preference the decider's."""
        return [c for c in self.candidates if c.feasible]

    def request_instructions(self) -> str:
        """The question, plus the candidates the motion checks ruled out."""
        ruled_out = [c for c in self.candidates if not c.feasible]
        if not ruled_out:
            return self.instructions
        return self.instructions + " Ruled out by the motion checks: " + "; ".join(
            f"{c.id} ({c.description})" for c in ruled_out) + "."

    def to_request(self, with_escalate: bool = True) -> dict[str, Any]:
        """System-One style request (state + typed questions), as Kev and Jev
        expect. Only feasible candidates become options; the infeasible ones
        are named in the instructions so the decider knows they exist.
        Without `with_escalate`, escalating is not offered as an option (it
        is left to the confidence gate)."""
        return {
            "state": self.state_text,
            "questions": {
                self.question: {
                    "type": "choice",
                    "instructions": self.request_instructions(),
                    "criteria": {c.id: c.description for c in self.options()
                                 if with_escalate or c.id != "escalate"},
                }
            },
        }

    def to_yes_no_request(self, option: Candidate) -> dict[str, Any]:
        """When one action is left: will doing it work? (a `noul` question,
        answered with the probability of yes)."""
        return {
            "state": self.state_text,
            "questions": {
                self.question: {
                    "type": "noul",
                    "instructions": f"{self.request_instructions()} The only option left is "
                                    f"{option.id}: {option.description}. Will doing it succeed?",
                }
            },
        }


@dataclass
class Decision:
    choice: str
    probs: dict[str, float] | None = None   # None for rule policies
    source: str = "rule"
    escalate: bool = False
    confidence: float | None = None         # decider's confidence in `choice`
    info: dict[str, Any] = field(default_factory=dict)  # latency, gate, fallbacks, ...


class Policy(Protocol):
    name: str

    def decide(self, dp: DecisionPoint) -> Decision: ...
