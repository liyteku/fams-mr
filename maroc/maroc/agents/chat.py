"""B1 decider: ask a chat LLM at every decision point.

The same candidates and state text the System One decider sees go into a
chat prompt; the reply is one JSON object naming a candidate id. There are
no probabilities, so there is no confidence gate: the model escalates only
by choosing "escalate". An unusable reply is retried once with the error;
after that the rule choice is used and the decision is marked as a fallback.
"""

from __future__ import annotations

from maroc.agents.base import Decision, DecisionPoint
from maroc.llm import LLMClient, extract_json

SYSTEM = """You are the decision module of one robot arm in a multi-arm cell. At each \
decision point you get the arm's situation, a question and the options that the motion \
checks allow. Pick the option most likely to complete the step safely. Choose "escalate" \
only when no option is likely to work: it hands the problem to the planner.

Reply with one JSON object: {"reason": "<one sentence>", "choice": "<option id>"}"""


class ChatPolicy:
    def __init__(self, client: LLMClient, max_tokens: int = 2000):
        self.client = client
        self.max_tokens = max_tokens
        self.name = f"chat:{client.model}"

    def decide(self, dp: DecisionPoint) -> Decision:
        options = dp.options()
        non_escalate = [c for c in options if c.id != "escalate"]
        if not non_escalate:
            return Decision("escalate", source=self.name, escalate=True,
                            info={"reason": "no feasible candidate"})
        ids = [c.id for c in options]
        ruled_out = [c for c in dp.candidates if not c.feasible]
        prompt = (f"Situation: {dp.state_text}\n\nQuestion: {dp.instructions}\n\nOptions:\n"
                  + "\n".join(f"- {c.id}: {c.description}" for c in options)
                  + ("\n\nRuled out by the motion checks: "
                     + "; ".join(f"{c.id} ({c.description})" for c in ruled_out) if ruled_out else ""))
        schema = {"type": "object", "additionalProperties": False, "required": ["reason", "choice"],
                  "properties": {"reason": {"type": "string"},
                                 "choice": {"type": "string", "enum": ids}}}
        messages = [{"role": "user", "content": prompt}]
        latency, error = 0.0, ""
        for _ in range(2):
            resp = self.client.complete(SYSTEM, messages, schema=schema, max_tokens=self.max_tokens)
            latency += resp.latency_s
            try:
                reply = extract_json(resp.text)
                choice = str(reply["choice"])
                if choice not in ids:
                    raise ValueError(f"{choice!r} is not one of the options {ids}")
            except (ValueError, KeyError, TypeError) as e:
                error = str(e)
                messages += [{"role": "assistant", "content": resp.text},
                             {"role": "user", "content": f"That reply was not usable ({error}). "
                              "Reply with one JSON object naming one of the option ids."}]
                continue
            return Decision(choice, source=self.name, escalate=choice == "escalate",
                            info={"latency_s": round(latency, 3),
                                  "reason": str(reply.get("reason", ""))[:300]})
        return Decision(non_escalate[0].id, source=self.name,
                        info={"latency_s": round(latency, 3), "fallback": error})
