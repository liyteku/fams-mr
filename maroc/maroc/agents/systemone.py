"""System One decider: a decision model (Kev locally, or the hosted Jev API)
picks among the arm agent's candidates and returns calibrated probabilities.

    Kev server:  uv run --extra serve python -m kev.serve --run jaredpalmer/kev-4b --port 8009
    request:     POST {base_url}/v1/systemone  {"state", "model", "questions": {id: choice}}
    response:    {"model", "answers": {id: {"choice", "probabilities", "confidence"}}, ...}

The confidence gate turns low-probability choices into escalations: if the
chosen option's probability is below `threshold`, the arm hands the problem
to the orchestrator instead of acting on a guess.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from maroc.agents.base import Decision, DecisionPoint
from maroc.llm.base import LLMError


class SystemOneClient:
    def __init__(self, base_url: str = "http://localhost:8009", model: str = "kev-latest",
                 api_key: str | None = None, timeout_s: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s

    def ask(self, request: dict[str, Any]) -> tuple[dict[str, Any], float]:
        """POST one request; returns (response JSON, latency in s)."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = json.dumps({**request, "model": self.model}).encode()
        req = urllib.request.Request(f"{self.base_url}/v1/systemone", data=body, headers=headers,
                                     method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                return json.loads(r.read()), time.perf_counter() - t0
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            raise LLMError(f"HTTP {e.code} from {self.base_url}: {detail}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            raise LLMError(f"cannot reach the System One server at {self.base_url}: {e}") from e


    def server_info(self) -> dict[str, Any]:
        """What the server says it serves (GET /v1/models): checkpoint, base
        model, temperature. Kev calls every checkpoint "kev-latest", so this
        is how a run records which one it used. Empty if the server says
        nothing."""
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            req = urllib.request.Request(f"{self.base_url}/v1/models", headers=headers)
            with urllib.request.urlopen(req, timeout=10) as r:
                models = json.loads(r.read()).get("models", [])
        except (urllib.error.URLError, TimeoutError, ValueError, AttributeError):
            return {}
        m = next((m for m in models if m.get("name") == self.model), models[0] if models else {})
        return {k: m[k] for k in ("name", "run", "base", "temperature", "device", "dtype") if k in m}


class SystemOnePolicy:
    """Escalation is the confidence gate's call, not an option: the model
    chooses among the actions the motion checks allow, and the step is
    escalated when the probability of its choice is below `threshold`. With
    one action left it is asked whether that action will succeed (a yes/no
    question) and gated on the probability of yes. `offer_escalate` instead
    lists escalating as one more option (the chat decider's interface)."""

    def __init__(self, client: SystemOneClient, threshold: float = 0.0,
                 offer_escalate: bool = False):
        self.client = client
        self.threshold = threshold
        self.offer_escalate = offer_escalate
        self.name = (f"systemone:{client.model}" + ("+escalate" if offer_escalate else "")
                     + (f"@{threshold:g}" if threshold else ""))

    def describe(self) -> dict[str, Any]:
        return {"url": self.client.base_url, "model": self.client.model,
                "threshold": self.threshold, "offer_escalate": self.offer_escalate,
                "server": self.client.server_info()}

    def decide(self, dp: DecisionPoint) -> Decision:
        actions = [c for c in dp.options() if c.id != "escalate"]
        if not actions:
            return Decision("escalate", source=self.name, escalate=True,
                            info={"reason": "no feasible candidate"})
        if not self.offer_escalate and len(actions) == 1:
            return self._yes_no(dp, actions[0])
        options = dp.options() if self.offer_escalate else actions
        resp, latency = self.client.ask(dp.to_request(with_escalate=self.offer_escalate))
        try:
            answer = resp["answers"][dp.question]
            raw = {k: float(v) for k, v in answer["probabilities"].items()}
        except (KeyError, TypeError, ValueError) as e:
            raise LLMError(f"unexpected System One response: {str(resp)[:300]}") from e
        # Renormalise over the options sent (guards against servers that
        # return extra keys or unnormalised scores).
        probs = {c.id: raw.get(c.id, 0.0) for c in options}
        total = sum(probs.values())
        if total <= 0:
            raise LLMError(f"System One returned no probability for any option: {raw}")
        probs = {k: v / total for k, v in probs.items()}
        choice = max(probs, key=probs.get)
        return self._gate(choice, probs[choice], probs, latency, resp, answer.get("confidence"))

    def _yes_no(self, dp: DecisionPoint, option) -> Decision:
        resp, latency = self.client.ask(dp.to_yes_no_request(option))
        try:
            p_yes = float(resp["answers"][dp.question]["noul"])
        except (KeyError, TypeError, ValueError) as e:
            raise LLMError(f"unexpected System One response: {str(resp)[:300]}") from e
        return self._gate(option.id, p_yes, {option.id: p_yes}, latency, resp, p_yes,
                          question="noul")

    def _gate(self, choice: str, p: float, probs: dict[str, float], latency: float,
              resp: dict, confidence, question: str = "choice") -> Decision:
        gated = choice != "escalate" and p < self.threshold
        info = {"latency_s": round(latency, 3), "p_choice": round(p, 4), "gated": gated,
                "model": resp.get("model"), "s1_question": question}
        if gated:
            info["gated_choice"] = choice
        escalate = gated or choice == "escalate"
        return Decision("escalate" if escalate else choice, probs, source=self.name,
                        escalate=escalate, confidence=confidence, info=info)
