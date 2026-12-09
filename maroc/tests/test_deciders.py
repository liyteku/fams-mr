import pytest

from maroc.agents.base import Candidate, DecisionPoint
from maroc.agents.chat import ChatPolicy
from maroc.agents.systemone import SystemOneClient, SystemOnePolicy
from maroc.eval.episode import run_episode
from maroc.llm.scripted import ScriptedClient


def dp(*, flip_ok: bool = True) -> DecisionPoint:
    return DecisionPoint("A", "n1", "act", "Pick up red_bar. Which grasp?", "self=A; holding=nothing",
                         [Candidate("grasp_c", "top grasp at centre"),
                          Candidate("grasp_c_flip", "top grasp at centre, jaws flipped", flip_ok),
                          Candidate("escalate", "hand the problem to the orchestrator")])


def kev(probs: dict[str, float], p_yes: float = 0.9):
    """A handler answering every choice question with these probabilities,
    and every yes/no question with p_yes."""
    def handler(path, body):
        q = next(iter(body["questions"]))
        if body["questions"][q]["type"] == "noul":
            return 200, {"model": "kev-test", "answers": {q: {"type": "noul", "noul": p_yes}}}
        sent = {k: probs.get(k, 0.0) for k in body["questions"][q]["criteria"]}
        best = max(sent, key=sent.get)
        return 200, {"model": "kev-test", "answers": {q: {
            "type": "choice", "choice": best, "probabilities": sent, "confidence": 0.5}}}
    return handler


def test_request_offers_only_feasible_options():
    req = dp(flip_ok=False).to_request()
    q = req["questions"]["act"]
    assert list(q["criteria"]) == ["grasp_c", "escalate"]
    assert "Ruled out by the motion checks: grasp_c_flip" in q["instructions"]


def test_systemone_picks_the_most_probable_action_and_leaves_escalating_to_the_gate(stub_server):
    srv = stub_server(kev({"grasp_c": 0.2, "grasp_c_flip": 0.6, "escalate": 0.2}))
    policy = SystemOnePolicy(SystemOneClient(srv.url, "kev-test", api_key="secret"))
    d = policy.decide(dp())
    assert d.choice == "grasp_c_flip" and not d.escalate
    assert d.probs == pytest.approx({"grasp_c": 0.25, "grasp_c_flip": 0.75})
    assert d.info["model"] == "kev-test" and d.confidence == 0.5
    path, body, headers = srv.requests[0]
    assert path == "/v1/systemone" and body["model"] == "kev-test"
    assert list(body["questions"]["act"]["criteria"]) == ["grasp_c", "grasp_c_flip"]
    assert headers["Authorization"] == "Bearer secret"
    # Offering escalate as an option is the older interface, still available.
    d = SystemOnePolicy(SystemOneClient(srv.url), offer_escalate=True).decide(dp())
    assert d.probs == pytest.approx({"grasp_c": 0.2, "grasp_c_flip": 0.6, "escalate": 0.2})


def test_with_one_action_left_systemone_asks_whether_it_will_work(stub_server):
    srv = stub_server(kev({"grasp_c": 0.1, "escalate": 0.9}, p_yes=0.7))
    d = SystemOnePolicy(SystemOneClient(srv.url), threshold=0.5).decide(dp(flip_ok=False))
    assert d.choice == "grasp_c" and not d.escalate and d.info["p_choice"] == 0.7
    q = srv.requests[0][1]["questions"]["act"]
    assert q["type"] == "noul" and "The only option left is grasp_c" in q["instructions"]
    d = SystemOnePolicy(SystemOneClient(srv.url), threshold=0.8).decide(dp(flip_ok=False))
    assert d.escalate and d.info["gated_choice"] == "grasp_c"


def test_confidence_gate_escalates_unsure_choices(stub_server):
    srv = stub_server(kev({"grasp_c": 0.45, "grasp_c_flip": 0.40, "escalate": 0.15}))
    # Over the two actions: grasp_c 0.53, grasp_c_flip 0.47.
    d = SystemOnePolicy(SystemOneClient(srv.url), threshold=0.6).decide(dp())
    assert d.escalate and d.choice == "escalate"
    assert d.info["gated"] and d.info["gated_choice"] == "grasp_c"
    d = SystemOnePolicy(SystemOneClient(srv.url), threshold=0.5).decide(dp())
    assert not d.escalate and d.choice == "grasp_c"


def test_no_feasible_option_escalates_without_a_call(stub_server):
    srv = stub_server(kev({}))
    point = DecisionPoint("A", "n1", "recovery", "What now?", "s",
                          [Candidate("retry", "again", False), Candidate("escalate", "up")])
    assert SystemOnePolicy(SystemOneClient(srv.url)).decide(point).escalate
    assert srv.requests == []


def test_chat_decider_retries_then_falls_back():
    policy = ChatPolicy(ScriptedClient([{"reason": "flip avoids B", "choice": "grasp_c_flip"}]))
    d = policy.decide(dp())
    assert d.choice == "grasp_c_flip" and d.info["reason"] == "flip avoids B"
    schema = policy.client.calls[0]["schema"]
    assert schema["properties"]["choice"]["enum"] == ["grasp_c", "grasp_c_flip", "escalate"]

    policy = ChatPolicy(ScriptedClient(["hmm", {"reason": "", "choice": "escalate"}]))
    d = policy.decide(dp())
    assert d.escalate and "not usable" in policy.client.calls[1]["messages"][-1]["content"]

    d = ChatPolicy(ScriptedClient(["hmm", {"choice": "teleport"}])).decide(dp(flip_ok=False))
    assert d.choice == "grasp_c" and "teleport" in d.info["fallback"]


def test_episode_with_a_systemone_decider_logs_probabilities(stub_server):
    srv = stub_server(kev({"grasp_c": 0.6, "grasp_p_flip": 0.6, "grasp_n": 0.5, "take": 0.8,
                           "retry": 0.9, "wait": 0.7, "escalate": 0.05}))
    policy = SystemOnePolicy(SystemOneClient(srv.url, "kev-test"), threshold=0.3)
    r = run_episode("handover", 0, policy=policy)
    assert r["success"], r
    assert r["policy"] == "systemone:kev-test@0.3" and r["decider_escalations"] == 0
    assert len(srv.requests) == r["decisions"] > 0


def test_random_decider_only_picks_feasible_options():
    from maroc.agents.rule import RandomPolicy

    policy = RandomPolicy(seed=1)
    picks = {policy.decide(dp(flip_ok=False)).choice for _ in range(20)}
    assert picks == {"grasp_c"}
    assert {policy.decide(dp()).choice for _ in range(40)} == {"grasp_c", "grasp_c_flip"}


def test_a_systemone_run_records_which_checkpoint_the_server_serves(stub_server):
    def handler(path, body):
        if body is None and path == "/v1/models":
            return 200, {"models": [{"name": "kev-latest", "run": "jaredpalmer/kev-0.8b",
                                     "base": "Qwen/Qwen3.5-0.8B-Base", "temperature": 2.35}]}
        return kev({"grasp_c": 1.0})(path, body)

    srv = stub_server(handler)
    info = SystemOnePolicy(SystemOneClient(srv.url), threshold=0.4).describe()
    assert info["server"]["run"] == "jaredpalmer/kev-0.8b" and info["threshold"] == 0.4
    assert SystemOneClient("http://127.0.0.1:9").server_info() == {}


def test_the_cascade_hands_unsure_decisions_to_the_rule_instead_of_escalating(stub_server):
    from maroc.agents.cascade import CascadePolicy
    from maroc.agents.rule import RulePolicy

    srv = stub_server(kev({"grasp_c": 0.45, "grasp_c_flip": 0.55}))
    sure = CascadePolicy(SystemOnePolicy(SystemOneClient(srv.url)), RulePolicy(), 0.5).decide(dp())
    assert sure.choice == "grasp_c_flip" and not sure.escalate
    unsure = CascadePolicy(SystemOnePolicy(SystemOneClient(srv.url)), RulePolicy(), 0.6).decide(dp())
    assert unsure.choice == "grasp_c" and not unsure.escalate   # the rule's first feasible option
    assert unsure.info["gated"] and unsure.info["fallback_choice"] == "grasp_c"


def test_a_deferred_choice_of_the_rule_is_taken_without_asking_kev(stub_server):
    """With defer={'look_again'}: while the rule wants a closer look, the
    cascade looks again and Kev is not asked; once the rule would grasp,
    the decision goes through the cascade as usual."""
    from maroc.agents.cascade import CascadePolicy
    from maroc.agents.rule import RulePolicy

    def with_look(sigma: float) -> DecisionPoint:
        d = dp()
        d.candidates.insert(2, Candidate("look_again", "look again", params={"sigma_xy": sigma}))
        return d

    srv = stub_server(kev({"grasp_c": 0.1, "grasp_c_flip": 0.9}))
    policy = CascadePolicy(SystemOnePolicy(SystemOneClient(srv.url)), RulePolicy(look_mm=5), 0.5,
                           defer=frozenset({"look_again"}))
    assert policy.name.endswith("+defer:look_again")
    looked = policy.decide(with_look(0.02))
    assert looked.choice == "look_again" and looked.info["deferred_to"] == "rule-look5mm"
    assert srv.requests == []
    grasped = policy.decide(with_look(0.002))
    assert grasped.choice == "grasp_c_flip" and len(srv.requests) == 1
