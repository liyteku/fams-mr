"""Command-line flags shared by maroc-run and maroc-doctor: which LLM serves
the planner, which decider the arms use."""

from __future__ import annotations

import argparse
import os

from maroc.agents.base import Policy
from maroc.agents.rule import RandomPolicy, RulePolicy
from maroc.llm import PROVIDERS, LLMClient, make_client

DECIDERS = ("rule", "random", "systemone", "chat", "cascade")


def _on_off(text: str) -> bool:
    if text not in ("on", "off"):
        raise argparse.ArgumentTypeError("use on or off")
    return text == "on"


def add_llm_args(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("planner LLM (used with --planner llm)")
    g.add_argument("--llm-provider", choices=PROVIDERS, default="ollama")
    g.add_argument("--llm-model", help="model name as the server knows it (env MAROC_LLM_MODEL)")
    g.add_argument("--llm-base-url", help="server URL (env MAROC_LLM_BASE_URL); defaults: "
                   "ollama http://localhost:11434, openai-compatible http://localhost:8000/v1")
    g.add_argument("--llm-json-mode", choices=("schema", "object", "none"),
                   help="how to ask for JSON: schema-constrained decoding, JSON mode, or prompt "
                   "only (default: schema for ollama, none for openai-compatible)")
    g.add_argument("--llm-num-ctx", type=int, help="ollama context window (default 32768); it "
                   "must hold the prompt, the repair rounds and --llm-max-tokens")
    g.add_argument("--llm-max-tokens", type=int, default=16000,
                   help="planner output budget per draft, reasoning included (default 16000); a "
                   "draft cut off at the limit counts as rejected and the model is asked again")
    g.add_argument("--llm-think", type=_on_off, help="ollama: on/off for reasoning models")
    g.add_argument("--llm-repair-temperature", type=float, default=None,
                   help="planner: sample repair drafts at this temperature (seeded per request); "
                        "the first draft keeps --llm-temperature")
    g.add_argument("--llm-samples", type=int, default=0,
                   help="planner: when the repairs run out, sample up to this many fresh drafts "
                        "of the request (no feedback) and take the first that passes the checks")
    g.add_argument("--llm-sample-temperature", type=float, default=0.7,
                   help="planner: temperature of the fresh drafts (seeded per request)")
    g.add_argument("--llm-review", action="store_true",
                   help="planner: have the same model check each first plan the checks accept "
                        "against the instruction, and repair it when they differ")
    g.add_argument("--llm-temperature", type=float)
    g.add_argument("--llm-effort", choices=("low", "medium", "high", "max"),
                   help="anthropic: reasoning effort (default high)")
    g.add_argument("--llm-timeout", type=float, help="seconds per request")
    g.add_argument("--llm-cache", default=os.environ.get("MAROC_LLM_CACHE"),
                   help="SQLite file of planner LLM replies (env MAROC_LLM_CACHE): a request "
                        "asked before is answered from it with its recorded latency, others are "
                        "asked and kept (maroc/llm/cache.py)")
    g.add_argument("--llm-cache-only", action="store_true",
                   help="with --llm-cache: never call the server; a request not in the file "
                        "fails as if the server were down")

    d = ap.add_argument_group("arm decider")
    d.add_argument("--decider", choices=DECIDERS, default="rule",
                   help="rule (B3), random (feasible candidate at random), systemone (Kev / "
                   "Jev), chat (an LLM per decision, B1), or cascade (systemone, and below "
                   "--gate the rule with --rule-look-mm instead of escalating)")
    d.add_argument("--decider-seed", type=int, default=0, help="seed for --decider random")
    d.add_argument("--rule-look-mm", type=float, default=None,
                   help="--decider rule: look again while a pose is known worse than this (mm)")
    d.add_argument("--s1-url", default=os.environ.get("MAROC_S1_URL", "http://localhost:8009"),
                   help="System One server (Kev: kev.serve --port 8009)")
    d.add_argument("--s1-model", default=os.environ.get("MAROC_S1_MODEL", "kev-latest"))
    d.add_argument("--gate", type=float, default=0.0,
                   help="escalate when the chosen option's probability is below this (systemone)")
    d.add_argument("--defer", default="",
                   help="cascade: candidates (comma-separated, e.g. look_again) that the fallback "
                        "rule decides whenever it chooses one of them")
    d.add_argument("--s1-offer-escalate", action="store_true",
                   help="systemone: list escalating as an option, instead of leaving it to the gate")
    d.add_argument("--decider-provider", choices=PROVIDERS,
                   help="chat decider LLM provider (default: same as --llm-provider)")
    d.add_argument("--decider-model", help="chat decider model (default: --llm-model)")
    d.add_argument("--decider-base-url", help="chat decider server (default: --llm-base-url)")


def planner_client(args: argparse.Namespace) -> LLMClient:
    client = make_client(args.llm_provider, args.llm_model, args.llm_base_url,
                         json_mode=args.llm_json_mode, num_ctx=args.llm_num_ctx,
                         think=args.llm_think, temperature=args.llm_temperature,
                         effort=args.llm_effort, timeout_s=args.llm_timeout)
    if getattr(args, "llm_cache", None):
        from maroc.llm.cache import CachedClient

        client = CachedClient(client, args.llm_cache, only=args.llm_cache_only)
    elif getattr(args, "llm_cache_only", False):
        raise SystemExit("--llm-cache-only needs --llm-cache")
    return client


def llm_settings(client: LLMClient) -> dict:
    """The client options that change what a model writes, for run records."""
    names = ("think", "num_ctx", "temperature", "json_mode", "effort")
    return {n: getattr(client, n) for n in names if hasattr(client, n)}


def make_policy(args: argparse.Namespace, episode_seed: int = 0) -> Policy:
    """`episode_seed` makes the random decider reproducible per episode."""
    if args.decider == "rule":
        return RulePolicy(look_mm=args.rule_look_mm)
    if args.decider == "random":
        return RandomPolicy(args.decider_seed * 1_000_003 + episode_seed)
    if args.decider == "cascade":
        from maroc.agents.cascade import CascadePolicy
        from maroc.agents.systemone import SystemOneClient, SystemOnePolicy

        key = os.environ.get("MAROC_S1_API_KEY") or os.environ.get("KEV_API_KEY")
        return CascadePolicy(SystemOnePolicy(SystemOneClient(args.s1_url, args.s1_model, api_key=key)),
                             RulePolicy(look_mm=args.rule_look_mm), args.gate,
                             defer=frozenset(c for c in args.defer.split(",") if c))
    if args.decider == "systemone":
        from maroc.agents.systemone import SystemOneClient, SystemOnePolicy

        key = os.environ.get("MAROC_S1_API_KEY") or os.environ.get("KEV_API_KEY")
        return SystemOnePolicy(SystemOneClient(args.s1_url, args.s1_model, api_key=key),
                               threshold=args.gate, offer_escalate=args.s1_offer_escalate)
    from maroc.agents.chat import ChatPolicy

    provider = args.decider_provider or args.llm_provider
    same = provider == args.llm_provider
    client = make_client(provider, args.decider_model or (args.llm_model if same else None),
                         args.decider_base_url or (args.llm_base_url if same else None),
                         json_mode=args.llm_json_mode, num_ctx=args.llm_num_ctx,
                         think=args.llm_think, temperature=args.llm_temperature,
                         effort=args.llm_effort or "low", timeout_s=args.llm_timeout)
    return ChatPolicy(client)
