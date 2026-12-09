# MAROC

Two to four SO-ARM101 arms that work together on one instruction, in MuJoCo. A language model plans; deterministic code checks every plan before an arm moves; each arm has a small decider that chooses among options code has already checked; and the arms coordinate through a shared bus.

<p align="center"><img src="../docs/site/media/handover.gif" width="480" alt="Arm A lifts a red bar and hands it to arm B in mid-air; B puts it on the plate."></p>

## How it works

| Layer | What it does | Code |
| --- | --- | --- |
| L3 orchestrator | A local LLM (`qwen3.5:4b`, thinking off, through Ollama) writes a flat JSON plan: arm, skill, object, target, pre- and post-conditions, and which steps come after which. | `maroc/orchestrator/` |
| Plan checker | Five gates before a plan runs: structure, a symbolic run (who holds what, reach, zone use), each arm's step order, the goal, and a full MuJoCo dry run. Errors go back to the model for up to three repairs. | `orchestrator/checks.py`, `planner.py` |
| Reviewer | The model writes down only what the instruction asks for; code compares that with the plan. | `orchestrator/review.py` |
| Scheduler | When a draft fails only because of its order, code searches the orders of the same steps for one that passes. | `orchestrator/schedule.py` |
| B4 planner | The model only translates the instruction into requirements; code searches for the plan. Used on the open table and for bricks. | `orchestrator/translate.py` |
| L2 deciders | One per arm, at skill boundaries: look again, which end to hold, where to step aside. Rule, random, Kev (System One), chat LLM, or a cascade of Kev and a rule. | `maroc/agents/` |
| L1 skills | Pick, place, give, take, turn, stack, insert, twist, carry, snap a brick; each returns a result code. | `maroc/skills/` |
| Coordination bus | Blackboard, zone leases, handover handshake, whole-arm collision precheck, space-time reservations, concurrent execution. | `maroc/coord/` |

Success is judged only by the task's own goal predicates, never by what a model claims.

## Tasks

| Task | Arms | What has to happen |
| --- | --- | --- |
| `handover` | 2 | A passes the bar to B in the air over zone H; B puts it on the plate |
| `relay` | 2 | A sets the bar down in zone H; B picks it up and puts it on the plate |
| `distractor` | 2 | A blue block also lies on A's side; only the red bar must go on the plate |
| `blocked` | 2 | A block covers zone H's table, so the bar cannot be relayed through H |
| `slip` | 2 | A's grip fails while it carries the bar over zone H; the plan must be repaired |
| `glare` | 2 | Handover, but how well A sees the bar varies: clear, dim light or strong glare |
| `tape` | 2 | Handover; one end of the bar is taped and A is told which end to hold |
| `tape-glare` | 2 | Both: A sees the bar under varying light and is told which end to hold |
| `stack3` | 3 | Three arms build a three-block tower on a shared pad, bottom block first |
| `relay3`, `relay3w` | 3 | Three arms in a row pass the bar A → B → C, in the air or through the table (`relay3w`: arms 40 cm apart) |
| `swap3` | 3 | A and C swap blocks through zone S, which takes one at a time; B moves its own |
| `shapes3` | 3 | Four blocks of different shapes into a sorter's matching holes |
| `twist2` | 2 | One arm holds a bottle by its handle, the other unscrews the cap |
| `conveyor4` | 4 | Six cubes come along a belt; four arms catch them and sort them into colour bins |
| `carry2` | 2 | Two arms lift a tray by its handles and carry it with a cup on it |
| `lego_bridge` | 3 | A Duplo bridge on a baseplate: two piers, then a 2×4 across them |
| `lego_wall` | 3 | A two-course Duplo wall with staggered joints |

`--task all` runs every task; `--task l3` the five two-arm planning tasks, `l2` `glare` and `tape`, `m3` the three-arm tasks, `lego` the two brick tasks.

## Quick start

Python 3.11+ and [uv](https://docs.astral.sh/uv/) (pip works too). The SO101 model comes from MuJoCo Menagerie at a pinned commit.

```bash
scripts/fetch_assets.sh
```

```bash
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev,video]"
```

Check the setup (simulator and model files; with `--llm-*` options also the LLM server):

```bash
.venv/bin/maroc-doctor
```

Hand-written plans need no model: a serial template, or the oracle (the best plan, as an upper bound), step by step or concurrently:

```bash
.venv/bin/maroc-run --task all --planner oracle --seeds 0-9 --concurrent
```

### With a local LLM

Install [Ollama](https://ollama.com), then start it with flash attention and a quantized KV cache (this fits a 6 GB GPU) and pull the model:

```bash
OLLAMA_KEEP_ALIVE=30m OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve
```

```bash
ollama pull qwen3.5:4b
```

The LLM orchestrator with fresh drafts and the reviewer:

```bash
.venv/bin/maroc-run --task l3 --planner llm --llm-provider ollama --llm-model qwen3.5:4b --llm-think off --llm-samples 4 --llm-review --seeds 0-4 --out runs/l3
```

B4 (the model writes requirements, code plans), here on the brick tasks:

```bash
.venv/bin/maroc-run --task lego --planner translate --llm-provider ollama --llm-model qwen3.5:4b --llm-think off --seeds 0-4 --out runs/lego
```

`--llm-cache <file.sqlite>` keeps every reply, so a rerun of the same requests needs no GPU. `--llm-provider` also takes an OpenAI-compatible server or Claude (`pip install -e ".[claude]"`).

### Per-arm deciders

`--decider` picks the L2 decider: `rule` (default), `random`, `systemone` (Kev), `chat` (an LLM that chooses), or `cascade` (Kev when it is confident, the rule otherwise). Kev needs its own server:

```bash
.venv/bin/maroc-run --task tape --planner template --decider cascade --s1-url http://localhost:8009 --gate 0.91 --rule-look-mm 5 --seeds 0-9 --out runs/tape
```

## The open table

Four arms on two rails around a 3 × 3 grid of zones. Put objects anywhere (cubes, bricks, bars, cans, discs, plates, pads, trays, ten colours), then type one instruction. B4 plans it; reach, collision checks and reservations follow each arm's carriage.

```bash
MUJOCO_GL=egl .venv/bin/python -m maroc.opentable.server --llm-model qwen3.5:4b --think off
```

Then open <http://127.0.0.1:8765>. Drag to turn the view, place things on the top-down map, and type instructions in the chat box. The interface and the planner's replies are in Chinese; instructions in Chinese work best, English is understood too. Without a model (`--llm-model ""`) you can still look around and place things. Use `MUJOCO_GL=glfw` under WSL2 and `osmesa` without a GPU.

## Looking at episodes

Every episode with `--out` writes a trace: `meta.json`, `events.jsonl` (decisions, skills, messages, predicate changes), `frames.npz` and `result.json`.

```bash
.venv/bin/maroc-replay runs/l3/handover/seed_000
```

```bash
MUJOCO_GL=egl .venv/bin/maroc-replay runs/l3/handover/seed_000 --gif handover.gif
```

`--gif` writes captions in Chinese and needs a CJK font; `scripts/render_gifs.py` renders caption-free clips with English corner tags. Other tools: `maroc-compare` (episode-by-episode comparison of runs with a sign test), `maroc-label` (counterfactual labels for decisions), `maroc-kevdata` (Kev training data and gate thresholds), `maroc-score`, `maroc-reviewcheck`, `maroc-cache`.

## Code layout

| Directory | Contents |
| --- | --- |
| `maroc/sim/` | Scene assembly with MjSpec, IK, reach maps, collision precheck, RRT-Connect, rails, Duplo snap physics |
| `maroc/perception/` | Predicates (`holding`, `on`, `in_zone`, `stable`, `reachable`, …) and noisy pose estimates |
| `maroc/skills/` | Scripted skills with structured result codes |
| `maroc/agents/` | Arm agents (candidates and decision points) and deciders |
| `maroc/coord/` | Blackboard, leases, handshake, task graph, executor (step-by-step and concurrent) |
| `maroc/orchestrator/` | Plan format, prompts, checker, reviewer, scheduler, B4, template / oracle / LLM / dialogue planners |
| `maroc/llm/` | Ollama, OpenAI-compatible servers, Claude, scripted replies, reply cache |
| `maroc/opentable/` | The open table: rails, placement of the rails, zero-shot sets, the browser demo |
| `maroc/eval/` | Layouts, tasks, fault injection, paraphrases and the command-line tools |

## Tests

```bash
.venv/bin/python -m pytest -q
```

About 370 tests, including fingerprints of 72 recorded episodes that flag any change in the simulator or the skills (`tests/test_fingerprint.py`).
