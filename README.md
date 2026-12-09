# FAMS-MR

Language models that plan for teams of low-cost robot arms. One sentence goes in; two to four [SO-ARM101](https://github.com/TheRobotStudio/SO-ARM100) arms carry it out together. Everything runs in the [MuJoCo](https://mujoco.org) physics simulator.

<p align="center"><img src="docs/site/media/opentable.gif" width="560" alt="Four SO101 arms on two rails work on one table at the same time, each moving a different object."></p>

The design rule throughout: **the language model decides what should happen, and deterministic code decides whether it is safe and possible.** The model writes the plan (or only the requirements); code checks it symbolically and in a full physics dry run before any arm moves, small per-arm models choose only among options code has already checked, and the arms coordinate through a shared bus instead of talking to each other.

This repository holds two projects:

| Directory | What it is |
| --- | --- |
| [`maroc/`](maroc/) | **MAROC**: two to four arms on 18 tasks (handovers, relays, towers, a shape sorter, unscrewing a cap, a conveyor, carrying a tray, Duplo bricks), an open table with arms on rails that takes instructions zero-shot, and a browser demo. The planner is a local 4B model (`qwen3.5:4b` through Ollama). |
| [`maroc-build/`](maroc-build/) | **MAROC-Build**: an edge-first rewrite of brick assembly. One LLM call turns an instruction into a 3D brick blueprint that a validator checks; four arms then pick the bricks they need off an endless random conveyor and snap them onto a baseplate, at 50 Hz with no LLM calls. |

A one-page tour with all the clips is in [`docs/site/index.html`](docs/site/index.html) (open it in a browser).

## Results

All numbers are from simulation. Seeds are random layouts; "fresh" seeds were not used while developing the method they test.

| | Result |
| --- | --- |
| Two-arm tasks, 4B planner with drafts and a reviewer, fresh seeds | **249/250** strict successes |
| Three-arm tasks, adding checks, repair and a code scheduler to the 4B planner | 24 → **120** of 150 |
| Per-arm deciders on glare and tape (cascade of Kev and a rule), fresh seeds | **100/100** and **77/77** |
| Concurrent execution against step-by-step, same plans, 12 tasks | **2–39 %** less time |
| Open table, zero-shot instructions (the LLM translates, code plans) | **11/11** main set, **6/8** hard set |
| Duplo bridge and wall, three arms, hand-written plans, fresh seeds | **30/30** each |
| MAROC-Build blueprints, 10 Chinese and English build tasks | **10/10** valid for each of three cloud models |
| MAROC-Build bridge demo on the endless conveyor | 3/3 bricks seated, 104.2 s simulated |

## Clips

| | |
| --- | --- |
| <img src="docs/site/media/stack3.gif" width="400" alt="Three arms build a three-block tower."><br>`stack3`: three arms build a big-middle-small tower; each arrives as the previous one clears the pad. | <img src="docs/site/media/twist2.gif" width="400" alt="One arm holds a bottle while the other unscrews its cap."><br>`twist2`: one arm turns the bottle back by its handle while the other unscrews the cap. |
| <img src="docs/site/media/conveyor4.gif" width="400" alt="Four arms sort cubes from a moving belt into bins."><br>`conveyor4`: four arms take cubes off a moving belt and sort them by colour. | <img src="docs/site/media/carry2.gif" width="400" alt="Two arms carry a tray with a cup."><br>`carry2`: two arms lift and carry a tray with a cup on a shared clock. |
| <img src="docs/site/media/lego-bridge.gif" width="400" alt="Three arms build a Duplo bridge."><br>`lego_bridge`: two piers pressed on at once, then the deck across. | <img src="docs/site/media/maroc-build.gif" width="400" alt="MAROC-Build: four arms build a bridge from conveyor bricks."><br>MAROC-Build: bricks caught off the conveyor become a bridge. |

## Getting started

Each project installs on its own (Python 3.11+, [uv](https://docs.astral.sh/uv/) or pip) and fetches the SO101 model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0) at a pinned commit:

```bash
cd maroc && scripts/fetch_assets.sh && uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev,video]"
```

```bash
.venv/bin/maroc-run --task all --planner oracle --seeds 0-9 --concurrent
```

See [`maroc/README.md`](maroc/README.md) and [`maroc-build/README.md`](maroc-build/README.md) for the planners, the LLM setup and the demos.

## Hardware

- Arms: SO-ARM101 (5 degrees of freedom and a gripper), simulated with the Menagerie `robotstudio_so101` model.
- Development machine: a laptop with an RTX 3060 (6 GB), WSL2, Ollama for the local model.
