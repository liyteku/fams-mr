# Blueprint Benchmark

Benchmark suite: 10 progressive Chinese + English 3D Duplo assembly tasks (`zh_tower3`, `zh_bridge`, `zh_staggered_wall`, `zh_arch_gate`, `zh_stairs3`, `zh_l_corner`, `zh_skybridge`, `zh_pyramid3`, `en_bridge`, `zh_alt_wall3`) on an `8x8` baseplate (max 4 layers).

Every output is checked by two deterministic layers:
1. **Structural Validator (`maroc_build.blueprint.validator`)**: baseplate bounds, zero overlap, ≥ 2-stud support per upper brick, ≤ 1-stud cantilever overhang, and inside-out SO101 jaw-clearance assembly order (up to 3 repair rounds on validator error).
2. **Objective Semantic Checks (`maroc_build.blueprint.benchmark`)**: layer counts, open-gap spans for bridges/arches/skybridges, straddling wall joints, strictly decreasing stud footprint area for stairs/pyramids, L-corner concavity, and color constraints.

## Live API Results (10/10 Tasks)

| Provider & Model | Structurally Valid | Semantic Pass | 1st-Pass Rate | Avg Latency | Tokens (In / Out) | Total Cost (10 tasks) | Cost / Blueprint |
|---|---:|---:|---:|---:|---:|---:|---:|
| `openrouter:anthropic/claude-haiku-5.5` | **10/10** | **10/10** | **10/10 (100%)** | **6.43 s** | 10,278 / 13,616 | \$0.00784 | ~\$0.00078 (¥0.0057) |
| `openrouter:qwen/qwen4-35b-a3b` | **10/10** | **10/10** | **9/10 (90%)** | **7.75 s** | 7,875 / 22,374 | **\$0.00657** | **~\$0.00066 (¥0.0048)** |
| `deepseek:deepseek-flash` | **10/10** | **10/10** | 8/10 (80%) | 12.14 s | 7,983 / 26,761 | ~¥0.05 | ~¥0.005 |
