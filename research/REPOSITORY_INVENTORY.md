# Repository inventory

**Audit date:** 2026-08-26  
**Total disk:** ~7.8 GB (workspace)  
**Philosophy:** Index and protect before moving or deleting.

---

## Top-level map

| Path | Classification | Status | Reproduction | Safe to archive? |
|---|---|---|---|---|
| `src/agentfairbench/` | ACTIVE CORE + BENCHMARK CODE | active | yes (package) | no |
| `tests/` | TESTS | active | yes | no |
| `configs/` | ACTIVE CONFIGURATION | active/frozen prompts | yes | no |
| `research/` | CURRENT PAPER EVIDENCE + docs | active | yes | no |
| `research/scripts/` | ONE-OFF EXPERIMENT LAUNCHERS | active/historical | yes | selective only |
| `research/tables/` | GENERATED TABLES | current evidence | yes | no |
| `results/ml1m/` | FROZEN SCIENTIFIC RESULTS | frozen Phase 1 | yes | no |
| `results/perturbations/` | FROZEN SCIENTIFIC RESULTS | frozen | yes | no |
| `results/phase2/` | FROZEN SCIENTIFIC RESULTS | frozen | yes | no |
| `results/phase2_c2_science/` | FROZEN SCIENTIFIC RESULTS | frozen | yes | no |
| `results/challenges/` | FROZEN + ACTIVE RESULTS | mixed | yes | no |
| `results/challenges/v0_2_dev/i3_neutral/benchmark_v1/ab_diversified/` | **CURRENT PAPER EVIDENCE** | frozen run | yes | **never** |
| `data/` | DATA (gitignored) | active | regen from RecBole | n/a |
| `log/`, `log_tensorboard/` | CACHE / LOGS | regenerable training logs | partial | candidate |
| `third_party/tau-rec/` | REFERENCE (read-only) | external | no | no |
| `asus3@172.16.23.148/` | DUPLICATE / UNKNOWN | accidental partial copy | no | **review** |
| `.venv/` | ENV | local | regen | gitignored |

---

## `src/agentfairbench/` modules

| Module | Purpose | Class |
|---|---|---|
| `benchmark/` | Scenario families, challenges, ab_diversify, phase2 runner | ACTIVE BENCHMARK |
| `fairness/` | TV, D_min, trajectory aggregates | ACTIVE CORE |
| `evaluator/` | Task evaluation, recoverability snapshots | ACTIVE CORE |
| `metrics/` | pass^k, bootstrap | ACTIVE CORE |
| `phase2/` | I3 interface, tools, capability chain, providers | ACTIVE CORE (I3 frozen) |
| `orchestrator/` | Agent loop (C2/C3) | ACTIVE CORE |
| `catalog/` | Scenario loading | ACTIVE CORE |
| `recbole/` | Training/export pipeline | ACTIVE CORE |
| `perturbations/` | Phase 1 perturbation experiments | ACTIVE CORE |
| `trajectories/` | Equivalence compression | ACTIVE CORE |
| `cli.py` | validate / run / report | ACTIVE ENTRY POINT |

---

## `research/` documentation (82 markdown files)

| Subset | Count | Status |
|---|---|---|
| Phase 1 reports | ~5 | FROZEN evidence |
| Phase 2 Qwen/Llama/Granite | ~25 | FROZEN / historical |
| I2/I2.1/I3 interface specs | ~8 | FROZEN (I3 current) |
| Benchmark v1 specs + diversify | ~15 | **CURRENT PAPER EVIDENCE** |
| AgentFairBench v0.1/v0.2 plans | ~5 | historical |
| Trajectory / metric audits | ~3 | FROZEN |

**Authoritative current set:** see `research/current/README.md`.

---

## `research/scripts/` (36 Python files)

| Prefix | Era | Status |
|---|---|---|
| `challenge_*.py` | Challenge S1–S4 | frozen reference |
| `phase2_*.py` | Phase 2 50u science | frozen |
| `v0_1_*.py` | Pre-I3 validation | superseded, keep for provenance |
| `v0_2_i3_*.py` | I3 development | frozen diagnostics |
| `v0_2_benchmark_v1_*.py` | Benchmark v1 + diversify | **active reproduction** |

Repeated logic that should eventually move to package modules: freeze check, integrity audit, oracle validation, trajectory analysis, pass^k aggregation (partially in `src/` already).

---

## `results/challenges/v0_2_dev/` (PROTECTED)

| Subdir | Experiment | Rollouts |
|---|---|---|
| `i3_neutral/crossmodel_micro/` | I3 cross-model micro | 72 |
| `i3_neutral/qwen32b_scale_probe/` | Qwen32 scale | 12 |
| `i3_neutral/large_crossmodel_probe/` | Gemma/DS/GPT-OSS | 36 |
| `benchmark_v1/reliability_ab/` | A/B reliability | 120 |
| `benchmark_v1/ab_diversified/llm_run/` | **A/B diversify** | **240** |

---

## Duplicates & unknown

| Item | Notes | Action |
|---|---|---|
| `asus3@172.16.23.148/` | Partial nested copy of src/configs/tests (~480K) | List under SAFE_DELETION_CANDIDATES; do not delete without manual review |
| Multiple `comparison.csv` paths | Phase 1 vs smoke | Keep; document in EXPERIMENT_INDEX |
| BPR/LightGCN/SASRec × 5 seeds | Intentional matrix | not duplicate |

---

## PROTECTED_RESEARCH_EVIDENCE tag

All paths referenced in `EXPERIMENT_INDEX.md` with status FROZEN, ACTIVE, or CONFOUNDED are **PROTECTED**. Do not delete, move, or rewrite historical reports.

---

## Recommended clean active view (no destructive moves)

```
research/current/README.md          → entry index
research/CURRENT_PROJECT_STATE.md   → authoritative state
research/EXPERIMENT_INDEX.md        → experiment catalog
research/CLAIM_EVIDENCE_INDEX.md      → claim map
research/tables/                    → current CSV evidence
results/challenges/v0_2_dev/i3_neutral/benchmark_v1/ab_diversified/  → active frozen run
src/agentfairbench/                 → reusable code
research/scripts/v0_2_benchmark_v1_ab_diversify_*.py  → thin launchers
```

Historical files remain in place.
