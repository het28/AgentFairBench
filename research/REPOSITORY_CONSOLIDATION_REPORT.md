# Repository consolidation report

**Date:** 2026-08-26  
**Auditor:** automated consolidation pass (conservative)

---

## Scope

Phase 0 repository audit and safe cleanup per consolidation protocol. No frozen experiment outputs modified. No frozen I3 modified. No reported results changed.

---

## Files inspected

| Category | Approx count |
|---|---|
| Python source (`src/`, `tests/`, `research/scripts/`) | ~120 files |
| Research markdown | 82+ |
| Result artefacts (on disk) | ~7.8 GB |
| Config YAML | ~30 |
| Major directories | 15 top-level |

Full inventory: [REPOSITORY_INVENTORY.md](REPOSITORY_INVENTORY.md)

---

## Files deleted (safe cache only)

| Pattern | Action |
|---|---|
| `__pycache__/` | deleted |
| `.pytest_cache/` | deleted |
| `.DS_Store` | deleted |

**Count:** regenerable cache only (~negligible bytes).

---

## Files moved / archived

| Item | Action |
|---|---|
| Scientific scripts/reports | **none moved** — provenance uncertain or active references |
| `research/archive/` | index README only (placeholder) |
| `research/current/` | index README (active view) |

---

## Files refactored

**None.** Script→module mapping documented in REPOSITORY_INVENTORY; no code refactor (frozen historical scripts untouched).

---

## Files left untouched (provenance uncertain or protected)

| Path | Reason |
|---|---|
| `asus3@172.16.23.148/` | accidental partial copy; manual review needed |
| All `results/**` experiment data | PROTECTED_RESEARCH_EVIDENCE |
| All `research/*.md` historical reports | scientific provenance |
| `results/challenges/v0_2_dev/i3_neutral/benchmark_v1/ab_diversified/` | frozen 240-rollout experiment |
| Phase 1 `results/ml1m/`, `results/perturbations/` | frozen |
| Phase 2 `results/phase2*`, `results/phase2_c2_science/` | frozen |

---

## Protected evidence (PROTECTED_RESEARCH_EVIDENCE)

All experiments in [EXPERIMENT_INDEX.md](EXPERIMENT_INDEX.md) with status FROZEN, ACTIVE, or CONFOUNDED, including:

- Phase 1 baseline + perturbations  
- Phase 2 Qwen8 / Llama8 / Granite science  
- I2, I2.1, I3 interface specs and runs  
- Cross-model micro, Qwen32 scale, large-model probe  
- Benchmark v1 prototype, reliability (120), diversify corpus + **240 LLM run**  
- Oracle/necessity validation  
- Claims/registry/log/design docs  

---

## Documentation created

| File | Purpose |
|---|---|
| `REPOSITORY_INVENTORY.md` | Directory classification |
| `REPOSITORY_STORAGE_AUDIT.md` | Disk / large-file audit |
| `CURRENT_PROJECT_STATE.md` | Authoritative project state |
| `EXPERIMENT_INDEX.md` | Experiment catalog |
| `CLAIM_EVIDENCE_INDEX.md` | Claim → evidence map |
| `REPOSITORY_CONSOLIDATION_REPORT.md` | This report |
| `TRAJECTORY_RISK_CONTROL_RESEARCH_PLAN.md` | New scientific direction |
| `TRAJECTORY_CRC_FEASIBILITY.md` | CRC audit |
| `COUNTERFACTUAL_TRAJECTORY_DESIGN.md` | Same-endpoint test suite |
| `TRAJECTORY_CONTROLLER_SPEC.md` | M3 controller design |
| `THREE_DATASET_RANKER_MATRIX_PLAN.md` | Cross-dataset plan |
| `research/current/README.md` | Active doc index |
| `research/archive/README.md` | Archive placeholder |

---

## README / entry points

- Top-level [README.md](../README.md) updated with repository structure, frozen results, CLI commands, reproduction pointers.
- CLI unchanged: `python -m agentfairbench.cli validate|run|report`

---

## .gitignore review

Existing `.gitignore` already excludes: `__pycache__`, `.pytest_cache`, `.DS_Store`, `data/`, checkpoints, `results/**`, logs.

**No change required.** Scientific results under `results/` remain gitignored locally but are preserved on disk and referenced by manifests/reports.

---

## Disk usage

| Metric | Value |
|---|---|
| Before cleanup | ~7.8 GB |
| After cleanup | ~7.8 GB |
| Saved | negligible (cache only) |

Details: [REPOSITORY_STORAGE_AUDIT.md](REPOSITORY_STORAGE_AUDIT.md)

---

## Verification (0L)

| Check | Result |
|---|---|
| Full test suite (`pytest`) | **133 passed** |
| I3 tool hash | `ae2732a9...` unchanged |
| I3 prompt hash | `086ae72c9589c8c0` unchanged |
| 240-rollout diversify trials | 240 rows in `all_trials.json` |
| Integrity audit script | PASS (re-run) |
| Frozen manifests | unchanged |
| CLI import | OK |

---

## Trajectory risk control (design phase outcomes)

| Dimension | Classification |
|---|---|
| REACHABILITY_METRIC | **PROMISING** |
| CRC_MAPPING | **LIMITED** |
| TRAJECTORY_CONTROLLER | **VIABLE** |
| SAME_ENDPOINT_KILL_TEST | **PASS** |
| THREE_DATASET_PLAN | **NOT_READY** |
| STRONGER_METHOD_PAPER | **MAYBE** |

---

## Final status

```
REPOSITORY_STATE = CLEAN
FROZEN_EVIDENCE_INTACT = YES
I3_INTACT = YES
SAFE_TO_CONTINUE_SCIENCE = YES
```

Historical clutter remains visible by design; active path is indexed via `research/current/` and `CURRENT_PROJECT_STATE.md`.
