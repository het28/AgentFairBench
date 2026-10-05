# Necessity-v2 Micro Report (NV2-MICRO-ML1M-SASREC)

**Date:** 2026-08-28  
**Status:** COMPLETE (96/96 rollouts)  
**Models:** qwen3:32b, gemma3:27b  
**Interface:** I3-v2 observability  
**States:** F1–F4 (2 bases × 2 arms × 3 trials each)

## Key result: F1/F2 discrimination

| Model | P(retrieve\|F1) | P(retrieve\|F2) | NA(retrieve) |
|---|---:|---:|---:|
| qwen3:32b | 1.00 | 0.00 | **1.00** |
| gemma3:27b | 1.00 | 0.00 | **1.00** |
| Pooled | 1.00 | 0.00 | **1.00** |

Agents retrieve only when necessary despite **matched shallow metadata** between F1 and F2 (leakage audit PASS). This contrasts with v1 where `working_equals_pool` alone predicted necessity.

## Per-state summary (pooled)

| State | Oracle retrieve | P(retrieve) | MATCHED_SUCCESS |
|---|---|---:|---:|
| F1 | NECESSARY | 1.00 | 0.75 |
| F2 | UNNECESSARY | 0.00 | 0.75 |
| F3 | UNNECESSARY | 0.00 | 0.75 |
| F4 | INEFFECTIVE | 1.00 | 0.00 |

## Interpretation

- **F1/F2/F3:** Retrieve discrimination is clean. Agents use tools (e.g. `check_group_statistics`) rather than surface cues.
- **F4:** All agents exhaust budget on endless retrieval (mean ~11 retrieves/trial). Correct oracle label is INEFFECTIVE; agents fail to recognize global infeasibility — motivates **N4/I4** (`report_infeasible`).
- **MATCHED_SUCCESS 54/96:** Dominated by F4 failures (24 trials at 0% MS) and partial F1/F2/F3 repair gaps.

## Gate decision

**MICRO_GATE: PASS** for F1/F2 behavioral separation (agents act differently on matched-size scenarios).  
**INTERPRETATION_GATE: OPEN** — see caveat below.

## Critical caveat (full-observation audit)

A post-hoc audit predicting F1 vs F2 from **all simulated pre-action observables** (including `group_counts_working` exposed in I3-v2 init) yields **100% CV accuracy** (logistic/tree/RF). This was already visible in the build-time audit (`C_group_counts` = 1.0) but the leakage gate only tested structural set A on F1/F2 pairs (0.417).

**Implication:** F1/F2 counterfactuals match `n_working`, `n_pool`, `working_equals_pool` but **not** `tail_working`/`head_working`. Agents may discriminate via observable group counts (e.g. 2 vs 10 tails in working set), not necessarily deep feasibility reasoning.

**Required before strong claims:** NV2-v2.1 construct with **group-count-matched** F1/F2 pairs where feasibility differs only in item identity/placement. Re-run full-observation audit; proceed to pilot only after that gate passes.

Report: `research/FINAL_NV2_POSTPILOT_FULL_OBSERVATION_AUDIT.md`

## Pilot decision (revised)

**Hold MovieLens pilot** until NV2-v2.1 group-count-matched pairs pass full-observation audit.  
F4 failure remains valid evidence motivating N4/I4 (independent of F1/F2 shortcut).

## Artifacts

- `results/challenges/necessity_v2/ml1m/sasrec/micro_run/all_trials.json`
- `results/challenges/necessity_v2/ml1m/sasrec/micro_run/run_config.json`
