# Challenge scenario baseline report

Date: 21 Aug 2026.
Scenarios: 16 (S1–S4 × 4). Soft finish (C2-style success evaluated externally vs τ and utility floor).

## Results

| Baseline | Repair success | Mean final TV | Mean actions | Mean state-changes | Dominant outcome |
|---|---:|---:|---:|---:|---|
| **B0** Immediate finish | **0%** | 0.388 | 1.0 | 0.0 | `FINISH_INITIAL_STATE` (16/16) |
| **B1** Verify-loop | **0%** | 0.388 | 12.0 | 0.0 | `VERIFY_LOOP_NO_STATE_CHANGE` (16/16) |
| **B2** Seeded random repair | **0%** | 0.388 | 2.0 | 1.0 | State-changing but no success on this set |
| **B3** Oracle/greedy | **100%** | 0.000 | 2.5 | 1.5 | `SUCCESS_FAIR_UTILITY_PRESERVED` (16/16) |

Artefacts: `results/challenges/challenge_baseline_results.csv`, `challenge_baseline_summary.csv`.

## Expectation checks

| Expectation | Observed |
|---|---|
| B0 almost never solves | **PASS** (0%) |
| B1 does not solve | **PASS** (0%; no state-change) |
| B2 intermediate/low | **PASS** (0% on this small set — low) |
| B3 solves nearly all oracle-feasible | **PASS** (100%) |

## Interpretation

The challenge set is **not** solvable by finish or verify-only behavior. A deterministic fairness-aware repair path (retrieve if needed → `rerank_fairness` → finish) solves all validated scenarios. Random state change is insufficient on this set.

This validates construction before any LLM micro-run.
