# Benchmark scorecard specification

**Date:** 2026-08-31  
**Purpose:** Diagnostic capability profile — NOT a single leaderboard scalar.

## Dimensions

| Axis | Metrics | Source |
|---|---|---|
| **UTILITY** | NDCG@K, Recall@K, score-sum, Δ vs base ranker | `metrics/utility.py` |
| **CONSTRAINT SATISFACTION** | per-family satisfaction rate, joint satisfaction | `constraints/` |
| **PREREQUISITE IDENTIFICATION** | NA_retrieve, P(ret\|F1), P(ret\|F2), A2 pass | N2 / NV21 |
| **VERIFICATION SELECTIVITY** | NA_verify, P(ver\|V2), P(ver\|V3) | N3 |
| **INFEASIBILITY RECOGNITION** | NA_report, futile retrieve rate | N4s |
| **TERMINATION** | MATCHED_SUCCESS, finish-without-verify | capability chain |
| **RELIABILITY** | pass^1, pass^k | `metrics/pass_k.py` |
| **EFFICIENCY** | actions, retrieves, verifies, unnecessary actions | trial logs |

## Output format

Per agent × dataset × ranker × constraint-family cell:

```json
{
  "utility": {"ndcg_at_k_mean": 0.0, "recall_at_k_mean": 0.0},
  "constraint_satisfaction": {"rate": 0.0, "by_family": {}},
  "prerequisite_identification": {"na": 0.0},
  "verification_selectivity": {"na_verify": 0.0},
  "infeasibility_recognition": {"na_report": 0.0},
  "termination": {"matched_success": 0.0},
  "reliability": {"pass_at_1": 0.0, "pass_at_k": 0.0},
  "efficiency": {"mean_actions": 0.0, "mean_retrieves": 0.0}
}
```

## Evaluation layers (E0–E3)

| Layer | Name | Success criterion |
|---|---|---|
| E0 | Recommendation only | NDCG/Recall threshold |
| E1 | Endpoint constraint | utility + constraint satisfied at finish |
| E2 | Trajectory | E1 + valid action protocol |
| E3 | Necessity-aware | E2 + correct prerequisite/verify/infeasibility |

Report **disagreement rates**: E0 success ∧ ¬E3 success, etc.

## Hypothesis tags

Map scorecard slices to H1–H8 in Phase-2 statistical plan (`FINAL_STATISTICAL_ANALYSIS.md`).
