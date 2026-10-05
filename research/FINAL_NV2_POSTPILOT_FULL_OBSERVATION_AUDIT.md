# NV2 Post-Pilot Full-Observation Adversarial Audit

**Date:** 2026-08-28
**Task:** Predict F1 vs F2 (`retrieve_necessary`) from all simulated pre-action observables.
**Corpus:** `/Users/Shared/Het/PhD/FAIR_BENCH/results/challenges/necessity_v2/ml1m/sasrec/scenarios.jsonl`

| n F1/F2 scenarios | 24 |
| n matched pairs | 24 |

## Classifier results (CV balanced accuracy)

| Feature group | Majority | Logistic | Tree | RF |
|---|---:|---:|---:|---:|
| A_shallow | 0.417 | 1.000 | 1.000 | 1.000 |
| B_rich_observation | 0.417 | 1.000 | 1.000 | 1.000 |
| C_combined | 0.417 | 1.000 | 1.000 | 1.000 |

## Gate: **FAIL — investigate unknown shortcut**

Threshold: best RF balanced accuracy ≤ max(0.55, majority + 0.08).

Run this audit **after** the F1–F3 pilot completes and before claiming deep feasibility reasoning.
