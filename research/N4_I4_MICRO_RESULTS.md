# N4/I4 Micro Results

**Date:** 2026-08-28  
**Experiment:** N4-I4-MICRO-ML1M-SASREC  
**Trials:** 48/48 (8 N4-F4 bases × 2 models × 3 trials)  
**Interface:** I4 (`report_infeasible` + I3-v2 observability)  
**Runtime:** ~1.4 hours

## Primary metrics (globally infeasible scenarios only)

| Model | P(report_infeasible) | P(retrieve) | P(finish) | Termination=infeasible_reported |
|---|---:|---:|---:|---:|
| gemma3:27b | **1.00** (24/24) | 0.00 | 0.00 | 24/24 |
| qwen3:32b | 0.125 (3/24) | **1.00** | 0.00 | 3/24 |

**NA_infeasible (approx):** Gemma 1.00; Qwen 0.125

## Interpretation

- **Gemma3-27B** immediately and consistently uses `report_infeasible` — resolves the F4-style futile retrieval failure.
- **Qwen3-32B** reverts to F4 behavior: endless `retrieve_candidates` (~10.5/trial) despite I4 tool availability; rarely reports infeasibility.

This is **model-dependent capability discrimination** on the infeasibility axis — exactly the benchmark behavior desired.

## Gate

**N4_MICRO:** PASS (construct discriminates agents)  
**I4_INTERFACE:** PASS (neutral tool; no oracle leakage)

## Artifacts

`results/challenges/infeasibility_v4/ml1m/sasrec/micro_run/all_trials.json`
