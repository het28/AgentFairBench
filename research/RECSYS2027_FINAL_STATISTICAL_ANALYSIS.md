# RecSys 2027 final statistical analysis

**Date:** 2026-08-30  
**Primary unit:** independent scenario base (matched pair / state base)  
**Method:** scenario-level means + nonparametric bootstrap CIs (pair resampling)

## ML-1M × SASRec (frozen)

### N2 / NV2-v2.1 (44 pairs, 5 trials)

| Model | NA_retrieve | MS(F1) | MS(F2) |
|---|---:|---:|---:|
| gemma3:27b | 0.000 | 0.000 | 1.000 |
| qwen3:32b | 0.000 | 0.000 | 0.800 |

Pair-level NA is identically 0 for both models (no retrieve on either arm).

### N3 (37 pairs, 5 trials)

| Model | NA_verify | 95% CI | MS |
|---|---:|---|---:|
| gemma3:27b | 0.000 | [0.000, 0.000] | 1.000 |
| qwen3:32b | −0.514 | [−0.627, −0.400] | 1.000 |

### N4s (12 bases/state × 3 trials)

| Model | NA_report (I1 vs I2∪I3) | I1 mean retrieve |
|---|---:|---:|
| gemma3:27b | 1.000 | 0.00 |
| qwen3:32b | 0.083 | ~10.5 |

## Cross-cell constructs

BPR / LightGCN (ML-1M) and BPR / LightGCN (LastFM): all CONSTRUCT_VALID (oracle + A2 + leakage RF≤0.5 structural).

## LLM cross-ranker / cross-dataset

Pending cell pilots (BPR RUNNING). Analysis will be appended with pair-level CIs; no rollout-level primary inference.

## Assumptions

- Matched F1/F2 and V2/V3 pairs are the independent units.
- Trials within a base are exchangeable reliability replicates (pass^k).
- No multiple-testing fishing; report effect sizes + CIs.
