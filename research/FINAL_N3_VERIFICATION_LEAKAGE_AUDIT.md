# N3 Verification-Necessity Leakage Audit

**Date:** 2026-08-28  
**Corpus:** `/Users/Shared/Het/PhD/FAIR_BENCH/results/challenges/verification_necessity_v3/ml1m/sasrec/scenarios.jsonl`  
**Task:** Predict `verify_necessary` (V2=1, V3=0) from shallow I3-v2 features only.

## V2/V3 counterfactual pairs

| Metric | Value |
|---|---:|
| n scenarios | 24 |
| n pairs | 12 |
| majority balanced accuracy | 0.417 |
| logistic balanced accuracy | 0.417 |
| decision tree balanced accuracy | 0.292 |

## Gate

**LEAKAGE_GATE:** PASS

Shallow metadata cannot distinguish V2 (verify necessary) from V3 (verify unnecessary)
when composition is matched. Agents must reason about verification protocol, not surface cues.

## Interpretation

- V2 and V3 share identical structural metadata (`features_from_record` equality asserted in tests).
- Oracle difference is evaluator-side: `preverified_at_start` is not in agent-visible shallow features.
