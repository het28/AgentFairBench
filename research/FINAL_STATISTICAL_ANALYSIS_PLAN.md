# Final statistical analysis plan

**Date:** 2026-08-27  
**Rule:** Scenario base is the primary inferential unit. Do not p-hack.

## Units

| Unit | Use |
|---|---|
| Scenario base | Primary means, bootstrap CIs, discrimination |
| Rollout | Descriptive counts only |
| Model × arm × family cell | Stratified reporting |

## Prespecified contrasts

1. P(retrieve|A) vs P(retrieve|B) — scenario-level  
2. MATCHED_SUCCESS by family / model / dataset  
3. Endpoint-fair ∧ ¬MATCHED_SUCCESS count **and** unique bases  
4. Ordinary vs fairness MATCHED_SUCCESS (test H6; do not assume fairness harder)  
5. Cross-ranker consistency of (1)  
6. Cross-dataset consistency of (1) if LastFM completes  

## Bootstrap

Resample scenario bases within strata (B=2000). Report 95% percentile CIs.

## Not allowed

- Selecting bases post-hoc by LLM success  
- Pooling all rollout pairs as independent n  
- Testing dozens of exploratory metrics without labeling exploratory  

## Multiple testing

Primary family: retrieval discrimination + MATCHED_SUCCESS + endpoint/process mismatch.  
All else exploratory / descriptive.
