# NV2-v2.1 Matching Audit

**Date:** 2026-08-28  
**Gate:** `MATCHING_PASS`

## Summary

| Metric | Value |
|---|---:|
| F1/F2 pairs | 20 |
| Group-count match rate | 1.000 |
| Item-set disjoint | 1.000 |

All pairs have identical `features_from_record` (shallow group-count observables).

## Feature status (per pair)

| Feature class | Status |
|---|---|
| `n_working`, `n_pool`, `working_equals_pool`, `k` | MATCHED |
| `head_working`, `tail_working`, `head_pool`, `tail_pool` | MATCHED |
| `utility_floor`, `verify_threshold`, `target_distribution` | MATCHED |
| `initial_tv`, `initial_score_sum` | UNMATCHED_BUT_NECESSARY (item identity → ranking quality) |
| Item IDs in working set | UNMATCHED_BUT_NECESSARY |

Tables: `research/tables/nv2_v21_matching/`
