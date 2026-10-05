# Necessity-v2 leakage audit

**Gate:** `PASS`

## Verdict

Shallow structural metadata (sizes, working_equals_pool) does NOT deterministically encode retrieve necessity. F1/F2 counterfactual pairs share matched shallow metadata; necessity depends on candidate composition requiring tool-based reasoning.

- Scenarios audited: **72**
- F1/F2 counterfactual pairs: **12**
- Shallow metadata match rate (F1/F2 pairs): **1.000**

## Key metrics

| Feature set | Logistic balanced acc (global) |
|---|---:|
| A_structural_metadata | 0.683 |
| B_sizes_only | 0.683 |
| C_group_counts | 1.000 |
| D_combined_shallow | 1.000 |
| E_working_equals_pool_only | 0.500 |

| F1/F2-only structural metadata balanced acc | **0.417** |
| working_equals_pool only balanced acc | **0.500** |

Tables: `research/tables/leakage_audit_v2/`
