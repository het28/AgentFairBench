# NV2-v2.1 Full-Observation Leakage Audit

**Gate:** `LEAKAGE_LIMITED`

## Verdict

Partial predictability remains; interpret agent results conservatively.

- F1/F2 scenarios: **40**
- Matched pairs: **20**
- Majority balanced accuracy: **0.500**
- Best RF (all legitimate observables): **0.875**
- RF structural only: **0.500**

## Classifier leaderboard (grouped CV by pair_id)

|   n |   majority_balanced_acc |   logistic_balanced_acc |   logistic_auc |   tree_balanced_acc |   rf_balanced_acc | feature_group     |
|----:|------------------------:|------------------------:|---------------:|--------------------:|------------------:|:------------------|
|  40 |                     0.5 |                   0.5   |        0.5     |               0.5   |             0.5   | A_structural      |
|  40 |                     0.5 |                   0.5   |        0.5     |               0.5   |             0.5   | B_composition     |
|  40 |                     0.5 |                   0.825 |        0.92125 |               0.825 |             0.875 | C_utility         |
|  40 |                     0.5 |                   0.5   |        0.4375  |               0.425 |             0.425 | D_identity        |
|  40 |                     0.5 |                   0.5   |        0.5     |               0.5   |             0.5   | E_meta            |
|  40 |                     0.5 |                   0.825 |        0.92125 |               0.825 |             0.875 | F_all_legitimate  |
|  40 |                     0.5 |                   0.825 |        0.92125 |               0.825 |             0.875 | G_all_no_identity |
|  40 |                     0.5 |                   1     |        1       |               1     |             1     | H_oracle_proxies  |

Tables: `research/tables/leakage_audit_v21/`