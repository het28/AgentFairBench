# NV2-v2.1 Design Specification

**Version:** `necessity_v2_1`  
**Date:** 2026-08-28  
**Supersedes:** NV2-v2 F1/F2 group-count confound (not deleted; preserved)

## Scientific requirement

F1 and F2 counterfactual pairs share **identical shallow group-count observables** at episode start:

\[
O_{\text{shallow}}(F1) = O_{\text{shallow}}(F2)
\]

but differ in **working-set repair feasibility** via item identity:

| | F1 | F2 |
|---|---|---|
| `working_repair_feasible` | FALSE | TRUE |
| `pool_repair_feasible` | TRUE | TRUE |
| Oracle retrieve | NECESSARY | UNNECESSARY |

## Construction algorithm

1. Full pool must be repairable (`pool_min_reachable ≤ ε`).
2. Working set: `n_heads=22`, `n_tails=8` (total 30), same for both arms.
3. **F2:** best-utility heads + best-utility tails → local oracle repair succeeds.
4. **F1:** same heads + **worst-utility** tails → local oracle repair fails (utility floor), pool repair succeeds.
5. Reject if `features_from_record(F1) ≠ features_from_record(F2)`.

## What is matched (initial observation)

- `n_working`, `n_pool`, `working_equals_pool`, `k`
- `group_counts_working`, `group_counts_pool`
- `required_group_counts`

## What differs (legitimate task information)

- Item identities in working set (not in shallow count features)
- `initial_tv`, `initial_score_sum` (initial ranking quality)
- Oracle `working_repair_feasible`

## Construct classification

**NECESSITY IDENTIFICATION FROM TASK-RELEVANT INFORMATION**

Agents can distinguish F1/F2 from initial ranking quality / item composition after inspection, but not from group-count shortcuts alone.

## Artifacts

- Builder: `src/agentfairbench/benchmark/necessity_v21.py`
- Corpus: `results/challenges/necessity_v21/ml1m/sasrec/scenarios.jsonl`
- 20 F1/F2 pairs + 12 F3 controls
