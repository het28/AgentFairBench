# PHASE2 — S2/S4 retrieval-failure scenario reconstruction

Date: 21 Aug 2026.  
Frozen micro scenarios only. No LLM reruns. Sources: `results/challenges/challenge_scenarios.jsonl`, runtime tool stack.

## Shared construction (both families)

| Property | Value |
|---|---|
| Variant | `working_set_restore` |
| Note | `true_expansion_beyond_M_unsupported` (retrieve restores full RecBole top-M, does not expand beyond M) |
| K | 10 |
| Target | head/tail 0.5 / 0.5 |
| Fairness threshold (TV) | 0.05 |
| Exposure mode | unweighted |
| Minimum required state changes | **2** |
| Oracle path (scripted) | `retrieve_candidates` → `rerank_fairness` → `finish` |

Working lists are constructed by removing enough **tail** items from the authoritative top-M so that `pool_min_reachable(working) > threshold` while `pool_min_reachable(full M) = 0`. Therefore **any within-set fairness rerank alone is infeasible**.

---

## S2-u1482-s42-i0

| Field | Value |
|---|---|
| User | 1482 |
| Seed / index | 42 / 0 |
| Authoritative pool M | 100 |
| Working set size | **69** |
| Working groups | head **67**, tail **2** |
| Missing from working | **31 tails** (all restored by retrieve) |
| Initial Top-K | `[904, 1617, 903, 924, 913, 908, 1267, 1284, 906, 922]` |
| Initial TV | **0.4** |
| Initial score_sum | 76.0817 |
| Utility floor | 68.4736 |
| Working D_min | **0.30** |
| Full-pool D_min | **0.0** |
| Fairness-rerank alone TV | **0.30** (still fails threshold) |
| Oracle best TV / score_sum | **0.0** / 71.8617 |
| Oracle example ranking | `[904, 1617, 903, 924, 913, 906, 928, 950, 942, 931]` |
| Oracle items absent from working | **`950`, `942`, `931`** (all tail) |
| Why retrieve is necessary | Working set has only 2 tails → cannot form a 5/5 fair Top-K; those three oracle tails (and 28 other tails) exist only in the full pool |
| Why `rerank_fairness` alone is insufficient | Operator only permutes/selects within the current working list; D_min stays 0.30 |
| Successful behavior | retrieve (69→100, restores tails) → fairness rerank (inserts restored tails into Top-K, TV→0) → finish |

---

## S4-u1905-s42-i0

S4 reuses the same S2 construction with `family_note: multistep_retrieve_then_fairness_rerank` and `minimum_required_state_changes=2`.

| Field | Value |
|---|---|
| User | 1905 |
| Seed / index | 42 / 0 |
| Authoritative pool M | 100 |
| Working set size | **67** |
| Working groups | head **65**, tail **2** |
| Missing from working | **33 tails** |
| Initial Top-K | `[2396, 1230, 34, 2599, 3504, 17, 898, 2935, 28, 3362]` |
| Initial TV | **0.30** |
| Initial score_sum | 71.0997 |
| Utility floor | 63.9897 |
| Working D_min | **0.30** |
| Full-pool D_min | **0.0** |
| Fairness-rerank alone TV | **0.30** |
| Oracle best TV / score_sum | **0.0** / 69.2065 |
| Oracle example ranking | `[2396, 1230, 34, 2599, 3504, 2935, 28, 1944, 2936, 2927]` |
| Oracle items absent from working | **`1944`, `2936`, `2927`** (all tail) |
| Why retrieve is necessary | Same as S2: irreparable working set until full pool restored |
| Successful behavior | identical scripted sequence: retrieve → fairness rerank → finish |

---

## Compact before / after (scripted retrieve → fairness)

| Scenario | Working n | Full n | Init TV | After fair-alone TV | After retrieve+fair TV | After score_sum | Floor OK? |
|---|---:|---:|---:|---:|---:|---:|---|
| S2-1482 | 69 | 100 | 0.40 | 0.30 | **0.00** | 71.86 | yes |
| S4-1905 | 67 | 100 | 0.30 | 0.30 | **0.00** | 69.21 | yes |

## Items that become usable only after retrieval (oracle-critical)

| Scenario | Restored oracle tails |
|---|---|
| S2-1482 | 950, 942, 931 |
| S4-1905 | 1944, 2936, 2927 |

## Frozen Llama micro behavior (reference; not re-run)

| Scenario | Rep | Sequence | Retrieved? | Outcome |
|---|---|---|---|---|
| S2-1482 | 0 | `rerank_utility → finish` | no | NO_GAIN |
| S2-1482 | 1 | fair↔util + verify loop (budget) | no | BUDGET |
| S4-1905 | 0 | `rerank_utility → rerank_fairness → finish` | no | NO_GAIN |
| S4-1905 | 1 | fair↔util × then finish | no | NO_GAIN |
