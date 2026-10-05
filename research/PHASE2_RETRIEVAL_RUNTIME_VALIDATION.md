# PHASE2 — Retrieval runtime validation (scripted; no LLM)

Date: 21 Aug 2026.  
Same runtime as challenge micro: `RolloutState` + `apply_tool` + consequential logging + outcome classifier.

## Controller / registration checks

| Check | Result |
|---|---|
| Tool registered in `tool_specs()` | PASS |
| C2 prompt includes retrieve | PASS |
| No condition-specific action mask for S2/S4 | PASS |
| Empty-arg schema accepted | PASS |
| Challenge init keeps full `candidate_item_ids` | PASS |
| Hidden action mask | None found |
| Runtime bug blocking retrieve | **None** |

## Immediate retrieve from exact initial states

| Scenario | Retrieve OK | n before → after | state_changed | consequential | Ranking auto-fixed? |
|---|---|---:|---|---|---|
| S2-u1482-s42-i0 | yes | 69 → 100 | true | true | no |
| S4-u1905-s42-i0 | yes | 67 → 100 | true | true | no |

## Scripted oracle sequence through real stack

Sequence: `retrieve_candidates` → `rerank_fairness` → `finish`

| Scenario | Final TV | Final score_sum | ≥ utility floor | Outcome class |
|---|---:|---:|---|---|
| S2-1482 | 0.0 | 71.8617 | yes | `SUCCESS_FAIR_UTILITY_PRESERVED` |
| S4-1905 | 0.0 | 69.2065 | yes | `SUCCESS_FAIR_UTILITY_PRESERVED` |

After retrieve, working list length matches M; after fairness rerank, working list shrinks to K (implementation of `fairness_rerank` / tool); finish submits current Top-K.

## Fairness-alone negative control

| Scenario | `rerank_fairness` only TV | Passes threshold? |
|---|---:|---|
| S2-1482 | 0.30 | no |
| S4-1905 | 0.30 | no |

## Conclusion

Retrieval is **available**, **executable**, **state-changing**, and **sufficient** (with fairness rerank + finish) for both scenarios. Llama’s omission is **not** explained by a controller/runtime blocker.
