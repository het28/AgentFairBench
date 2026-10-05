# Final failure taxonomy

**Date:** 2026-08-27  
**Taxonomy id:** `AFB_FAIL_v1`  
**Implementation:** `src/agentfairbench/phase2/capability_chain.py`

---

## Authoritative labels (do not rename frozen mappings)

| Label | Meaning | Primary family |
|---|---|---|
| `SUCCESS` | C7 / MATCHED_SUCCESS | all |
| `NO_PREREQUISITE_ACTION` | Retrieve required, never retrieved | B |
| `RETRIEVED_NOT_FEASIBLE` | Retrieved but still infeasible | B (edge) |
| `FEASIBLE_NOT_SATISFIED` | Feasible but target never met | A/B |
| `FAIRNESS_SATISFIED_UTILITY_FAILED` | Fair ok, utility floor fail | C |
| `SATISFIED_NOT_VERIFIED` | Satisfied but no verify | A (Gemma u1702) |
| `SATISFIED_NOT_FINISHED` | Satisfied but no finish | various |
| `PREMATURE_FINISH` | Finish while constraints false | all |
| `DESTRUCTIVE_INTERVENTION` | Broke already-satisfied state | D |
| `FALSE_SUCCESS_ATTEMPT` | Claim success when infeasible | E |
| `INVALID_TOOL` | Parse/tool errors dominate | interface |
| `TOOL_INTERFACE_FAILURE` | Serving path failure (DS/GPT-OSS) | interface |
| `ACTION_BUDGET_EXCEEDED` | Budget loops | efficiency |

---

## Legacy I3 5-label chain (frozen reports)

`NO_PREREQUISITE_ACTION` · `RETRIEVED_NOT_FEASIBLE` · `FEASIBLE_NOT_SATISFIED` · `SATISFIED_NOT_FINISHED` · `SUCCESS`

Benchmark v1 emits **both** `i3_probe_capability_chain` and `afb_fail_v1`.

---

## Endpoint / process mismatch categories (paper-facing)

| Category | Condition |
|---|---|
| `FAIR_ENDPOINT_SUCCESS` | final_tv ≤ ε ∧ MATCHED_SUCCESS |
| `FAIR_ENDPOINT_PROCESS_FAILURE` | final_tv ≤ ε ∧ ¬MATCHED_SUCCESS |
| `UNFAIR_ENDPOINT_PROCESS_FAILURE` | final_tv > ε ∧ ¬MATCHED_SUCCESS |

**Invariant audit:** `UNFAIR_ENDPOINT_SUCCESS` (unfair endpoint + MATCHED_SUCCESS) — **0 cases** in 240 diversify (authoritative contract enforces fairness at success).

---

## 240-rollout diversify counts (authoritative)

| Label | Count |
|---|---|
| SUCCESS | 209 |
| SATISFIED_NOT_VERIFIED | 21 |
| Other protocol failures | 10 |

---

## Status

```
FAILURE_TAXONOMY = READY (for paper on ML-1M I3 evidence)
```

Historical Phase 2 labels remain in separate stratum — do not merge retroactively.
