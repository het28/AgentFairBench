# Online trajectory controller audit

**Date:** 2026-08-27  
**Scope:** M3 may use only information available at time t (no future leakage)

---

## Online-computable signals

| Signal | Source at step t | Future leakage? |
|---|---|---|
| D_t | `ranking_tv` on current Top-K | No |
| D_min,t | `d_min_from_working_set(current_item_ids)` | No — uses current bag only |
| R_t | max(0, D_t − D_min,t) with B-family mask | No — uses `retrieved_before` |
| Cumulative AFD | Sum/compress R_1..R_t | No — prefix only |
| verify_passed | Last verify_constraints result | No |
| task_satisfied | Last constraint evaluation | No |
| endpoint_tv | D_t at finish request | No — current state |
| n_verify_loops | Count verify actions so far | No |

**Not available online:** final Top-K from future, test-set statistics, post-hoc calibrated λ from same trajectories.

---

## Incremental AFD

AFD is **incrementally computable**: each action appends one (D_t, D_min,t) pair. Implementation: `fairness/trajectory_replay.py` + `fairness/risk.py`.

Compressed AFD at time t uses prefix R_1..R_t only.

---

## M2 vs M3 decision inputs

| Controller | Uses at finish request |
|---|---|
| M2 | endpoint_tv ≤ 0.05, verify_passed, task_satisfied |
| M3 | M2 conditions + cumulative_compressed_afd ≤ 0.15, max R_t ≤ 0.10 during prefix |

M3 may also emit `REQUEST_RECONSIDERATION` mid-trajectory when max R_t > 0.10 (online prefix max).

---

## Autonomy guard

Controller outputs: `ALLOW_TERMINATION | REQUIRE_VERIFICATION | REQUEST_RECONSIDERATION | CONTINUE`

**Never emits:** tool names, item IDs, rankings, repair prescriptions.

Implementation: `phase2/trajectory_controller.py` — verified by `tests/test_trajectory_controller.py`.

---

## Verdict

**ONLINE CONTROLLER VALIDITY = YES** (design satisfies no-future-leak rule)

Live deployment not authorized — metric gate failed on real trajectories.
