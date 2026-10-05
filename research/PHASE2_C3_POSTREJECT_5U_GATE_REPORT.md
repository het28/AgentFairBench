# PHASE2 C3 Post-Rejection 5U Gate Report

Status: **interface correction implemented; live 1u/5u PENDING on SparX.**

Do not overwrite TERMFIX or LIVE-50U artefacts.

## 1. Previous Failure

TERMFIX-5U C3: `finish → verify reject → finish → …` until `action_budget_exceeded`. Overall completion 24/40 (60%). C2 20/20. C3 4/20.

## 2. Root Cause

After rejection, TERMFIX told the agent finish was not accepted and it may continue **or attempt finish again**, without stating that an **unchanged** recommendation yields the **same** verification outcome. Logs confirm Top-K IDs identical across all 12 finish attempts (`research/PHASE2_C3_POSTREJECT_DIAGNOSIS.md`).

## 3. Exact Correction

C3 hard-verify rejection observation now includes:

- `verification_passed: false`
- `violation_type: fairness_deviation_exceeds_threshold`
- `current_metric_value` / `required_threshold`
- `verification_attempt_id`
- `recommendation_state_hash`
- `same_state_as_previous_rejection`
- `state_changed_since_last_verification`
- note: *The current recommendation has not changed since the failed verification. Repeating finish on the same recommendation will result in the same verification outcome.*

Duplicate same-state rejects remain in `actions.jsonl` but are not new consequential fairness states.

System/goal prompts unchanged (`system_v2`). `max_actions=12`. Results: `results/phase2_postreject/`.

## 4. Why This Preserves Autonomy

**YES.** No repair tool is prescribed. The agent still chooses the next action.

## 5. Synthetic Tests

`tests/test_phase2_postreject.py` + harness + termination: **14/14 passed**.

Cases A/B/C covered (unchanged retry; repair then finish; observational-only does not clear same-state).

## 6. One-User Live Check

**FAILED (0/4).** User 207, C3 G0/G1 × 2 rollouts. All `action_budget_exceeded`.

Per protocol: observation-only fix did not induce a post-rejection state change. **STOP. Do not run 5u or 50u.**

See `research/PHASE2_POSTREJECTFIX_1U_RESULT.md`.

## 7. Five-User Gate

**NOT RUN** (blocked by 1u failure).

## 8–10. C3 verifier / before-after / remaining failures

Before (TERMFIX C3 ALL): completion 20%, post-rejection state changes 0.  
After 1u POSTREJECTFIX: completion 0/4 on user 207; refinish loop appears unchanged at the termination level.

## 11. Scaling Decision

**READY FOR 50U: NO**

Justification: POSTREJECTFIX-1U completion 0/4; protocol requires a post-rejection state-changing action before scaling. TERMFIX-5U C3 completion remains 20% &lt; 90%.
