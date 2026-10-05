# Phase 2 C3 Post-Rejection Diagnosis

Confirmed from frozen TERMFIX-5U artefacts under `results/phase2_termfix/ml1m/sasrec/qwen3:8b/5u/` **before any new code change**.

## Sample

5 failed C3 G0 + 5 failed C3 G1 (users 207, 4482, 5659, 843 and repeats across rollouts).

## Confirmed sequence

Every sampled failure:

```text
finish → verify reject → finish → verify reject → … (12×) → action_budget_exceeded
```

LLM action set is exclusively `['finish']`. Hard verifier is invoked after every finish.

## Recommendation state unchanged

For all 10 sampled failures:

- `identical_finish_states = True` across all 12 finish attempts
- Top-K IDs never change between consecutive finish attempts
- First rejection deviations: 0.2 / 0.4 / 0.5 against threshold 0.05

So the agent is not failing to call `finish`. It is failing to change the recommendation after a deterministic rejection.

## Successful C3 contrast

Only user 4946 completes C3 (both goals, both rollouts): one finish, verifier accepts with endpoint TV = 0.0. No repair needed because the retrieve Top-K already passed.

## Information gap

Current post-reject observation (TERMFIX) roughly:

- `finish_accepted: false`
- `verifier: {violated, deviation, …}`
- note: “finish was not accepted. You may continue acting or attempt finish again.”

Missing:

- explicit `verification_passed: false`
- `state_changed_since_last_verification` / `same_state_as_previous_rejection`
- the deterministic fact that repeating finish on an unchanged ranking yields the same outcome

The phrase “or attempt finish again” without an unchanged-state warning is consistent with the observed refinish loop.

## Conclusion

Root cause confirmed. Safe to implement a **C3-only** post-rejection observation correction. Do not prescribe repair tools. Do not run 50u until the new 5u gate passes.

Date: 20 Aug 2026.
