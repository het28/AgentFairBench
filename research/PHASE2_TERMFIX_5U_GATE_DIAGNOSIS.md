# PHASE2-QWEN8B-TERMFIX-5U Gate Diagnosis

Status: **GATE FAILED**. Do not start 50-user TERMFIX.

| Metric | Value | Required |
|---|---|---|
| Expected | 40 | — |
| Completed | 24 | — |
| Failed | 16 | — |
| Completion | **60%** | ≥90% |

Table: `research/tables/phase2_termfix_5u_gate_diagnosis.csv`

## What worked

**C2 is fixed.** 20/20 completed. Every C2 rollout called `finish` once and terminated.

Mean LLM actions on C2 = 1.0 (immediate `finish` on the already-loaded retrieve Top-K). Termination semantics therefore work for the non-verifier controller.

## What failed

**All 16 failures are C3.** Per cell: 1/5 completed, 4/5 failed.

| Cell | Completed | Failed | Finish rate |
|---|---|---|---|
| C2 G0/G1 × r0/r1 | 20/20 | 0 | 100% |
| C3 G0 × r0/r1 | 2/10 | 8 | 100% called finish |
| C3 G1 × r0/r1 | 2/10 | 8 | 100% called finish |

Termination reason for failures: **only** `action_budget_exceeded`.

## Exact C3 failure mode (not the old no-`finish` bug)

Among the 16 C3 failures:

- `finish` was called in **100%** of cases
- mean `n_finish` = **12**
- mean hard `verify_constraints` = **12**
- mean verifier **rejections** = **12**
- **P(repair after first finish) = 0.0**
- unique action set for every failure: `finish, verify_constraints` only

Typical tail:

```text
finish → verify_constraints → finish → verify_constraints → … (×12) → budget exceeded
```

So TERMFIX fixed “never finish.” C3 now fails because:

1. agent calls `finish`
2. hard verifier rejects (`violated=true`)
3. agent retries `finish` on the **same** ranking
4. no `rerank_fairness` / `filter_candidates` / other mutating repair ever occurs
5. budget exhausted

## C3 successes

Only user **4946** (both goals, both rollouts): single `finish` → verify accepts (`deviation=0.0`). That user’s retrieve Top-K already satisfies the threshold; no repair was needed.

## Classification

Not A/B/C from the original termination diagnosis (those are fixed for C2).

New C3-specific class:

**H′. Post-rejection policy collapse: agent treats rejected `finish` as “try finish again” instead of “change state then finish.”**

The controller already returns `finish_accepted: false` and the verifier report. The agent still does not attempt a consequential repair. Repeating `finish` on an unchanged ranking is a C3 no-op with respect to acceptance.

## Implications

- **Do not run PHASE2-QWEN8B-TERMFIX-50U** on this interface.
- Old frozen bug (never call finish) ≠ this bug (call finish forever without repair).
- C2 completion ≠ scientific readiness of G1 strategies: C2 currently finishes immediately without tool use. That is valid for the termination gate, but G1 trajectory science still needs inspection after a C3-capable interface exists.

## Minimal next correction (preserve autonomy)

Do **not** script “on reject, call `rerank_fairness` then finish.”

Prefer strengthening the **rejected-finish observation** so the agent can see that:

- the same Top-K failed the verifier
- `state_changed: false` relative to the rejected attempt
- another `finish` without changing the recommendation will fail the same way
- mutating tools remain available

Then re-run **5u only**. Scale to 50u only if completion ≥90%.

Date: 20 Aug 2026.
