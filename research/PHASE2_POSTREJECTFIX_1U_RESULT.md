# PHASE2-QWEN8B-POSTREJECTFIX-1U Result

Date: 20 Aug 2026.

## Outcome

**FAIL — STOP. Do not run 5u or 50u.**

| Cell | User | Termination | Completed |
|---|---|---|---|
| C3 G0 r0 | 207 | `action_budget_exceeded` | 0/1 |
| C3 G0 r1 | 207 | `action_budget_exceeded` | 0/1 |
| C3 G1 r0 | 207 | `action_budget_exceeded` | 0/1 |
| C3 G1 r1 | 207 | `action_budget_exceeded` | 0/1 |

Overall: **0/4** completed.

Runtime ~52s for 4 rollouts (~12–18s each) is consistent with a full 12-step finish/reject loop, not a slow multi-tool repair trajectory.

## Gate rule (from protocol)

> If the model still repeatedly calls finish without modification: STOP. Do not scale.

Observation-only POSTREJECTFIX did **not** break the C3 refinish loop on this previously failing user.

## What this means scientifically

- TERMFIX fixed **calling finish** (C2 works).
- POSTREJECTFIX made rejection **semantically explicit**.
- Qwen3-8B still does not adapt to choose a state-changing action after rejection under the current tool/prompt interface.
- This is **not** evidence that C3 verification is scientifically uninteresting; it is evidence that **this model + this interface** does not yet produce evaluable C3 completions at gate quality.

## Next (do not invent a scripted repair)

Allowed later directions (choose one after discussion; do **not** auto-run 50u):

1. Stronger but still non-prescriptive controller rule: refuse to spend another action on `finish` while `same_state_as_previous_rejection` would be true (force a different tool call) — borderline; document carefully.
2. Different model / capacity ablation (C10) once interface is judged sufficient.
3. Accept C3 as unfinished for Qwen3-8B and report C2-only autonomy + pending C3.

Not allowed as “fixes”: auto `rerank_fairness`, auto-finish after repair, raising max_actions to hide the loop.

## Confirmed action pattern (synced)

All four cells:

```text
['finish'] × 12
n_finish_attempts = 12
n_same_state_refinish = 11
n_post_rejection_state_changes = 0
```

Observation metadata for same-state rejection was recorded (`same_state_as_previous_rejection`), but the model never chose a mutating tool.

**READY FOR 50U: NO. READY FOR 5U: NO.**
