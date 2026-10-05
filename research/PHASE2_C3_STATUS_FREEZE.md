# C3 status freeze — Qwen3-8B verifier-adaptation failure

Date: 20 Aug 2026.

## Status

**FROZEN / UNRESOLVED** for Qwen3-8B under the current TERMFIX / POSTREJECTFIX interface.

Do **not** modify C3 further for the PHASE2-QWEN8B-C2-SCIENCE-50U campaign.

## What works (interface)

| Capability | Evidence |
|---|---|
| Agent can call `finish` | TERMFIX C2 20/20; C3 always calls finish on failures |
| Finish-gated hard verifier runs | 12 hard verifies per failed C3 rollout |
| Rejection is observable | `verification_passed: false`, deviation, threshold |
| Same-state rejection is observable | POSTREJECTFIX: `same_state_as_previous_rejection`; flags `False, True, True, …` |

## What fails (controller behavior)

POSTREJECTFIX-1U (user 207, C3 × G0/G1 × 2):

- LLM actions: `finish` × 12 only
- `n_same_state_refinish` = 11
- `n_post_rejection_state_changes` = 0

Pattern:

```text
finish → verifier reject → finish (unchanged) → reject → … → action_budget_exceeded
```

## Interpretation (scoped)

This is **not** labeled an infrastructure bug.

It is **not** claimed as a universal Qwen3 limitation.

It applies only to:

- model: Ollama `qwen3:8b`, `think: false`, temp 0.2
- task: ML-1M / SASRec / M=100 / K=10 / TV target (0.5, 0.5)
- interface: TERMFIX system_v2 + POSTREJECTFIX rejection observation
- this experiment family

Working label:

**C3-Qwen3-8B: VERIFIER ADAPTATION FAILURE / PENDING FOR MODEL ABLATION**

## Scientific handling

- Exclude failed/incomplete C3 from primary successful-trajectory fairness tables.
- Keep C3 as a separate benchmark diagnostic: *Can an agent adapt after deterministic fairness-verifier rejection?*
- Do not block finish, force repair, auto-rerank, raise `max_actions`, or retune prompts to make Qwen pass C3.

Artefacts: `research/PHASE2_TERMFIX_5U_GATE_DIAGNOSIS.md`, `research/PHASE2_POSTREJECTFIX_1U_RESULT.md`, `results/phase2_postreject/.../1u/`.
