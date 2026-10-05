# PHASE2 — Challenge mechanistic evidence (paper-ready note)

Date: 21 Aug 2026.  
Small-sample, conservative. Do not overclaim.

## Natural-state evidence

Under natural ML-1M / SASRec benchmark states, Llama C2 showed substantial **endpoint** fairness improvement relative to C1. That is an endpoint result under ordinary candidate pools where fair Top-K is often reachable by reranking alone.

## Challenge validation

Sixteen challenge scenarios were oracle-feasible. Scripted baselines separated cleanly:

| Baseline | Repair success |
|---|---|
| B0 immediate finish | 0% |
| B1 verify loop | 0% |
| B2 random valid state change | 0% |
| B3 oracle / greedy repair | 100% |

Scenarios therefore require meaningful repair rather than arbitrary action.

## Controlled LLM challenge evidence (micro)

Design: 5 scenarios × {qwen3:8b, llama3.1:8b} × 2 reps = 20 rollouts.

| Model | Repair success | Dominant pattern |
|---|---|---|
| Qwen | 0/10 | Immediate `finish` (F1) |
| Llama | 2/10 | Mixed rerank; **0 retrieves on all S2/S4 runs** (F2) |

Additionally, Llama S1-1702 reached TV=0 without finishing (F3). Several Llama rollouts changed state without fairness gain (F4).

## Observability ablation (S2/S4 only; n=8)

Exposing `n_current_working`, `n_authoritative_pool`, and `minimum_reachable_deviation` (no action hints):

| Arm | Retrieve | Repair success |
|---|---|---|
| Control (frozen) | 0/4 | 0/4 |
| Treatment (enriched state) | 0/4 | 0/4 |

Primary endpoint unchanged. See `PHASE2_RETRIEVAL_INTERFACE_ABLATION_REPORT.md`.

## Interface / runtime audit (S2/S4 retrieval skip)

- Retrieve is registered, invocable, and scriptedly sufficient.  
- Working-set irreparability was **not** in the original step-0 observable state.  
- After making those three metrics visible, Llama still never called retrieve on S2/S4 in this micro ablation.  
- Dominant diagnosis: **MIXED**, with post-ablation weight toward **MODEL_PLANNING_FAILURE** on the retrieve prerequisite (residual “pool already loaded” last_observation note held constant across arms).

## Interpretation (preferred language)

Endpoint fairness gains observed under natural states do **not** imply robust autonomous repair competence. Under controlled scenarios where intervention is provably necessary, both models exhibit systematic failure modes: Qwen terminates without intervention, while Llama occasionally solves reranking-only cases but fails to execute retrieval-dependent multi-step repairs.

A tiny observability ablation did not restore retrieval behavior, which weakens an “interface-only” account of the S2/S4 skips without claiming general model incapability.

A rollout can reach a fair state yet still fail the task through incorrect termination behavior, showing that fairness repair and agentic task completion are distinct capabilities.

## Explicit non-claims

Do **not** read this note as:

- “LLMs cannot perform fairness repair”  
- “Llama is incapable of planning”  
- “Qwen is worse” (as a general ranking)  
- “Agentic recommendation fails”

Evidence is micro-scale and mechanistic.
