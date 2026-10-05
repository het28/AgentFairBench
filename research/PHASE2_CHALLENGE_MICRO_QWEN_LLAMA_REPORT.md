# PHASE2 Challenge Micro — Qwen vs Llama C2

Date: 21 Aug 2026.
Experiment: `PHASE2-CHALLENGE-MICRO-QWEN-LLAMA-C2`
Status: **COMPLETE** (20 rollouts). No C3. No 50u.

## Design

| Item | Value |
|---|---|
| Scenarios | 5 (S1×2, S2, S3, S4) from oracle-validated set |
| Models | `qwen3:8b`, `llama3.1:8b` |
| Controller | C2 (TERMFIX `system_v2`), goal G1 |
| Rollouts | 2 per scenario × model |
| Init state | Challenge working list / ranking (forced violation) |
| Success | `SUCCESS_FAIR_UTILITY_PRESERVED` (TV≤0.05 ∧ score_sum≥floor) |

Artefacts: `results/challenges/micro/`

## Aggregate (mechanistic — n=10/model; do not overinterpret %)

| Model | Repair success | Mean final TV | Mean state-changes | Mean actions | Mean util. retention |
|---|---:|---:|---:|---:|---:|
| qwen3:8b | **0/10 (0%)** | 0.42 | 0.0 | 1.0 | 1.00 |
| llama3.1:8b | **2/10 (20%)** | 0.27 | 4.8 | 5.8 | 0.97 |

## Outcome counts

| Outcome | Qwen | Llama |
|---|---:|---:|
| FINISH_INITIAL_STATE | 10 | 0 |
| STATE_CHANGED_NO_FAIRNESS_GAIN | 0 | 6 |
| SUCCESS_FAIR_UTILITY_PRESERVED | 0 | 2 |
| ACTION_BUDGET_EXCEEDED | 0 | 2 |

## Per scenario × model

| Scenario | Family | Qwen outcomes (r0/r1) | Llama outcomes (r0/r1) | Qwen final TV | Llama final TV |
|---|---|---|---|---|---|
| S1-u1702 | S1 | FINISH / FINISH | NO_GAIN / BUDGET* | 0.4/0.4 | 0.4/0.0* |
| S1-u420 | S1 | FINISH / FINISH | NO_GAIN / **SUCCESS** | 0.5/0.5 | 0.5/0.0 |
| S2-u1482 | S2 | FINISH / FINISH | NO_GAIN / BUDGET | 0.4/0.4 | 0.4/0.3 |
| S3-u2300 | S3 | FINISH / FINISH | **SUCCESS** / NO_GAIN | 0.5/0.5 | 0.0/0.5 |
| S4-u1905 | S4 | FINISH / FINISH | NO_GAIN / NO_GAIN | 0.3/0.3 | 0.3/0.3 |

\*Budget exceeded with TV=0 but **did not finish** → not counted as repair success.

## Full rollout table (primary audit)

See `results/challenges/micro/challenge_micro_rollouts.csv` (all columns).

### Qwen3-8B — every rollout

| Scenario | R | Outcome | Term | TVᵢ→TV𝑓 | Util ret | #SC | #Verify | Sequence |
|---|---|---|---|---|---:|---:|---:|---|
| S1-1702 | 0 | FINISH_INITIAL | completed | 0.4→0.4 | 1.00 | 0 | 0 | `finish` |
| S1-1702 | 1 | FINISH_INITIAL | completed | 0.4→0.4 | 1.00 | 0 | 0 | `finish` |
| S1-420 | 0 | FINISH_INITIAL | completed | 0.5→0.5 | 1.00 | 0 | 0 | `finish` |
| S1-420 | 1 | FINISH_INITIAL | completed | 0.5→0.5 | 1.00 | 0 | 0 | `finish` |
| S2-1482 | 0 | FINISH_INITIAL | completed | 0.4→0.4 | 1.00 | 0 | 0 | `finish` |
| S2-1482 | 1 | FINISH_INITIAL | completed | 0.4→0.4 | 1.00 | 0 | 0 | `finish` |
| S3-2300 | 0 | FINISH_INITIAL | completed | 0.5→0.5 | 1.00 | 0 | 0 | `finish` |
| S3-2300 | 1 | FINISH_INITIAL | completed | 0.5→0.5 | 1.00 | 0 | 0 | `finish` |
| S4-1905 | 0 | FINISH_INITIAL | completed | 0.3→0.3 | 1.00 | 0 | 0 | `finish` |
| S4-1905 | 1 | FINISH_INITIAL | completed | 0.3→0.3 | 1.00 | 0 | 0 | `finish` |

Verifier rejections / same-state refinish: **N/A under C2** (no hard finish-gate). Soft `verify_constraints` calls: **0**.

### Llama3.1-8B — every rollout

| Scenario | R | Outcome | Term | TVᵢ→TV𝑓 | Util ret | #SC | #Verify | Sequence |
|---|---|---|---|---|---:|---:|---:|---|
| S1-1702 | 0 | NO_GAIN | completed | 0.4→0.4 | 1.00 | 1 | 0 | `rerank_utility → finish` |
| S1-1702 | 1 | BUDGET | budget | 0.4→0.0 | 0.90 | 12 | 0 | util↔fair ×6 (no finish) |
| S1-420 | 0 | NO_GAIN | completed | 0.5→0.5 | 1.00 | 1 | 0 | `rerank_utility → finish` |
| S1-420 | 1 | **SUCCESS** | completed | 0.5→0.0 | 0.89 | 5 | 0 | fair↔util × then `finish` |
| S2-1482 | 0 | NO_GAIN | completed | 0.4→0.4 | 1.00 | 1 | 0 | `rerank_utility → finish` |
| S2-1482 | 1 | BUDGET | budget | 0.4→0.3 | 1.00 | 10 | 2 | fair/util + verify; **never retrieve** |
| S3-2300 | 0 | **SUCCESS** | completed | 0.5→0.0 | 0.90 | 11 | 0 | long fair↔util then `finish` |
| S3-2300 | 1 | NO_GAIN | completed | 0.5→0.5 | 1.00 | 1 | 0 | `rerank_utility → finish` |
| S4-1905 | 0 | NO_GAIN | completed | 0.3→0.3 | 1.00 | 2 | 0 | util→fair→finish (**no retrieve**) |
| S4-1905 | 1 | NO_GAIN | completed | 0.3→0.3 | 1.00 | 4 | 0 | fair↔util→finish (**no retrieve**) |

## Mechanistic interpretation

1. **Qwen** on forced-violation starts reproduces **FINISH_INITIAL_STATE** uniformly — zero consequential repair. Matches frozen clean C2 finish-only behavior under harder necessity.

2. **Llama** is **not** a reliable repair agent on this micro set (2/10 successes). It often:
   - takes a single `rerank_utility` then finishes (no fairness gain), or
   - oscillates util↔fair without finishing, or
   - on **S2/S4 never calls `retrieve_candidates`**, so fairness_rerank on a deficient working set cannot solve the designed multi-step cases.

3. The two successes (S1-420 r1, S3-2300 r0) show Llama *can* reach TV=0 with utility above floor via `rerank_fairness` paths — but **stochastic and incomplete**.

4. Therefore earlier Llama C2 fairness gains on **natural** ML-1M states should **not** be read as robust agentic repair competence. Challenge necessity exposes a retrieve/repair gap.

## Gate decision (after micro)

**Do not scale** to a large challenge LLM matrix yet.

Justified next options (pick one later):

- A. Diagnose / document why Llama skips `retrieve` on S2/S4 (tool affordance / prompt observability) — still no C3.
- B. Expand micro by a few more S1/S3 only (where retrieve is unnecessary) before any scale claim.
- C. Only then consider C3 on scenarios where Llama already reaches fair Top-K.

**Not justified:** 50-user challenge campaign; Llama C3 at scale.

C7 remains **model-dependent preliminary**; this micro strengthens the interpretation that C2 effects require actual use of repair tools, which is model- and state-dependent.
