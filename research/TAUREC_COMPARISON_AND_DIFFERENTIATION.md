# τ-Rec comparison and differentiation

**Date:** 2026-08-27  
**Rule:** Do NOT claim τ-Rec replication. Document adaptation vs novelty.

---

## What we adapt (evaluation philosophy)

| τ-Rec principle | AgentFairBench instantiation |
|---|---|
| Deterministic task success | `MATCHED_SUCCESS` — external verifier, not LLM self-report |
| Multiple trials | 5–10 trials per base (240 diversify) |
| pass^k reliability | Frozen combinatorial estimator (`metrics/pass_k.py`) |
| Tool-use trajectories | I3 tool schema; action traces logged |
| Explicit constraints | Fairness + utility + verify + finish |
| Failure attribution | Capability chain + `AFB_FAIL_v1` |
| Oracle validation | 80/80 diversify oracle PASS |

---

## What is different (our contribution)

| Dimension | τ-Rec (typical) | AgentFairBench |
|---|---|---|
| Task domain | General recommendation tasks | **Fairness-constrained** agentic recommendation |
| Primary question | Task success / reliability | **Endpoint fairness vs task execution** |
| Fairness | Not central | **Core** — exposure targets, matched arms |
| Scenario structure | Task templates | **A–E necessity families** (retrieve, repair, tradeoff, satisfied, infeasible) |
| Process metrics | Trajectory logging | Compressed **trajectory fairness deviation** + capability chain |
| Recoverability | — | Phase 1 D_min / candidate-space audits |
| Base rankers | RecBole integration | Same — but fairness tasks layered on candidate states |

---

## What we do NOT claim

- τ-Rec replication or benchmark extension  
- Superiority over τ-Rec on general agent tasks  
- Dynamic catalog freshness at τ-Rec scale (flagged ABL in literature schema)  

---

## Reference handling

**TODO (external verification):** Read τ-Rec paper for exact pass^k wording, task schema, and hidden-information design. Fill `LITERATURE_POSITIONING_MATRIX.md` cells only after audit.

Local reference clone (read-only): `third_party/tau-rec/` (gitignored).

---

## pass^k (frozen — do not paraphrase incorrectly)

\[
\operatorname{pass}^{k}(n,c) = \binom{c}{k} / \binom{n}{k}
\]

for \(n \ge k, c \ge k\); else 0. Measures probability that **all** k sampled executions succeed — stricter than raw success rate. Independence across trials is **not** assumed for inferential claims; scenario-base aggregation preferred.
