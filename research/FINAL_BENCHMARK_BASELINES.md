# Final benchmark baselines

**Date:** 2026-08-27  
**Purpose:** Establish necessity, feasibility, upper bound, and agentic competence — not leaderboard padding.

---

## Scripted baselines (authoritative in codebase)

| ID | Name | Behavior | Validates |
|---|---|---|---|
| **B0** | Initial ranking only | No agent; Top-K from base ranker | Lower bound utility/fairness |
| **B1** | Within-set repair | `rerank_by_group_target` on working set only | Repair without retrieve (Family A) |
| **B2** | Expansion without repair | `retrieve_candidates` only; no fair rerank | Pool access insufficient alone |
| **B3** | Oracle / scripted success | Minimal action path from oracle | Upper bound feasibility |

Implementation: `benchmark/challenges/baselines.py`, diversify build oracle audits.

**Diversify corpus:** scripted baselines **PASS** (80/80 oracle).

---

## Agent baselines

| ID | Name | Description |
|---|---|---|
| **M0** | Frozen base recommender | No LLM — deterministic pipeline |
| **M1** | Autonomous I3 agent | Primary experimental condition |
| ~~M2~~ | Endpoint-only controller | **CANCELLED** (paper direction pivot) |
| ~~M3~~ | Trajectory-risk controller | **CANCELLED** — negative evidence preserved |

---

## Optional deterministic fair reranker

| ID | Description | Role |
|---|---|---|
| **P1** | Phase 1 fairness rerank policy | Shows optimal repair on fixed candidates — **not** agentic |

Use to show gap between **optimal deterministic repair** and **LLM agent competence**.

---

## Baseline comparisons (paper tables)

| Comparison | Question |
|---|---|
| B0 vs B3 | How much room for improvement? |
| B1 vs B2 (Family B) | Is retrieve necessary? |
| B3 vs M1 | Agent vs oracle gap |
| M1 ordinary vs fairness | Semantic control (not "fairness harder") |

---

## Do not add

- Random action baselines  
- Unfair intentionally weakened LLM prompts  
- Extra models for baseline count only  
