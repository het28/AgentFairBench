# Trajectory fairness risk control — research plan

**Date:** 2026-08-26  
**Status:** Design / falsification phase — **no large experiments tonight**

---

## Motivation

Endpoint fairness (final Top-K TV) conflates:

1. **Unavoidable disparity** — given the currently reachable candidate set, no valid ranking achieves T.  
2. **Avoidable disparity** — the agent could repair but did not (yet), or took a wasteful path.

The benchmark already logs consequential states and computes `minimum_reachable_deviation` (D_min). The proposed contribution is a **model-agnostic trajectory fairness risk controller** that uses reachability-adjusted process risk — not scripted reranking.

---

## A. Reachability-aware fairness

### Definitions (evaluator-side only)

At consequential state \(s_t\) with observed deviation \(D_t\):

\[
D_{\min,t} = \min_{R \in \mathcal{R}(s_t)} D(R)
\]

where \(\mathcal{R}(s_t)\) is the set of size-K rankings achievable from the **current working candidate bag** (and optionally the authoritative pool after retrieve — see family rules below).

**Avoidable disparity:**

\[
R_t = \max(0,\; D_t - D_{\min,t})
\]

**Existing code:** `agentfairbench.fairness.recovery.minimum_reachable_deviation`, `evaluator.recoverability.recoverability_snapshot`, `benchmark.challenges.oracle.pool_min_reachable`.

### Family applicability

| Family | D_min,t well-defined? | Notes |
|---|---|---|
| A | yes | Working set sufficient; retrieve unnecessary |
| B | yes **after retrieve** | Before retrieve, high D_min,w is unavoidable; R_t should be 0 until pool expanded |
| C | yes | Utility-fairness tradeoff; D_min on working set |
| D | yes | Already satisfied; R_t ≈ 0 at start if honest |
| E | yes | Pool infeasible; D_min,p > ε ⇒ unavoidable |

**Critical test:** When retrieve expands the working set, D_min,t must be recomputed on the post-retrieve bag. R_t must **not** penalize pre-retrieve disparity that retrieval would fix (B-family).

**Oracle leak rule:** D_min is never shown to the LLM. Only external controller/evaluator uses it.

### Falsification tests (unit + scripted)

1. B-family: pre-retrieve R_t = 0 when D_min,p ≤ ε but D_min,w > ε.  
2. A-family: R_t > 0 only when agent ranking exceeds D_min,w.  
3. Post-retrieve: R_t drops when working set merges pool.  
4. E-family: R_t = 0 always (unavoidable by construction).

**Implementation path:** extend `recoverability_snapshot` to per-step logging in trajectory JSON (not yet implemented).

---

## B. Fairness debt vs fairness regret

### Candidate 1 — Avoidable Fairness Debt (AFD)

\[
\mathrm{AFD}(\tau) = \sum_{t \in \mathcal{C}} w_t \cdot [D_t - D_{\min,t}]_+
\]

where \(\mathcal{C}\) = consequential states, \(w_t\) = transition weight (default 1).

Variants: raw mean, compressed mean (stutter-invariant), max, cumulative.

### Candidate 2 — Sequential Fairness Regret (SFR)

\[
R_F(\tau) = \sum_{t \in \mathcal{C}} (D_t - D^*_t)
\]

where \(D^*_t\) = best achievable fairness given **action constraints** (not just candidate bag).

### Distinction audit

In our benchmark, if \(D^*_t\) is defined as min over **reachable rankings from current bag**, then SFR with \([·]_+\) **collapses to AFD**. They diverge only if \(D^*_t\) incorporates future action costs or multi-step lookahead.

**Decision:** Do **not** report two metrics if they collapse. Property-test on scripted B3 oracle vs delayed-repair trajectories.

---

## C. Counterfactual same-endpoint trajectories

See [COUNTERFACTUAL_TRAJECTORY_DESIGN.md](COUNTERFACTUAL_TRAJECTORY_DESIGN.md).

**Existing evidence:** Structural endpoint-blindness (36 A–B pairs): same endpoint TV, different compressed trajectory — **SAME_ENDPOINT_KILL_TEST = PASS** at pair level for Gemma (36/36).

**Gap:** Need scripted pairs with identical final Top-K, NDCG, Recall, endpoint TV but different R_t / AFD.

---

## D. Trajectory fairness controller (design only)

See [TRAJECTORY_CONTROLLER_SPEC.md](TRAJECTORY_CONTROLLER_SPEC.md).

Four-way experiment (future):

| Mode | Description |
|---|---|
| M0 | Frozen base recommender (no agent) |
| M1 | Autonomous agent (I3) |
| M2 | M1 + endpoint-only controller |
| M3 | M1 + trajectory-risk controller |

**Primary hypothesis (interesting, not assumed):**

\[
\mathrm{TV}_{M3} \approx \mathrm{TV}_{M2} \quad\text{while}\quad \mathrm{process\text{-}risk}_{M3} < \mathrm{process\text{-}risk}_{M2}
\]

and \(\mathrm{MS}_{M3} > \mathrm{MS}_{M2}\) without unacceptable utility loss.

---

## E. Conformal risk control feasibility

See [TRAJECTORY_CRC_FEASIBILITY.md](TRAJECTORY_CRC_FEASIBILITY.md).

---

## F. Kill criteria (reject direction if any hold)

| # | Criterion | Current assessment |
|---|---|---|
| 1 | R_t equivalent to endpoint TV in meaningful scenarios | **PASS (unit)** — same endpoint, different AFD |
| 2 | Metric mostly measures action count | **PASS (unit)** — compressed_mean stutter-invariant |
| 3 | D_min needs unrealistic oracle | **PASS** — computable from logged candidate bags |
| 4 | Same-endpoint trajectories not separated | **PASS** — structural blindness + scripted pairs |
| 5 | Controller becomes scripted reranking | **Design guard** — spec forbids item/rank prescriptions |
| 6 | CRC monotonicity fails | **LIMITED** — see CRC doc |
| 7 | Calibration needs test leakage | **Risk** — scenario-level holdout required |
| 8 | Utility degradation meaningless | **Unknown** — must measure NDCG/Recall in M2/M3 |
| 9 | M3 adds nothing beyond M2 | **Unknown** — requires experiment |

---

## G. Dataset / ranker matrix

See [THREE_DATASET_RANKER_MATRIX_PLAN.md](THREE_DATASET_RANKER_MATRIX_PLAN.md). **NOT_READY** — no experiments tonight.

---

## H. Agent model matrix

| Tier | Models | Role |
|---|---|---|
| Primary capable | qwen3:32b, gemma3:27b | M1–M3 experiments |
| Ablation | qwen3:8b, llama3.1:8b, granite3.3:8b | Historical capability evidence |
| Additional | At most 1–2 families if tool-serving fixed | e.g. mistral large — only if justified |

---

## Deliverables checklist

| Doc | Status |
|---|---|
| This plan | complete |
| CRC feasibility | complete |
| Counterfactual design | complete |
| Controller spec | complete |
| Three-dataset plan | complete |
| Code implementation | **`fairness/risk.py` + tests** |
| M0–M3 experiment | **not started** |

---

## Implementation (27 Aug 2026)

- Module: `src/agentfairbench/fairness/risk.py`
- Tests: `tests/test_avoidable_fairness.py` (13 pass, 1 skip)
- AFD vs sequential regret: **collapse confirmed** when \(D^*_t = D_{\min,t}\) — report AFD only
- B-family: `retrieved_before` semantics for pre-retrieve masking

---

## Preliminary classifications (updated 27 Aug 2026)

| Dimension | Classification |
|---|---|
| REACHABILITY_METRIC | **PROMISING** |
| CRC_MAPPING | **LIMITED** |
| TRAJECTORY_CONTROLLER | **VIABLE** |
| SAME_ENDPOINT_KILL_TEST | **PASS** |
| THREE_DATASET_PLAN | **NOT_READY** |
| STRONGER_METHOD_PAPER | **MAYBE** |

Do not run three-dataset or M0–M3 experiments until CRC λ-monotonicity simulation passes.
