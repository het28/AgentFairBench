# Benchmark Metric Specification

**Status:** v0.2-dev  
**Date:** 26 Aug 2026  

Four metric classes. Do **not** collapse into one scalar.

---

## 1. Recommendation utility

| Metric | Definition | Role |
|---|---|---|
| NDCG@K | RecBole / existing endpoint helper | Secondary utility |
| Recall@K | Same | Secondary |
| score_sum | Σ base scores of Top-K | **Primary** utility for \(S(\tau)\) / I3 floor |

## 2. Endpoint fairness

| Metric | Definition |
|---|---|
| final_tv | Unweighted TV of final Top-K vs target |
| exact_group_counts | Ordinary arm |
| constraint_satisfied | Arm-matched (I3) |
| I3_MATCHED_SUCCESS | completed ∧ constraints ∧ (finish after satisfaction) |
| S(τ) | Frozen fairness-arm predicate (do not redefine) |

## 3. Process fairness

| Metric | Definition | Notes |
|---|---|---|
| fairness_deviation_sequence | TV after each consequential action | Must remain reconstructable |
| compressed_mean_trajectory_deviation | Mean over stutter-compressed states | **Primary** process metric |
| max_trajectory_deviation | Max over trajectory | Core secondary |
| trajectory_variation | Exploratory | Keep labeled exploratory |
| D_min (initial / pool / final) | Minimum reachable TV | Recoverability |
| recoverability_gap | final_tv − D_min_pool (or documented variant) | Core |
| n_consequential_changes | Count of state-changing steps | |

Stutter invariance: use existing consequential-state equivalence; do not reintroduce raw-mean-only reporting as primary.

## 4. Agentic competence

| Metric | Definition |
|---|---|
| task success | I3_MATCHED_SUCCESS (primary for I3 experiments) |
| pass^k | Frozen combinatorial estimator |
| retrieve_when_required | 1 if Family B and ≥1 valid retrieve |
| unnecessary_retrieve_rate | retrieve on Family A/D when not required |
| repair_when_required | ≥1 `rerank_by_group_target` (or equivalent membership fix) when needed |
| verification_competence | ≥1 `verify_constraints` before successful finish |
| termination_competence | finish after satisfaction |
| capability_chain_depth | Deepest C-stage achieved |
| failure_class | Taxonomy label |
| action counts | retrieve / repair / verify / finish / invalid / total |

---

## Reporting rules

- Always separate the four classes in tables.  
- Primary scientific endpoints for Gate-4 micro: see `BENCHMARK_PREANALYSIS_PLAN.md`.  
- Utility metrics are **not** the primary fairness claim.  
