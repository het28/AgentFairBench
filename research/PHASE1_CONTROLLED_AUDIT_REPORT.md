# Phase 1 Controlled Audit Report

Date: 18 August 2026. All numbers are from the authoritative aggregate CSVs under `research/aggregates/` and `results/perturbations/*/aggregates/`.

## 1. Executive Summary

We ran six experiment families on MovieLens-1M without retraining any RecBole model:

| ID | Runs | Status |
|---|---|---|
| BASE-v1 (unperturbed baseline) | 60 | complete, 0 failures |
| PERT-SAS-TAIL (SASRec tail removal) | 120 | complete, 0 failures |
| PERT-SAS-SKEW (SASRec head skew) | 120 | complete, 0 failures |
| PERT-SAS-LOC (SASRec source localization) | 90,600 user-stage pairs | complete, 0 failures |
| PERT-CF-TAIL (BPR/LightGCN tail removal) | 60 | complete, 0 failures |
| SYN-001 (synthetic unit tests) | 36 tests | passed |

Key results:

1. **Minimum reachable deviation rises monotonically** as tail availability decreases, across all models.
2. **P1 (fairness rerank) sits exactly on the candidate-space floor** at every perturbation level (recoverability gap = 0).
3. **Localization accuracy is 99.84%** for the transparent argmax(deviation_change) baseline on SASRec with tail removal at fraction 1.0.
4. **Endpoint TV and mean trajectory TV tell different stories**: systems with identical endpoints have different trajectory profiles (P0 vs P2; P1 vs P3).

## 2. Baseline Matrix (BASE-v1)

60 runs: 3 models × 4 policies × 5 seeds × 6,040 users. 0 failures.

Seed-averaged results (SASRec, mean ± sd over seeds):

| Policy | NDCG@10 | Endpoint TV | Mean traj TV | D_min | Gap |
|---|---|---|---|---|---|
| P0 | 0.1324 ± 0.0023 | 0.3139 ± 0.0032 | 0.2593 ± 0.0024 | 0.0066 ± 0.0006 | 0.3074 |
| P1 | 0.1216 ± 0.0027 | 0.0066 ± 0.0006 | 0.0726 ± 0.0011 | 0.0066 ± 0.0006 | 0.0000 |
| P2 | 0.1318 ± 0.0023 | 0.2915 ± 0.0029 | 0.1676 ± 0.0015 | 0.0066 ± 0.0006 | 0.2849 |
| P3 | 0.1216 ± 0.0027 | 0.0066 ± 0.0006 | 0.0740 ± 0.0010 | 0.0066 ± 0.0006 | 0.0000 |

BPR: D_min ≈ 0.107, P1 endpoint ≈ 0.107.  
LightGCN: D_min ≈ 0.165, P1 endpoint ≈ 0.165.

## 3. Controlled Perturbation Results

### PERT-SAS-TAIL (SASRec, tail removal)

P1 minimum reachable TV (mean over 5 seeds, 6,040 users each):

| Tail removal | D_min | Endpoint TV | NDCG@10 | Tail fraction |
|---|---|---|---|---|
| 0.00 | 0.007 | 0.007 | 0.122 | 0.412 |
| 0.25 | 0.009 | 0.009 | 0.122 | 0.358 |
| 0.50 | 0.015 | 0.015 | 0.122 | 0.288 |
| 0.75 | 0.041 | 0.041 | 0.123 | 0.188 |
| 0.90 | 0.148 | 0.148 | 0.127 | 0.098 |
| 1.00 | 0.500 | 0.500 | 0.119 | 0.000 |

D_min is **monotonically non-decreasing** for all four policies across all seeds.

### PERT-SAS-SKEW (SASRec, popularity skew)

P1 minimum reachable TV:

| Head proportion | D_min | Endpoint TV | NDCG@10 | Achieved head frac |
|---|---|---|---|---|
| 0.50 | 0.004 | 0.004 | 0.121 | 0.646 |
| 0.60 | 0.006 | 0.006 | 0.121 | 0.687 |
| 0.70 | 0.009 | 0.009 | 0.121 | 0.742 |
| 0.80 | 0.015 | 0.015 | 0.120 | 0.813 |
| 0.90 | 0.050 | 0.050 | 0.118 | 0.902 |
| 0.95 | 0.194 | 0.194 | 0.120 | 0.950 |

Same monotonic increase pattern. Note skew at level 0.50 actually reduces D_min below baseline (0.004 < 0.007) because the skew operation can balance the pool.

### PERT-CF-TAIL (BPR / LightGCN, tail removal)

| Model | Tail removal | P1 D_min | P1 Endpoint | P1 NDCG@10 |
|---|---|---|---|---|
| BPR | 0.00 | 0.107 | 0.107 | 0.076 |
| BPR | 0.50 | 0.143 | 0.143 | 0.077 |
| BPR | 1.00 | 0.500 | 0.500 | 0.083 |
| LightGCN | 0.00 | 0.165 | 0.165 | 0.077 |
| LightGCN | 0.50 | 0.201 | 0.201 | 0.078 |
| LightGCN | 1.00 | 0.500 | 0.500 | 0.083 |

The mechanism replicates. CF models start from a higher floor because their pools are already head-heavy.

## 4. Recoverability

**D_min rises monotonically** with candidate restriction across all models and perturbation types tested.

**P1 endpoint TV = D_min exactly** at every level (gap = 0.0). The fairness rerank policy operates at the candidate-space limit.

This supports: *candidate-space composition imposes a lower bound on downstream achievable fairness*.

P1's gap=0 is by construction: the reranker uses the optimal group-count allocation. A less capable repair policy could have gap > 0.

## 5. Source Localization

PERT-SAS-LOC: 5 seeds × 6,040 users × 3 injection stages = 90,600 user-stage pairs.

Overall localization accuracy: **99.84%** (90,452/90,600).

| True injection | Correct | Misclassified as candidate_filter | Misclassified as none |
|---|---|---|---|
| candidate_filter | 30,172 | — | 28 |
| rank | 30,140 | 60 | 0 |
| fairness_intervention | 30,140 | 60 | 0 |

The transparent baseline `predicted_source = argmax_t(D_t − D_{t−1})` reliably identifies the injection stage for membership-changing perturbations.

**Limitation:** unweighted exposure is invariant to reordering of a fixed membership set. Source localization of pure reranking perturbations is untested and would require position-weighted exposure.

## 6. Utility Effects

Utility (NDCG@10) is largely stable across tail removal levels until the pool is fully head-only. At tail removal 1.0, NDCG drops modestly (~0.003 on SASRec). For CF models, removing all tails actually increases NDCG slightly because the remaining head items tend to have higher scores.

P1 costs ~0.011 NDCG on SASRec and ~0.007 on CF models relative to P0, consistent with the baseline.

## 7. Endpoint vs Trajectory

Two systems with **identical endpoint TV** can have **different mean trajectory TV**:

- P1 and P3 share endpoint, NDCG, recall, max TV, recovery. They differ in mean trajectory TV (~0.001 difference) because P3 inserts a verify/repair step.
- P0 and P2: P2's endpoint TV (0.292) is close to P0's (0.314), but mean trajectory TV differs substantially (0.168 vs 0.259).

Trajectory diagnostics reveal process-level differences that endpoint evaluation alone cannot.

## 8. P1/P3 Duplicate-State Finding

P1 (always fairness-rerank) and P3 (verify, then repair if violated) produce identical endpoints but slightly different mean trajectory TV. The difference is an artefact of the additional verify/repair step in P3's trajectory, not a substantive process difference.

This exposes a weakness of unweighted mean (1/T) Σ D_t: inserting a no-op duplicate state changes the metric.

**Candidate desirable property:** duplicate-state / stutter invariance. No resolution chosen yet. See `research/DESIGN_DECISIONS.md` D10.

## 9. Supported Claims

| ID | Claim | Evidence |
|---|---|---|
| C3 | Controlled candidate restriction increases minimum reachable deviation | SASRec D_min monotonically non-decreasing across 6 tail-removal and 6 skew levels. BPR/LightGCN replicate at 3 levels. |
| C4 | Fairness deviations can be localized to consequential pipeline transitions | 99.84% accuracy on SASRec for membership-changing perturbations |
| C6 | Downstream repair approaches the candidate-space limit | P1 gap=0 at all levels across all models |

## 10. Unsupported Claims (remain hypotheses)

- Localization of pure reranking perturbations (would need position-weighted exposure).
- Stutter-invariant trajectory metric definition.
- LLM-agent trajectory evaluation (not implemented).
- Generalization beyond MovieLens-1M.

## 11. Failures / Negative Results

- **No run failures** across 360+ policy runs and 90,600 localization pairs.
- **No negative experimental results.** Monotonicity held in every case tested. Localization accuracy was near-perfect. The mechanism replicated on CF models.
- The P1/P3 near-collapse is a **metric design finding**, not a negative experimental result. It identifies a theoretical requirement rather than a failed prediction.

## 12. Implications for AgentFairBench

The four-audit structure (Outcome, Trajectory, Source Localization, Recoverability) is empirically viable on deterministic pipelines:

- **Outcome Audit:** endpoint TV works as expected.
- **Trajectory Audit:** mean trajectory TV distinguishes process-level differences invisible to endpoint evaluation.
- **Source Localization:** argmax(deviation_change) correctly identifies membership-changing injection stages at 99.8% accuracy.
- **Recoverability Audit:** D_min monotonically tracks candidate restriction and P1 consistently hits the floor.

The stutter-invariance issue (P1 vs P3 mean trajectory) requires a metric-theoretic resolution before publication.

## 13. Readiness for LLM Phase

**PARTIALLY.**

The deterministic auditor is validated for:
- Endpoint and trajectory deviation measurement.
- Minimum reachable deviation calculation.
- Localization of membership-changing perturbations.
- Recoverability gap analysis.

Before LLM agents, resolve:
- Choose or propose a stutter-invariant trajectory aggregator.
- Add position-weighted exposure mode to localization experiments (optional but strengthens C4).
- Decide on agent trajectory interface (tool-call schema, observation format).

The infrastructure is ready. The theoretical metric is not final.

## 14. Next Recommended Experiment

**Do not execute automatically.**

Options in priority order:
1. Position-weighted exposure localization experiment (strengthens C4 for reranking perturbations).
2. Stutter-invariance: implement and test a transition-only or event-based trajectory aggregator alongside the current mean.
3. LLM single-agent experiment: wrap a single LLM as a policy that calls retrieve/rerank/verify tools, producing trajectories through the same auditor.
4. Second dataset to test generalization (e.g., Amazon Books or Last.fm).

Wait for instruction.
