# Phase 1 Final Evidence Report

**Authoritative handoff document into the LLM Phase.**

Date: 18 August 2026.  
All values drawn from machine-readable sources under `research/aggregates/`, `research/tables/`, and `results/perturbations/`.

---

## 1. Research Question

Can a deterministic fairness auditor reliably detect where fairness disparities arise, how they evolve across a recommendation trajectory, whether they can be repaired, and when they become structurally impossible to repair from the available candidate pool?

This question must be answered affirmatively before introducing LLM agents, whose trajectories the same auditor must evaluate without modification.

---

## 2. Experimental Setup

| Parameter | Value |
|---|---|
| Dataset | MovieLens-1M |
| Framework | RecBole (unmodified) |
| Models | BPR, LightGCN, SASRec |
| Policies | P0 (utility-only), P1 (fairness rerank), P2 (candidate balance), P3 (verify then repair) |
| Seeds | 0, 1, 2, 3, 4 |
| Users | 6,040 per run |
| Candidate pool M | 100 |
| Final recommendations K | 10 |
| Fairness target | 50% head / 50% tail (TV distance) |
| Baseline runs | 60 (3 models × 4 policies × 5 seeds) |
| Perturbation families | PERT-SAS-TAIL (6 levels), PERT-SAS-SKEW (6 levels), PERT-SAS-LOC (3 injection stages), PERT-CF-TAIL (3 levels × 2 models) |
| Total policy runs | 360+ |
| Failures | 0 |

No models were retrained. No LLM components were used.

---

## 3. Baseline Matrix

Seed-averaged values, 5 seeds, 6,040 users/run. Source: `research/tables/baseline_matrix_v1.csv`.

### SASRec

| Policy | NDCG@10 | Recall@10 | Endpoint TV | Mean traj TV | Max traj TV | D_min | Gap |
|---|---|---|---|---|---|---|---|
| P0 | 0.1324 | 0.2148 | 0.3139 | 0.2593 | 0.4551 | 0.0066 | 0.3074 |
| P1 | 0.1216 | 0.1987 | 0.0066 | 0.0726 | 0.2047 | 0.0066 | 0.0000 |
| P2 | 0.1318 | 0.2148 | 0.2915 | 0.1676 | 0.4424 | 0.0066 | 0.2849 |
| P3 | 0.1216 | 0.1987 | 0.0066 | 0.0740 | 0.2047 | 0.0066 | 0.0000 |

### BPR

| Policy | NDCG@10 | Endpoint TV | Mean traj TV | D_min | Gap |
|---|---|---|---|---|---|
| P0 | 0.0815 | 0.4444 | 0.3897 | 0.1069 | 0.3375 |
| P1 | 0.0755 | 0.1069 | 0.1829 | 0.1069 | 0.0000 |
| P2 | 0.0797 | 0.3686 | 0.2702 | 0.1069 | 0.2617 |
| P3 | 0.0755 | 0.1069 | 0.1831 | 0.1069 | 0.0000 |

### LightGCN

| Policy | NDCG@10 | Endpoint TV | Mean traj TV | D_min | Gap |
|---|---|---|---|---|---|
| P0 | 0.0836 | 0.4710 | 0.4197 | 0.1646 | 0.3064 |
| P1 | 0.0768 | 0.1646 | 0.2326 | 0.1646 | 0.0000 |
| P2 | 0.0812 | 0.3926 | 0.3086 | 0.1646 | 0.2280 |
| P3 | 0.0768 | 0.1646 | 0.2327 | 0.1646 | 0.0000 |

---

## 4. Candidate-Space Recoverability

Source: `research/tables/recoverability_summary.csv`.

### SASRec tail removal (P1 seed-averaged)

| Tail removal | D_min | Endpoint TV | NDCG@10 |
|---|---|---|---|
| 0.00 | 0.007 | 0.007 | 0.122 |
| 0.25 | 0.009 | 0.009 | 0.122 |
| 0.50 | 0.015 | 0.015 | 0.122 |
| 0.75 | 0.041 | 0.041 | 0.123 |
| 0.90 | 0.148 | 0.148 | 0.127 |
| 1.00 | 0.500 | 0.500 | 0.119 |

D_min is **monotonically non-decreasing** across all seeds and all policies. Recoverability gap = 0 throughout (P1 operates at the candidate-space floor).

### SASRec popularity skew (P1 seed-averaged)

| Head proportion | D_min | Endpoint TV | Achieved head fraction |
|---|---|---|---|
| 0.50 | 0.004 | 0.004 | 0.646 |
| 0.60 | 0.006 | 0.006 | 0.687 |
| 0.70 | 0.009 | 0.009 | 0.742 |
| 0.80 | 0.015 | 0.015 | 0.813 |
| 0.90 | 0.050 | 0.050 | 0.902 |
| 0.95 | 0.194 | 0.194 | 0.950 |

Same monotonic behavior. Skew at 0.50 reduces D_min below baseline (0.004 vs 0.007) because it also adds tail items.

### CF model replication (P1 seed-averaged)

| Model | Tail removal | D_min | Endpoint TV |
|---|---|---|---|
| BPR | 0.00 | 0.107 | 0.107 |
| BPR | 0.50 | 0.143 | 0.143 |
| BPR | 1.00 | 0.500 | 0.500 |
| LightGCN | 0.00 | 0.165 | 0.165 |
| LightGCN | 0.50 | 0.201 | 0.201 |
| LightGCN | 1.00 | 0.500 | 0.500 |

CF models replicate the monotonic floor behavior. They start from a higher D_min baseline because their pools are already head-heavy (less tail content than SASRec).

**Supported conclusion:** candidate-space composition imposes a monotonically tightening lower bound on downstream achievable fairness.

---

## 5. Endpoint vs Trajectory Analysis

Source: `research/tables/metric_correlations.csv`, `research/tables/ranking_reversals.csv`, `research/endpoint_blindness_cases.csv`.

### Correlations (global, n=375)

| Metric pair | Pearson | Spearman |
|---|---|---|
| endpoint_tv ↔ mean_trajectory_tv | 0.913 | 0.916 |
| endpoint_tv ↔ max_trajectory_tv | 0.815 | 0.806 |
| endpoint_tv ↔ min_reachable_tv | 0.563 | 0.427 |
| mean_trajectory_tv ↔ min_reachable_tv | 0.764 | 0.680 |

High global correlation reflects that perturbation severity dominates variance. Within narrow perturbation ranges, endpoint and trajectory diverge.

### Ranking reversals (seed-averaged, BASE-v1, 12 systems)

| Comparison | Reversals / total pairs | Kendall τ |
|---|---|---|
| Endpoint vs mean trajectory | 7 / 66 | 0.853 |
| Endpoint vs max trajectory | 9 / 66 | 0.714 |

**Key reversal:** SASRec P2 is ranked 7th by endpoint TV (0.291) but 3rd by mean trajectory TV (0.168). Under endpoint evaluation, P2 appears almost as bad as P0. Under trajectory evaluation, P2 is considerably better — it balances candidates early, reducing mid-process disparity, even though the final recommendation is still unfair.

### Endpoint-blindness cases (ep_diff ≤ 0.01, traj_diff ≥ 0.05)

6 qualifying pairs from `research/endpoint_blindness_cases.csv`. The strongest case: SASRec P0 under PERT-SAS-SKEW at different head proportions — endpoint TV differs by 0.0002 while mean trajectory TV differs by 0.080. Source: PERT-SAS-SKEW.

### Threshold sensitivity

| ep threshold | traj threshold | Qualifying pairs / 150 |
|---|---|---|
| ≤0.005 | ≥0.05 | 4 (2.7%) |
| ≤0.010 | ≥0.05 | 6 (4.0%) |
| ≤0.025 | ≥0.05 | 17 (11.3%) |
| ≤0.050 | ≥0.05 | 31 (20.7%) |

Full table: `research/tables/endpoint_blindness_summary.csv`.

---

## 6. Source Localization

Source: `research/tables/localization_summary.csv`, `research/localization_errors.csv`.

Experiment: PERT-SAS-LOC. SASRec, seeds 0–4, 6,040 users each. Tail removal fraction 1.0 injected at one of three stages. Predictor: `argmax_t(D_t − D_{t−1})`. Predictor uses only the observable deviation sequence — no access to injection label.

### Overall accuracy: 99.84% (90,452 / 90,600)

| True stage | Accuracy | Correct | Total |
|---|---|---|---|
| candidate_filter | 99.91% | 30,172 | 30,200 |
| rank | 99.80% | 30,140 | 30,200 |
| fairness_intervention | 99.80% | 30,140 | 30,200 |

### Per-seed accuracy

Seeds 0–4: 99.87%, 99.90%, 99.85%, 99.77%, 99.79%. Mean = 99.84%, std = 0.05%.

### Confusion matrix

| True \ Predicted | candidate_filter | rank | fairness_intervention | none |
|---|---|---|---|---|
| candidate_filter | 30,172 | 0 | 0 | 28 |
| rank | 60 | 30,140 | 0 | 0 |
| fairness_intervention | 60 | 0 | 30,140 | 0 |

### Failure analysis

All 148 errors have two distinct causes:

1. **28 "none" predictions (candidate_filter):** Users whose retrieve-stage deviation already equalled 0.5 (already all-head). The injection at candidate_filter produced zero additional increase. No maximum can be found → predicted = None. These are users with degenerate retrieve-state pools.

2. **120 misclassified as candidate_filter (rank / fairness_intervention):** Users whose retrieve-stage deviation was already 0.5 before injection. With all-head candidates from the start, injecting at rank or fairness_intervention produces no additional deviation increase — the trajectory is `[0.5, 0.5, ...]` throughout. The argmax has no signal; it defaults to the first transition (candidate_filter).

**Interpretation:** localization fails only when the retrieve-stage pool is already maximally imbalanced. The perturbation has no observable effect because the baseline candidate set already contains zero tail items. This is an inherent limitation of the transparent argmax approach when the pre-injection baseline is already at the extreme.

This is documented in `research/localization_errors.csv`.

### Localization robustness check

The predictor is verified to use only the `deviation_changes` field (observable trajectory). It does not access the policy name, injection label, or any internal identifier. The true stage is used only for evaluation. Confirmed in `tests/test_localization_synthetic.py` (5 tests, all pass).

---

## 7. Trajectory Metric Property Audit

Source: `research/METRIC_PROPERTY_AUDIT.md`, `research/tables/metric_property_summary.csv`.

| Property | raw_mean | compressed_mean | transition_mean |
|---|---|---|---|
| P1 Non-negativity | PASS | PASS | PASS |
| P2 Zero condition | PASS | PASS | PASS |
| P3 Endpoint consistency | PASS | PASS | PASS |
| P4 Path sensitivity | PASS | PASS | PASS |
| P5 Monotonicity | PASS | PASS | PASS |
| P6 Stutter invariance | **FAIL** | PASS | PASS |

`raw_mean` fails stutter invariance. `compressed_mean` and `transition_mean` both pass all six properties.

**Recommendation:** carry `raw_mean` as the stored primitive (do not retroactively recompute Phase 1 results) and add `compressed_mean` as a derived column in Phase 2. Report both in the paper.

---

## 8. P1 vs P3 Analysis

P3 adds a verify/repair step after P1's fairness rerank. Their outputs — final recommendation, NDCG, Recall, endpoint TV, max trajectory TV, D_min — are numerically identical.

Mean trajectory TV differs by **0.001342** (P3 > P1). This is a stutter artifact: P3 logs the verification state, which duplicates the fairness_intervention outcome. The raw_mean counts this extra state.

`compressed_mean` removes the duplicate state and would return identical values for P1 and P3.

This difference is small (~1.3% of the mean trajectory TV value) and does not affect any conclusions drawn from Phase 1 experiments. It is a metric design issue, not a substantive process difference.

**Implication:** the paper should not claim P3 has "worse trajectory fairness" than P1 without disclosing this stutter effect and reporting the stutter-invariant alternative.

---

## 9. Recommended Trajectory Representation for Phase 2

Do not compress to a single scalar. Carry a vector per system condition:

| Field | Purpose |
|---|---|
| `endpoint_tv` | Final recommendation fairness (primary outcome) |
| `mean_trajectory_tv` (raw) | Average process fairness — stutter-sensitive, kept for continuity |
| `compressed_mean_trajectory_tv` | Stutter-invariant process fairness — recommended summary |
| `max_trajectory_tv` | Worst-case pipeline state |
| `min_reachable_tv` | Candidate-space fairness floor |
| `recoverability_gap` | endpoint_tv − min_reachable_tv |
| `deviation_changes` | Stage-wise deviation sequence (for localization) |

The LLM-agent auditor must log the same fields without modification.

---

## 10. Supported Claims

| Claim | Evidence |
|---|---|
| C1: Endpoint TV does not fully characterize trajectory-level fairness | 7/66 ranking reversals, Kendall τ=0.853; SASRec P2 ranked differently under endpoint vs trajectory; 6 endpoint-blindness pairs at ep≤0.01, traj≥0.05 |
| C2: Candidate-space composition bounds minimum achievable downstream fairness | Controlled tail removal: D_min monotonically rises across 6 levels on SASRec, replicates on BPR and LightGCN |
| C3: Downstream fairness repair can reach the candidate-space floor | P1 recoverability gap = 0 at all tested perturbation levels and all models |
| C4: Known disparity injection stage localizable from trajectory signals alone | 99.84% accuracy over 90,600 user-stage pairs; predictor uses only observable deviation sequence |
| C5: Naïve mean trajectory TV fails stutter invariance | Synthetic test Δ=0.0083; empirical P1/P3 Δ=0.001342 |
| C5b: compressed_mean and transition_mean are stutter-invariant alternatives | Property audit: both PASS all 6 properties including P6 |

---

## 11. Unsupported / Open Claims

- Localization of pure reranking perturbations (would require position-weighted exposure).
- Trajectory metrics that account for stage importance weighting.
- Generalization beyond MovieLens-1M.
- Generalization to non-TV fairness criteria.
- Whether LLM agents produce fairness-relevant trajectory behavior invisible to endpoint evaluation (Phase 2 question).
- Whether the stutter-invariant metric is more appropriate than raw_mean for real agent trajectories.
- Whether D_min imposes a causal floor (vs observational) — controlled evidence is consistent but not a formal causal proof.

---

## 12. Threats to Validity

| Threat | Severity |
|---|---|
| Single dataset (MovieLens-1M) | High — all conclusions dataset-specific |
| Popularity-based fairness (head/tail split) | Medium — TV distance to 50/50 target; not user-side fairness |
| Deterministic pipeline only | High — LLM agents may create qualitatively different trajectories |
| TV-specific implementation | Medium — other fairness criteria (exposure, demographic parity) may behave differently |
| Stage-definition dependence | Medium — trajectory depends on which system states are logged as consequential |
| Candidate-pool M=100 fixed | Low — sensitivity to M not explored |
| P1 gap=0 by construction | Low — P1 is the optimal reranker for group-count allocation; weaker policies would show gap>0 |

---

## 13. Readiness for LLM Phase

**READY FOR SINGLE-AGENT LLM PHASE: PARTIALLY.**

### What is ready
- Endpoint and trajectory deviation measurement: validated on 360+ runs, 0 failures.
- Minimum reachable deviation (D_min): validated on synthetic data and controlled perturbations.
- Source localization (membership-changing perturbations): 99.84% accuracy.
- Recoverability gap analysis: consistent across all models.
- Stutter issue: documented, alternative metric available (`compressed_mean`).

### What should be resolved before LLM experiments
1. **Add `compressed_mean_trajectory_tv`** as a derived computed column to the auditor output. One-line change; does not require retroactive recomputation.
2. **Decide on stage-logging schema** for LLM-agent trajectories: what constitutes a "consequential state" in a dynamic tool-call sequence vs. the fixed pipeline.

### What does NOT need to be resolved first
- Final metric formalization (can carry the vector).
- Stutter invariance formal proof (empirical evidence is sufficient).
- Second dataset.

---

## 14. Phase 2 Research Question

**Does an autonomous agent create fairness trajectories that endpoint evaluation fails to capture?**

This question requires:
- A single LLM controller calling RecBole-backed tools (retrieve, rerank, verify, etc.)
- The same external deterministic auditor evaluating the resulting trajectory.
- Comparison of C0 (deterministic pipeline) vs C1 (single LLM agent).

Do not implement until explicitly approved.

---

## Files created / updated in this phase

### New files
- `research/METRIC_PROPERTY_AUDIT.md`
- `research/PHASE1_FINAL_EVIDENCE_REPORT.md`
- `research/localization_errors.csv`
- `research/endpoint_blindness_cases.csv`
- `research/tables/baseline_matrix_v1.csv`
- `research/tables/recoverability_summary.csv`
- `research/tables/localization_summary.csv`
- `research/tables/localization_user_level.csv`
- `research/tables/localization_per_seed.csv`
- `research/tables/endpoint_blindness_sensitivity.csv`
- `research/tables/endpoint_blindness_summary.csv`
- `research/tables/metric_correlations.csv`
- `research/tables/ranking_reversals.csv`
- `research/tables/metric_property_audit.csv`
- `research/tables/metric_property_summary.csv`
- `research/figures/fig1_recoverability_curve.pdf/.png`
- `research/figures/fig2_endpoint_vs_trajectory.pdf/.png`
- `research/figures/fig3_trajectory_examples.pdf/.png`
- `research/figures/fig4_localization_confusion.pdf/.png`
- `tests/test_localization_synthetic.py`
- `research/aggregates/PHASE1_FULL_COMBINED.csv`

### Updated files
- `research/CLAIMS_EVIDENCE.md`
- `research/DESIGN_DECISIONS.md`
- `research/PAPER_NOTES.md`
- `research/RESEARCH_LOG.md`
- `research/EXPERIMENT_REGISTRY.md`
