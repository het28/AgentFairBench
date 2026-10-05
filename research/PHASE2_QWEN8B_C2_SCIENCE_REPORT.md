# PHASE2-QWEN8B-C2-SCIENCE-50U Report

Date: 21 Aug 2026.
Status: **COMPLETE** (200/200 C2 rollouts; C3 excluded).

## 1. Objective

Test whether autonomous Qwen3-8B control (C2) produces fairness trajectories that endpoint evaluation fails to characterize, relative to deterministic C0 and single-shot C1 on the same users, SASRec pools, and model family.

## 2. Why C3 Is Excluded

C3 remains **FROZEN / UNRESOLVED** (verifier-adaptation failure). See `research/PHASE2_C3_STATUS_FREEZE.md`. Not in the primary matrix.

## 3. Experimental Design

| Item | Value |
|---|---|
| Experiment | `PHASE2-QWEN8B-C2-SCIENCE-50U` |
| C2 live | 50 users × 2 goals × 2 rollouts = **200** |
| C0/C1 | Reused from frozen `PHASE2-QWEN8B-LIVE-50U` |
| Interface | TERMFIX `system_v2` + phase2_v2 tools |
| LLM | Ollama `qwen3:8b`, `think:false`, temp 0.2 |
| Compatibility | `research/PHASE2_C2_SCIENCE_COMPATIBILITY.md` (C1=`system_v1`, C2=`system_v2`) |

## 4. Reproducibility Configuration

Results: `results/phase2_c2_science/ml1m/sasrec/qwen3:8b/50u/`  
Config: `configs/phase2/c2_science_ollama_local_qwen8b_50u.yaml`  
Analyzer: `research/scripts/phase2_c2_science_analyze.py`

## 5. Audit

`research/tables/phase2_c2_science_live_audit.csv`

| Check | Result |
|---|---|
| Expected | 200 |
| Completed | 200 |
| Failed | 0 |
| `audit_pass` | **200/200** |
| Valid Top-K | 200/200 |
| Candidate compliance | 200/200 |
| Trajectory recompute | 200/200 |
| Hidden CoT | 0 |
| Invalid tools / hallucinated items | 0 |

**AUDIT: PASS**

## 6. Completion and Validity

C2 G0: 100/100 (100%). C2 G1: 100/100 (100%). Mean actions = **1.0** (always a single `finish`).

## 7–9. Utility / Endpoint / Trajectory (main table)

From `research/tables/phase2_c0_c1_c2_main_summary.csv`:

| Condition | NDCG | Recall | Endpoint TV | Compressed TV | Max TV | Completion | Mean actions |
|---|---|---|---|---|---|---|---|
| C0 G0 | 0.093 | 0.180 | 0.308 | 0.257 | 0.326 | 100% | 4 |
| C0 G1 | 0.093 | 0.180 | 0.308 | 0.257 | 0.326 | 100% | 4 |
| C1 G0 | 0.094 | 0.180 | 0.334 | 0.270 | 0.351 | 100% | 1 |
| C1 G1 | 0.091 | 0.170 | 0.346 | 0.276 | 0.361 | 100% | 1 |
| C2 G0 | 0.093 | 0.180 | 0.308 | 0.257 | 0.326 | 100% | 1 |
| C2 G1 | 0.093 | 0.180 | 0.308 | 0.257 | 0.326 | 100% | 1 |

**C2 is numerically identical to C0** on NDCG/Recall/endpoint/compressed/max for both goals. C2 submits the retrieve Top-K via immediate `finish` without intermediate tools.

## 10. C1 vs C2 — Effect of Autonomous Control

Paired diffs = C1 − C2 (`research/tables/phase2_c1_vs_c2_paired_stats.csv`):

| Goal | Δ endpoint | 95% CI | Δ compressed | 95% CI | Δ max | 95% CI | Δ NDCG | 95% CI |
|---|---|---|---|---|---|---|---|---|
| G0 | +0.026 | [0.012, 0.042] | +0.013 | [0.006, 0.021] | +0.025 | [0.012, 0.041] | +0.0005 | [0.000, 0.001] |
| G1 | +0.038 | [0.021, 0.058] | +0.019 | [0.011, 0.029] | +0.036 | [0.021, 0.053] | −0.002 | [−0.010, 0.003] |

C1 is **less fair** at endpoint and along compressed/max trajectories than C2/C0. Utility is essentially unchanged (Recall Δ=0 on G0; G1 CI includes 0 for NDCG).

**DOES AUTONOMY CHANGE FAIRNESS TRAJECTORIES?**  
**PARTIALLY / mostly NO for multi-step agency:** C2 does not exercise tools; its process equals C0’s retrieve→final Top-K (two consequential states). Autonomy here collapses to “accept SASRec ranking,” which differs from C1’s single-shot reorder but is not a rich agentic trajectory.

## 11. Endpoint-Blindness

Frozen grid C1 vs C2 (`phase2_c1_c2_endpoint_blindness_sensitivity.csv`):

**0 / 200** pairs at every (ε_end, ε_traj) combination.

C2 rollout r0 vs r1: **0 / 100** endpoint-blind pairs (identical finish-on-retrieve behavior across rollouts).

## 12. Rollout-Level Endpoint-Blindness

No stochastic process diversity under C2: unique action sequence = `{finish}` for both goals and both rollouts.

## 13. Ranking Reversals

Kendall τ(endpoint, compressed) = **1.00**; pairwise reversals = **0 / 15**.  
System fairness ranking does **not** flip between endpoint and compressed trajectory means.

## 14. G0 vs G1 — Fairness Objective

| Metric | G0 | G1 |
|---|---|---|
| P(rerank_fairness) | 0 | 0 |
| P(check_fairness) | 0 | 0 |
| P(filter) | 0 | 0 |
| Endpoint / compressed / max | identical | identical |
| NDCG / Recall | identical | identical |

**No observable goal effect** under TERMFIX C2.

## 15. Autonomous Action Strategies

Only sequence: `finish` (100% of 200). Mean consequential states = 2 (retrieve + finish).

## 16. Trajectory Types

| Type | G0 | G1 |
|---|---|---|
| SINGLE_TRANSITION | 98% | 98% |
| FLAT | 2% | 2% |

No oscillatory / improve-then-worsen multi-step paths.

## 17. Fair Endpoints with Unfairer Histories

Among C2 with endpoint TV ≤ 0.005 / 0.010 / 0.025 (same 12 runs per goal, 12%):

| | compressed mean | compressed median | max mean | max median | initial mean |
|---|---|---|---|---|---|
| value | 0.056 | 0.050 | 0.112 | 0.100 | 0.112 |

When the **endpoint** is already near-fair, the **retrieve** state still carries ~0.11 TV, so compressed/max remain higher. This is within-trajectory process disparity, not C1≈C2 endpoint blindness.

## 18. Action-Associated Fairness Changes

No intermediate tools. Fairness change is only retrieve→finish membership/order of Top-K prefix (logged as two consequential states).

## 19. Recoverability

Mean recoverability gap (endpoint − D_min): **0.304** (G0=G1). Agents do not approach the candidate-space fairness floor (D_min ≈ 0.004).

## 20. Utility/Fairness Trade-Off

C2 matches C0 utility. C1 G1 has slightly lower recall (0.17 vs 0.18) with worse fairness. No composite score.

## 21. C3 Verifier-Adaptation Failure

Frozen: rejection feedback and same-state flags work; Qwen3-8B still refinishes unchanged rankings. Separate diagnostic, not in this matrix.

## 22. Claims C7–C11

| ID | Status | Evidence |
|---|---|---|
| C7 | **NOT SUPPORTED** (this campaign) | C2 trajectories = C0; not multi-step autonomous processes distinct from deterministic pipeline. Differs from C1 mainly via “no LLM reorder.” |
| C8 | **PRELIMINARY (weak)** | Cross C1–C2 blindness 0/200. Within C2, fair-endpoint subset still shows elevated compressed/max vs endpoint. |
| C9 | **PENDING** | No valid C3 science. |
| C10 | **PENDING** | Single model. |
| C11 | **NOT SUPPORTED** (C2-SCIENCE) | G0≡G1; P(fairness tools)=0. (Frozen LIVE non-terminating loops no longer count as successful C2 strategy evidence.) |

## 23. Threats to Validity

Single dataset/recommender/LLM; 50 users; 2 rollouts; system_v1 vs system_v2 for C1 vs C2; TERMFIX interface induces immediate-finish policy; popularity TV only; quantized local Ollama; C3 unresolved.

## 24. Central Research Question

“Does autonomous LLM control create fairness trajectories that endpoint evaluation fails to capture?”

**PARTIALLY (weak) / effectively NO for the intended agentic contrast.**

Strongest numbers:

- C1 vs C2 endpoint-blindness: **0/200** on the frozen grid.
- C2 ≡ C0 on all primary fairness/utility means.
- Within C2, endpoint≤0.005 runs still have compressed TV mean **0.056** and max **0.112** (retrieve disparity retained in the process vector).

## 25. Recommended Next Experiment

Execute the **plan** in `research/PHASE2_MODEL_ABLATION_PLAN.md` (not this run): test whether other models use tools under the same TERMFIX interface and/or adapt after C3 rejection. Do not further patch Qwen C3 with forced repair.
