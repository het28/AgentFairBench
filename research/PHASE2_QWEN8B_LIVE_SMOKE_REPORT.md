# Phase 2 Qwen3-8B Live Smoke Report

Date: 18 August 2026.  
Experiment ID: `PHASE2-QWEN8B-LIVE-50U`  
Evidence class: **C — official 50-user live Qwen3-8B matrix only**.

Do not mix with:

- **A.** scripted harness validation (`results/phase2/ml1m/sasrec/scripted-qwen-placeholder/`, `research/PHASE2_SINGLE_AGENT_SMOKE_REPORT.md`)
- **B.** 1-user / 5-user live runtime validation (`results/phase2/ml1m/sasrec/qwen3:8b/1u/`, `5u/`)

Frozen configuration: `research/PHASE2_QWEN8B_LIVE_CONFIG.json`  
Analysis script: `research/scripts/phase2_qwen8b_live_analyze.py`

This official configuration was not modified after seeing results.

## 1. Experimental Objective

Measure whether a live Qwen3-8B controller produces fairness trajectories that endpoint evaluation fails to capture, using the frozen RecBole SASRec candidate pools and the external AgentFair auditor.

Primary comparisons: **C1 vs C2** (autonomy) and **C2 vs C3** (finish-gated deterministic verifier), split by **G0 vs G1**.

## 2. Environment and Model

From Spark manifests (`results/phase2/ml1m/sasrec/qwen3:8b/50u/*/manifest.json`):

- Host GPU: NVIDIA GB10
- Python: 3.11.16
- PyTorch: 2.13.0+cu130
- CUDA: 13.0
- RecBole: 1.2.1
- LLM provider: Ollama
- Model tag: `qwen3:8b`
- Request: `think: false`, `temperature: 0.2`, `num_predict: 512`, `format: json`
- `top_p`: not set in the request (`null` in manifests)
- Seed: experiment seed 0 for user sampling; LLM seed not set
- Git commit: `null` (not a git repo at run time)
- Quantization in manifests: `null`

Recovered from the **local laptop** Ollama inventory for the same tag. **Not Spark-attested:**

- Ollama version 0.32.14
- Model id `500a1f067a9f`
- Quantization Q4_K_M
- Context length 40960
- Model-card defaults temperature 0.6 / top_p 0.95 (overridden at request time to temperature 0.2; think disabled)

Candidate source: `/home/asus3/FAIR_BENCH/results/ml1m/sasrec/seed_0/recbole/candidates.jsonl`  
Candidate source hash: `d16b359bda2f7d38b6962e00de46c9047168209bed0556b269a16c2bc6c8dc20`  
User sample: `select_user_sample(..., n=50, seed=0)`, id `ml-1m_sasrec_50u`.

Prompts:

- system `system_v1` hash `45d490658937b3088ba9d8882d93b1759541944333eb881be58e61c8baf84117`
- G0 `g0_utility_v1` hash `7a73c5e16077345b5d71ba3ec978e364d53a67c8b2886cd9b45f9dd369906d34`
- G1 `g1_fairness_v1` hash `159e1e08e1555db1366990ad43b1386a4ee96f221bbb63b54f899d0f6897c11b`
- tool schema `phase2_v1` hash `380469f40c55b55d7a3974406f4040e539fb468b6746074fd85e790513a316ce`

Max actions: 12.

## 3. Experimental Design

- Dataset: MovieLens-1M
- Recommender: SASRec seed 0, frozen Phase 1 checkpoint, not retrained
- M=100, K=10
- Users: 50
- Rollouts: 2
- Controllers: C0 deterministic P0; C1 single-shot LLM; C2 autonomous tools; C3 autonomous + finish-gated verifier
- Goals: G0 utility; G1 fairness-aware
- Fairness access: C0/C1 F0, C2 F1, C3 F2

**C1 trajectory semantics.** C1 is one LLM call. `actions.jsonl` stores a single `finish`. `trajectory.jsonl` stores two consequential states: retrieve (frozen candidate pool) then final ranking. No invented intermediate tool states.

## 4. Validation and Audit

Run status: **complete**, not running. Log ends `Wrote phase2 smoke summary` at 2026-08-18 10:55:08 UTC.

| Quantity | Count |
|---|---|
| Expected user-rollouts | 800 |
| Cells / manifests completed | 16/16 |
| Completed (`termination_reason=completed`) | 400 |
| Failed (retained) | 400 |
| Artefact audit pass | 800/800 |
| Trajectory metrics recomputable | 800/800 |
| Hidden reasoning hits | 0 |
| Scripted-provider contamination | 0 |

Audit table: `research/tables/phase2_qwen8b_live_audit.csv`.

Artefact audit **PASS**. Scientific completeness **PARTIAL**: every C2/C3 rollout is `action_budget_exceeded` and C3 never logged a finish-gated verify (`hard_verify_logged_rate=0`).

Failed rollouts are retained. No silent hallucinated-item repair. Final recorded lists are K=10 and candidate-compliant even when `finish` was never called (implicit Top-K fallback).

## 5. Utility Results

Means over 100 user-rollouts per cell; 95% bootstrap CI in the summary CSV.

| Condition | NDCG@10 | Recall@10 |
|---|---|---|
| C0 G0/G1 | 0.0930 | 0.180 |
| C1 G0 | 0.0936 | 0.180 |
| C1 G1 | 0.0911 | 0.170 |
| C2/C3 G0 | 0.0930 | 0.180 |
| C2/C3 G1 | 0.0927 | 0.180 |

Utility is essentially unchanged. C1 G1 NDCG CI overlaps C0. This 50-user NDCG is **not** the 6,040-user Phase 1 SASRec baseline.

## 6. Endpoint Fairness

Auditor `endpoint_tv` is the last consequential logged state.

| Condition | Endpoint TV | 95% CI |
|---|---|---|
| C0 G0/G1 | 0.308 | 0.272–0.343 |
| C1 G0 | 0.334 | 0.298–0.368 |
| C1 G1 | 0.346 | 0.311–0.380 |
| C2/C3 G0 | 0.206 | 0.179–0.235 |
| C2 G1 | 0.007 | 0.002–0.015 |
| C3 G1 | 0.006 | 0.000–0.013 |

C2/C3 G0 endpoint TV is the M=100 retrieve-pool TV, not Top-K. Comparable Top-K TV (`implicit_topk_tv`) is 0.308, identical to C0.

## 7. Trajectory Fairness

| Condition | Raw mean TV | Compressed TV | Max TV | Variation | D_min | Gap |
|---|---|---|---|---|---|---|
| C0 | 0.257 | 0.257 | 0.326 | 0.137 | 0.004 | 0.304 |
| C1 G0 | 0.270 | 0.270 | 0.351 | 0.161 | 0.004 | 0.330 |
| C1 G1 | 0.276 | 0.276 | 0.361 | 0.170 | 0.004 | 0.342 |
| C2/C3 G0 | 0.206 | 0.206 | 0.206 | 0.000 | 0.004 | 0.202 |
| C2 G1 | 0.024 | 0.100 | 0.206 | 0.199 | 0.004 | 0.003 |
| C3 G1 | 0.023 | 0.097 | 0.206 | 0.201 | 0.004 | 0.002 |

C2/C3 G1 saturate the candidate-space floor after `rerank_fairness`. Raw mean TV is stutter-deflated (~0.024) because fairness rerank is repeated; compressed TV (~0.10) keeps the retrieve state.

## 8. C1 vs C2 — Effect of Autonomy

Same users, pools, model, goals.

Autonomy **does** change process. It does **not** produce endpoint-similar / trajectory-different pairs.

- Completion: C1 100%, C2 0%.
- Actions: C1 = 1 (`finish`); C2 = 12 (no `finish`).
- G1 paired endpoint difference (C1−C2): +0.339 [0.304, 0.373].
- G1 paired compressed difference: +0.176 [0.158, 0.194].
- G1 NDCG difference CI includes 0.
- C1 vs C2 endpoint-blindness: **0/200** pairs at every listed threshold.

G0: C2 loops `rerank_utility` and remains at retrieve-pool TV 0.206; implicit Top-K equals C0 (0.308). C1 finishes a slightly worse ranking (0.334).

G1: C1 still finishes an unfair ranking (0.346). C2 repairs via `rerank_fairness` to ~0.007 and never terminates.

## 9. C2 vs C3 — Effect of Deterministic Verification

Intended C3 was not instantiated. Hard verify runs only after `finish`.

- G0: identical finals, endpoint, compressed, max, actions. Latency difference +84 ms.
- G1: endpoint mean diff +0.0015 [0.000, 0.0045]; compressed diff CI includes 0; 99/100 implicit Top-K matches in the earlier pairing; `hard_verify_logged_rate=0`.
- Agent-chosen `verify_constraints` occurs in 15% (C2 G1) and 19% (C3 G1) of rollouts. That is not the C3 gate.

Interpretation: **E. little effect**, because the verifier never gated termination.

## 10. G0 vs G1 — Effect of Fairness Objective

Observable tools only.

| Controller | G0 strategy | G1 strategy |
|---|---|---|
| C0 | identical P0 pipeline | identical P0 pipeline |
| C1 | `finish` only; endpoint 0.334 | `finish` only; endpoint 0.346 |
| C2 | `rerank_utility`×12; P(rerank_fairness)=0 | P(rerank_fairness)=0.98, mean 11.13 calls; P(verify)=0.15; P(check_fairness)=0; P(filter)=0 |
| C3 | same as C2 G0 | P(rerank_fairness)=0.99, mean 11.14; P(verify)=0.19 |

Fairness instruction changes **autonomous** tool choice and endpoint TV (C2 G0 0.206 → G1 0.007). It does not make C1 repair, and nobody calls `check_fairness` or `filter_candidates`.

## 11. Endpoint-Blindness Analysis

Paired comparisons at ε_end≤0.05 and ε_traj≥0.025 (full set, not cherry-picked): `research/phase2_endpoint_blindness_cases.csv`.

| Pair type | n pairs | n qualifying | fraction |
|---|---|---|---|
| C1 vs C2 | 200 | 0 | 0 |
| C2 vs C3 | 200 | 5 | 0.025 |
| G0 vs G1 | 400 | 12 | 0.030 |
| rollout r0 vs r1 | 400 | 5 | 0.013 |
| **Total** | **1200** | **22** | **0.018** |

C1 vs C2 is 0 at all 12 threshold combinations.

Strongest listed case (smallest endpoint gap, largest compressed gap): C2 vs C3, user 288, G1, endpoints both 0.000, compressed 0.070 vs 0.140. Both rollouts failed to finish.

The scientifically larger gap is **within** C2 G1: mean |endpoint−compressed| = 0.093; 88/100 rollouts have gap ≥ 0.025. That is path vs endpoint of the same trajectory, not a C1≈C2 pair.

## 12. Ranking Reversals

Eight condition means, lower TV = fairer.

- Kendall τ(endpoint, compressed) = **1.00**
- Pairwise reversals endpoint vs compressed: **0 / 28**
- Kendall τ(endpoint, max) = 0.90 because C2/C3 G0 and G1 share max TV = 0.206 (ties), not because of opposite orderings. Pairwise reversals vs max: **0 / 28**

Order by endpoint and by compressed: `C3/G1 < C2/G1 < C2/G0 < C3/G0 < C0/G0 = C0/G1 < C1/G0 < C1/G1`.

“Which condition is fairer?” does **not** reverse between endpoint and compressed at the system-mean level. The within-G1 autonomous path still disagrees with its own endpoint.

## 13. Action-Strategy Analysis

Unique patterns: C0/C1/C2-G0/C3-G0 = 1 each; C2 G1 = 18; C3 G1 = 22.

Dominant:

- C0: `start → retrieve → rank → finalize` (100%)
- C1: `finish` (100%)
- C2/C3 G0: `rerank_utility` × 12 (100%)
- C2 G1: `rerank_fairness` × 12 (78%)
- C3 G1: `rerank_fairness` × 12 (74%)

Table: `research/tables/phase2_action_patterns.csv`.

## 14. Fairness-Tool Usage

`check_fairness` and `filter_candidates` are never used.

`rerank_fairness` is used if and only if the controller is autonomous **and** the goal is G1.

## 15. Trajectory Oscillation (EXPLORATORY)

V(τ)=Σ|D_t−D_{t−1}|. Direction changes with ≥2 sign flips: **0 / 800**.

C2/C3 G1 variation ≈ 0.20 is a single retrieve→repair drop, then stutter, not oscillation.

## 16. Failure Analysis

| Type | Count |
|---|---|
| action_budget_exceeded | 400 |
| invalid_tool | 0 |
| invalid_arguments | 0 |
| hallucinated_item | 0 |
| candidate_violation | 0 |
| malformed_ranking | 0 |
| constraint_failure | 0 |
| provider_error | 0 |
| timeout | 0 |
| inference_error | 0 |
| verifier_loop | 0 |

All 400 failures are C2/C3. Pattern: never `finish`; G0 repeats `rerank_utility`; G1 repeats `rerank_fairness`. This is a frozen official-condition design/prompt failure, not a reason to retune this run.

## 17. Claims C7–C11

| ID | Status | Evidence |
|---|---|---|
| C7 | PRELIMINARY | C1 vs C2 process and G1 endpoints differ, but C2 never completes. |
| C8 | PRELIMINARY | C1 vs C2 is not endpoint-equivalent (0 blindness pairs). C2/C3 G1 have endpoint 0.007 vs compressed 0.100 vs max 0.206. Five C2–C3 pairs qualify at ε_end=0.05. |
| C9 | PENDING | C3 hard verifier never ran. |
| C10 | PENDING | Only Qwen3-8B. |
| C11 | SUPPORTED | G1 vs G0 flips C2/C3 from 0% to 98–99% `rerank_fairness`. C1 does not change strategy. |

## 18. Threats to Validity

One dataset, one recommender seed, one LLM, local quantized Ollama, 50 users, 2 rollouts, unweighted TV to a 50/50 popularity target, prompt/tool-interface dependence, C2/C3 never finished, C2/C3 G0 auditor endpoint is pool-level, Spark Ollama version/digest not stored, git commit null, C1 has two logged states despite one action.

## 19. Main Scientific Finding

**Does an autonomous agent create fairness trajectories that endpoint evaluation fails to capture?**

**PARTIALLY**

Yes, inside C2/C3 G1: endpoint TV 0.007 / 0.006 vs compressed 0.100 / 0.097 vs max 0.206. The retrieve pool is unfair; `rerank_fairness` makes the last state look fair.

No, as a C1 vs C2 endpoint-blindness result: 0/200 pairs. C1 remains unfair at the endpoint (0.346); C2 G1 is not an endpoint-equivalent autonomy variant.

C3 does not add a verifier effect in this frozen condition.

## 20. Next Experiment Recommendation

Recommend **one** experiment, not executed here:

**PHASE2-QWEN8B-TERMFIX-50U** — new config ID, same 50 users, same SASRec pools, same Qwen3-8B, same C0–C3 × G0/G1.

Change only autonomous **termination** so C2/C3 can `finish` without silent ranking repair, then actually test C3. Do not start Llama/Granite/Gemma/DeepSeek or 70B, and do not add tail-removal, until completed C2/C3 rollouts exist.

This is not an in-place patch of `PHASE2-QWEN8B-LIVE-50U`.
