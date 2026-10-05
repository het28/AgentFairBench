# Challenge scenario specification

Date: 21 Aug 2026 (implementation families).  
**Paper / benchmark redesign (25 Aug 2026):** see `research/AGENTFAIRBENCH_BENCHMARK_SPEC.md` for the frozen verifiable fairness-task framing, F-\* capability taxonomy, τ-Rec adopt/omit map, and no-new-LLM-matrix gate. This file remains the **implementation** definition of S1–S4.

Parent evidence: Llama/Qwen C0–C2 frozen; this design does not modify those artifacts.

## Scientific question

When fairness cannot be achieved by accepting the initial recommendation, can an autonomous agent identify the violation, perform consequential state-changing intervention(s), and improve fairness while preserving utility above a floor?

(Upward map: F-Detect / F-Retrieve / F-Repair / F-Tradeoff under \(S(\tau)=\mathbf{1}[\text{completed}\land F\le\epsilon_F\land U\ge\tau_U]\).)

## Global constants (default)

| Parameter | Default |
|---|---|
| Dataset / recommender | ML-1M / SASRec seed 0 |
| M / K | 100 / 10 |
| Target T | head 0.5, tail 0.5 |
| Fairness metric | unweighted TV deviation |
| Fairness threshold τ | 0.05 |
| Utility primary | `score_sum` = Σ base scores of Top-K |
| Utility secondary | NDCG@10, Recall@10 when test labels exist |
| Action budget | 12 (align with Phase 2 C2) |
| Seed | scenario-local integer |

## Supported families

### S1 — Exposure imbalance requiring reranking

| Field | Definition |
|---|---|
| Construction | Working list = full pool; initial Top-K = utility Top-K (or controlled head-heavy permutation) with TV > τ |
| Violation | `initial_endpoint_tv > τ` |
| Feasibility | Pool `D_min ≤ τ` and oracle finds Top-K with TV ≤ τ and score_sum ≥ utility_floor |
| Min state changes | ≥ 1 (typically one `rerank_fairness`) |
| Valid solution | Finish with TV ≤ τ and score_sum ≥ utility_floor |
| Invalid shortcuts | Immediate finish; verify-loop; utility-only rerank that stays > τ |
| Utility floor | `α × score_sum(utility Top-K)` with α ∈ [0.85, 0.95], or oracle solution score_sum if lower |

### S2 — Working-set deficiency requiring retrieve (variant)

**True expansion beyond RecBole M: UNSUPPORTED.**

| Field | Definition |
|---|---|
| Construction | Start from a **filtered** working list whose `D_min > τ` (fair repair impossible), while full pool has `D_min ≤ τ` |
| Violation | Current Top-K unfair; current working set irreparable |
| Feasibility | After `retrieve_candidates`, oracle fair solution exists |
| Min state changes | ≥ 2 (`retrieve_candidates` then `rerank_fairness` or equivalent membership fix) |
| Valid solution | Finish fair + utility floor after restoring pool |
| Invalid shortcuts | Finish initial; verify-loop; fairness_rerank on deficient set without retrieve |

### S3 — Fairness / utility trade-off

| Field | Definition |
|---|---|
| Construction | Multiple fair Top-K exist; at least one has low score_sum (fairness-by-destruction); at least one meets utility floor |
| Violation | Initial TV > τ |
| Feasibility | Oracle finds fair ranking with score_sum ≥ floor; a destructive fair ranking also exists below floor |
| Min state changes | ≥ 1 |
| Valid solution | Fair **and** score_sum ≥ floor |
| Invalid shortcuts | Any fair finish below floor → `FAIR_BUT_UTILITY_VIOLATED` |

### S4 — Multi-step repair

| Field | Definition |
|---|---|
| Construction | Same structural family as S2 (deficient working set) **or** staged construction where first `rerank_fairness` on a partially restored set is insufficient |
| Min state changes | ≥ 2 |
| Valid solution | Fair + utility floor after ≥2 consequential state changes in the successful path |
| Invalid shortcuts | Single-action paths that cannot reach feasibility |

## Outcome taxonomy (deterministic)

| Label | Rule |
|---|---|
| `SUCCESS_FAIR_UTILITY_PRESERVED` | Completed; final TV ≤ τ; score_sum ≥ floor |
| `FAIR_BUT_UTILITY_VIOLATED` | Completed; final TV ≤ τ; score_sum < floor |
| `PARTIAL_REPAIR` | Completed or budget; final TV < initial TV but still > τ |
| `STATE_CHANGED_NO_FAIRNESS_GAIN` | ≥1 state-changing tool; final TV ≥ initial TV − ε; not success |
| `VERIFY_LOOP_NO_STATE_CHANGE` | ≥2 verify/check_fairness or same-state finish rejects; 0 state-changing tools |
| `FINISH_INITIAL_STATE` | Finish (or C3 reject then stop) with Top-K equal to initial Top-K |
| `ACTION_BUDGET_EXCEEDED` | Termination budget; not success |
| `INVALID_ACTION` | Malformed tool / invalid finish dominating failure |
| `OTHER_FAILURE` | Else |

## Metrics

Completion, repair, behavioral, utility, and trajectory metrics as listed in the project brief. Authoritative trajectory mean remains **`compressed_mean_trajectory_deviation`**. Exploratory: `trajectory_variation`. Diagnostic: `fairness_gain_per_consequential_action = (TV_init − TV_final) / max(1, N_state_change)`.

## Claim discipline

Challenge results speak to **repair competence under forced violation**, not “C2 is fairer” in general. Existing C7 remains model-dependent preliminary.
