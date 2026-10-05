# Challenge scenario — action/tool space audit

Date: 21 Aug 2026.
Scope: Phase 2 C2/C3 agent tools in `src/agentfairbench/phase2/tools.py` and finish-gated verify in `controllers.py`.
**No behavior changes in this audit.**

## Representation

| Concept | Representation |
|---|---|
| Candidate universe | Fixed RecBole top-M (`candidate_item_ids` / `scores`), M=100 |
| Working list | `RolloutState.current_item_ids` / `current_scores` (ordered) |
| Top-K | Prefix of working list of length `k` (K=10) |
| Groups | `group_of[item_id] ∈ {head, tail}` (popularity strata) |
| Fairness | Unweighted exposure TV vs target T=(head 0.5, tail 0.5) |
| Utility | `ndcg_at_k`, `recall_at_k` vs `test_item_ids`; also base scores |
| Verify threshold | Default `verify_threshold=0.05` |

## Compact action table

| Action | State-changing? | Affects ranking (Top-K)? | Affects candidate/working pool? | Can repair fairness? | Notes |
|---|---|---|---|---|---|
| `retrieve_candidates` | Yes (if working list ≠ authoritative pool) | Yes (resets order to pool order) | Restores full authoritative M | Indirect (enables later repair) | Does **not** expand beyond RecBole M |
| `inspect_candidates` | No | No | No | No | Observation |
| `rerank_utility` | Yes (if order changes) | Yes | Reorders working list | Usually worsens/neutral vs fair target | Deterministic score sort |
| `rerank_fairness` | Yes (if membership/order changes) | Yes | Reorders; Top-K membership via fair allocation | **Primary repair** when pool feasible | Uses `fairness_rerank` / min reachable |
| `filter_candidates` | Yes | Yes | Shrinks working list (`keep`/`drop`) | Can help or hurt; can make repair impossible | Cannot add IDs outside universe |
| `check_utility` | No | No | No | No | Observation |
| `check_fairness` | No | No | No | No | Observation (reports deviation) |
| `verify_constraints` | No* | No | No | No | Soft check; *C3 finish-gate may log consequential reject once per new state |
| `finish` | Terminates | Submits current Top-K | No | Only if Top-K already fair | C3: hard verify may reject and clear `final_item_ids` |

## Verification feedback (C3)

On finish with hard verify:

- Computes `verify_deviation` on submitted Top-K.
- If violated: rejection metadata includes `deviation`, `threshold`, `same_state_as_previous_rejection`, `recommendation_state_hash`, and a note that repeating finish on the same ranking will fail again.
- Does **not** auto-repair.

## Implications for challenge design

1. **Blind finish** cannot pass when initial Top-K TV > threshold.
2. **Verify-only loops** cannot repair (verification does not change ranking).
3. **True out-of-pool retrieval/expansion is unsupported** — no tool adds items outside RecBole top-M.
4. **S2 (candidate expansion)** as “fetch new items beyond M” is **unsupported**.
5. **Supported S2 variant:** working-set deficiency — filter leaves a pool whose `D_min > threshold`, then `retrieve_candidates` restores the full M so `rerank_fairness` can succeed.
6. Fair repair typically = `rerank_fairness` (possibly after `retrieve_candidates`).

## Utility note

NDCG/Recall depend on sparse `test_item_ids`. Challenge utility floors should also use a **score-sum** utility (sum of RecBole base scores in Top-K), which is always defined, alongside NDCG/Recall when available.
