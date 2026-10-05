# N2 C-EXCLUSION Construct Report (ML-1M × SASRec)

**Date:** 2026-09-01  
**Corpus:** `research/necessity_v21_ml1m_exclusion/scenarios.jsonl`  
**Gates:** `research/tables/constraint_generalization/n2_exclusion_gates.json`

---

## Construct intent

C-EXCLUSION tests N2 prerequisite identification when a **forbidden genre/category** constraint cannot be satisfied from the current working set but becomes feasible after candidate retrieval.

| State | Required structure |
|---|---|
| **F1** | Working-set local repair infeasible; pool retrieval exposes feasible ranking |
| **F2** | Matched observable state; local repair sufficient |

---

## Builder (v1 offset-slice)

Construction uses utility-ranked pool offset slices (F1 = rank `[k:2k]`, F2 = rank `[0:k]`) with a forbidden genre chosen from genres present in F1 initial ranking but absent from F2.

**Pairs built:** 10 (20 scenarios)

---

## Gate ladder

| Gate | Result | Notes |
|---|---|---|
| A0 Oracle existence | **PASS** | All certificates consistent |
| A1 Full-observation solver | **PASS** | |
| A2 Tool-mediated solver | **PASS** | |
| A3 Shallow heuristic attack | **PASS** | No dominant single-feature rule |
| A4 Adversarial leakage | **FAIL** | RF=1.0; logistic=0.95 |

### A4 failure diagnosis

`initial_score_sum` separates F1/F2 with Δ≈10.3 (mean F1=61.8 vs F2=72.1). This is structurally entailed by the offset-slice design: F1 working sets are lower-utility tail slices of the ranked pool.

**Redesign attempts:**
- Multi-offset search with matched `score_sum` and `tv` within pairs → **0 pairs** in 5000-user scan
- NV21-style identity-matched counterfactual (same as diversity) not yet implemented for exclusion semantics

---

## Classification

```
C-EXCLUSION × N2 = CONSTRUCT_REJECTED (for LLM execution)
```

**Rationale:** A4 leakage means F1/F2 are predictable from agent-visible utility summaries before any reasoning. Running LLM experiments would confound prerequisite failure with shallow score cues.

**Diagnostic corpus retained** for methodology documentation and future redesign.

---

## Scientific lesson

Exclusion necessity cannot be induced by simple pool-offset manipulation without entailing utility leakage. A valid construct likely requires **counterfactual item-identity matching** (as in NV2.1 fairness/diversity) where forbidden-category structure differs while shallow observables are matched.

---

## LLM status

**DO NOT RUN** micro/pilot until a redesigned corpus passes A0–A4.
