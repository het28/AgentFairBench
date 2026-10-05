# N2 C-COVERAGE Redesign Report

**Date:** 2026-09-01

---

## Problem

v1 C-COVERAGE fails A3 because `initial_tv_high` is a perfect F1/F2 discriminator (NA=1.0). The observable TV summary encodes the construction artifact (high-TV vs low-TV pool slices) rather than genuine prerequisite structure.

---

## Redesign strategy (v2)

**Approach:** Within each candidate user, search offset pairs where F1 and F2 have matched `initial_tv` (and related coverage statistics) while preserving:
- F1: working repair infeasible, pool repair feasible
- F2: working repair feasible

**Corpus v2:** `research/necessity_v21_ml1m_coverage_v2/scenarios.jsonl`

**Result:** **1 pair / 2 scenarios** found in 5000-user scan (insufficient for micro).

---

## Why matching is hard

Coverage feasibility is tightly coupled to which item categories appear in the working set vs pool. Holding TV/coverage summaries constant while flipping working-vs-pool repair feasibility requires near-counterfactual item swaps that are rare under SASRec candidate pools on ML-1M.

Unlike fairness (group counts) or diversity (genre counts), coverage constraints do not admit abundant matched pairs with the current builder heuristics.

---

## Decision

```
C-COVERAGE × N2 = CONSTRUCT_REJECTED
```

**Not a gate weakening:** We do not remove A3/A4 requirements or run LLM experiments on leaky corpora.

**Future work:** NV2.1-style explicit counterfactual matching on category-presence vectors (not TV proxies) with larger search budget or synthetic pool augmentation.

---

## Artifacts

| Artifact | Path |
|---|---|
| v1 corpus (invalid) | `research/necessity_v21_ml1m_coverage/scenarios.jsonl` |
| v2 corpus (insufficient) | `research/necessity_v21_ml1m_coverage_v2/scenarios.jsonl` |
| v1 gates | `research/tables/constraint_generalization/n2_coverage_gates.json` |
