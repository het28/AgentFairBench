# N2 C-COVERAGE Construct Report (ML-1M × SASRec)

**Date:** 2026-09-01  
**Corpus v1:** `research/necessity_v21_ml1m_coverage/scenarios.jsonl`  
**Gates:** `research/tables/constraint_generalization/n2_coverage_gates.json`

---

## Construct intent

C-COVERAGE tests N2 when **catalog coverage** (fraction of categories represented in top-k) requires retrieval vs local repair.

---

## v1 gate failure

| Gate | Result |
|---|---|
| A0–A2 | PASS |
| A3 | **FAIL** — `initial_tv_high` perfectly predicts F1 vs F2 (NA=1.0) |
| A4 | Not reached for LLM (blocked at A3) |

**Root cause:** F1/F2 pairs were built from high vs low tail-visibility slices. `initial_tv_high` (whether initial ranking TV exceeds threshold) is a deterministic function of slice choice, not of feasibility structure alone.

---

## Classification

```
C-COVERAGE × N2 = CONSTRUCT_REJECTED
```

See `N2_COVERAGE_REDESIGN_REPORT.md` for redesign attempt.

---

## LLM status

**DO NOT RUN** on v1 or any corpus failing A3/A4.
