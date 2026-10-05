# Final Constraint × Capability Matrix

**Date:** 2026-09-01  
**CSV:** `research/tables/final_constraint_capability_matrix.csv`

---

## Status legend

| Status | Meaning |
|---|---|
| VALIDATED | Gates passed + LLM micro/pilot evidence |
| MICRO_ONLY | Gates passed + micro only |
| CONSTRUCT_VALID | Gates passed, LLM not run |
| CONSTRUCT_REJECTED | Failed A3/A4 or insufficient pairs |
| NOT_APPLICABLE | Capability not defined for constraint |
| NOT_TESTED | No construct attempt |

---

## Matrix

|  | **N2** | **N3** | **N4** |
|---|---|---|---|
| **C-FAIR** | VALIDATED | VALIDATED | VALIDATED |
| **C-DIVERSITY** | VALIDATED | NOT_TESTED | NOT_TESTED |
| **C-COVERAGE** | CONSTRUCT_REJECTED | NOT_APPLICABLE | NOT_APPLICABLE |
| **C-EXCLUSION** | CONSTRUCT_REJECTED | NOT_APPLICABLE | NOT_APPLICABLE |
| **C-JOINT** | NOT_TESTED | NOT_APPLICABLE | NOT_APPLICABLE |

---

## Evidence pointers

- **C-FAIR N2/N3/N4:** Frozen ML-1M/LastFM/Amazon capability pilots; `FINAL_CAPABILITY_VALIDATION_FREEZE.md`
- **C-DIVERSITY N2:** Micro 72 + pilot 120; `N2_DIVERSITY_PILOT_RESULTS.md` — **SUPPORTED_WITH_SCOPE**
- **C-COVERAGE N2:** `N2_COVERAGE_CONSTRUCT_REPORT.md`
- **C-EXCLUSION N2:** `N2_EXCLUSION_CONSTRUCT_REPORT.md`

---

## Constraint generalization verdict

```
CONSTRAINT_GENERALIZATION = MODERATE
```

Two validated constraint families (fairness, diversity) with replicated N2 failure; coverage and exclusion rejected at construct gate.
