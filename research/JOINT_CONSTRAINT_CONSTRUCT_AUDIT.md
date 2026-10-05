# Joint Constraint Construct Audit (Design Only)

**Date:** 2026-09-01  
**Status:** DESIGN + GATE PLAN — no LLM execution

---

## Purpose

Test whether prerequisite selection (N2) becomes harder when agents must satisfy **multiple simultaneous constraints** (e.g., utility floor + fairness + exclusion).

---

## Candidate joint families (limited)

| ID | Constraints | Hypothesis |
|---|---|---|
| J1 | C-FAIR + utility floor | Baseline difficulty (already implicit in all constructs) |
| J2 | C-FAIR + C-DIVERSITY | Competing repair directions may increase retrieval omission |
| J3 | C-FAIR + C-EXCLUSION | Blocked until C-EXCLUSION passes A4 |
| J4 | C-DIVERSITY + C-EXCLUSION | Blocked until C-EXCLUSION valid |

**Scope limit:** At most one joint micro (≤40 rollouts) if a clean construct passes gates.

---

## Design requirements

Same as single-family N2:
- Counterfactually matched F1/F2 pairs
- A0/A1/A2 solvability
- A3 shallow attack must not dominate
- A4 leakage audit must pass

Additional:
- Both constraints must be evaluable at each trajectory step
- Repair oracle must certify joint feasibility separately for working vs pool

---

## Preliminary assessment

| Joint | Feasible? | Blocker |
|---|---|---|
| J2 (fair + diversity) | **Plausible** | Needs matched pair builder; diversity alone already hard to match |
| J3/J4 | **Blocked** | C-EXCLUSION rejected |
| J5 (utility + exclusion) | **Blocked** | C-EXCLUSION rejected |

---

## Gate plan (if J2 pursued)

1. Extend `final_n2_constraint_family_build.py` with `--family joint_fair_diversity`
2. Run `final_n2_constraint_family_gates.py`
3. If `construct_ok`: micro only (2 models × 10 pairs × 1 trial)

---

## Decision

```
C-JOINT × N2 = NOT_TESTED (deferred)
```

**Rationale:** Single-family exclusion and coverage constructs are not yet validated. Joint complexity adds little paper value until at least one additional single-family N2 construct (beyond fairness + diversity) is gate-valid.

**Paper framing:** Joint constraints listed as future work; current evidence supports constraint-generalization across fairness and diversity only.
