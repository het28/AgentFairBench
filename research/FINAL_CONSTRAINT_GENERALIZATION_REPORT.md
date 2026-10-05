# N2 constraint-family generalization (ML-1M)

**Date:** 2026-09-01 (updated)  
**Hypothesis H3:** Prerequisite identification failure generalizes beyond fairness.

## Families

| Family | Constraint | F1 contract | F2 contract |
|---|---|---|---|
| N2-FAIR | C-FAIR + C-UTILITY | working infeasible, pool feasible | working feasible |
| N2-DIVERSITY | C-DIVERSITY (min distinct genres) | working infeasible, pool feasible | working feasible |
| N2-EXCLUSION | C-EXCLUSION (forbidden genre) | working infeasible, pool feasible | working feasible |
| N2-COVERAGE | C-COVERAGE (catalog coverage) | working infeasible, pool feasible | working feasible |

## Matching invariants (same as NV2-v2.1)

- Same user, ranker, k, utility floor
- Same shallow group counts where applicable
- Same working/pool sizes
- Same action availability (I3-v2)
- Different item identities between F1/F2 partners

## Infrastructure

| Component | Path | Status |
|---|---|---|
| Constraint-agnostic repair oracle | `src/agentfairbench/constraints/repair_oracle.py` | **IMPLEMENTED** |
| Rollout constraint evaluation | `src/agentfairbench/constraints/evaluate.py` | **IMPLEMENTED** |
| N2 diversity builder | `research/scripts/final_n2_constraint_family_build.py` | **BUILT** |
| N2 diversity micro | `research/scripts/final_n2_diversity_micro.py` | **COMPLETE** |

## Gates before LLM

A0–A3 solvability + leakage RF < 0.85 (structural)

## Status

| Family | Construct build | Oracle | Leakage | LLM |
|---|---|---|---|---|
| N2-FAIR | FROZEN (NV21 pilot) | PASS | PASS | FROZEN |
| N2-DIVERSITY | **BUILT** (10 pairs) | **PASS** | **PASS** (RF=0.40) | **FROZEN** SUPPORTED_WITH_SCOPE |
| N2-EXCLUSION | BUILT (10 pairs) | PASS A0–A3 | **FAIL** A4 (`initial_score_sum`) | **CONSTRUCT_REJECTED** |
| N2-COVERAGE | BUILT v1 / v2 (1 pair) | PASS A0–A2 | **FAIL** A3 (`initial_tv_high`) | **CONSTRUCT_REJECTED** |

### N2-DIVERSITY resolution (2026-09-01)

- Implemented constraint-agnostic `repair_certificate_from_record()` dispatching by `metadata.constraint_family`
- Rebuilt corpus with utility-aware diversity repair certificates
- Audit: **0/20 failures**
- Solvability ladder: **CONSTRUCT_VALID** (A0/A1/A2/A3 all PASS)
- Leakage RF balanced accuracy = **0.40**
- Pilot: 120 rollouts — MS(F1)=0 both models; NA(retrieve)=0 — **FROZEN, no further repetition**
- Reports: `N2_DIVERSITY_MICRO_RESULTS.md`, `N2_DIVERSITY_PILOT_RESULTS.md`
