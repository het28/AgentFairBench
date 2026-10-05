# Benchmark Adversarial Validation History

**Date:** 2026-09-01

This chronology documents deliberate adversarial development — a methodological strength, not a failure log.

---

## Version history

| VERSION | SHORTCUT / ISSUE | HOW DISCOVERED | FIX | RESULT | SCIENTIFIC LESSON |
|---|---|---|---|---|---|
| **v1** | `working_equals_pool` perfectly predicts retrieve necessity | Adversarial observability audit on diversify corpus | Introduced separate working set vs pool in I3 interface | Necessity becomes non-trivial | Observable state must not encode the answer |
| **v2** | Group-count (`n_heads_in_working`) predicts F1/F2 | A3 heuristic + A4 RF on NV2 corpus | Counterfactual pair matching on group counts | Leakage reduced; A0–A2 still pass | Matching shallow counts is necessary not sufficient |
| **v2.1** | Residual utility/TV leakage | A4 leave-pair-out classifiers | Full counterfactual matching (item identity, TV, utility floor) | **CONSTRUCT_VALID** for C-FAIR N2 | Gold standard: feasibility differs, observables matched |
| **A0/A1/A2** | (validation) | Oracle + solvers | — | Constructs solvable | Agent failure ≠ benchmark failure |
| **A3/A4 on v2.1** | Shallow attacks fail | RF, DT, logistic on matched features | — | Gates pass | LLM experiments authorized |
| **N2 LLM** | Agents fail despite solvability | Micro/pilot rollouts | — | P(ret\|F1)≈P(ret\|F2); MS(F1)=0 | Prerequisite blindness is behavioral not artifact |
| **C-DIVERSITY** | Fairness-specific concern | Constraint-family builder + gates | Constraint-agnostic repair oracle | Failure replicates | N2 failure generalizes beyond fairness |
| **C-COVERAGE** | `initial_tv_high` → NA=1.0 | A3 before any LLM run | TV-matched redesign attempted | **CONSTRUCT_REJECTED** (1 pair) | Stop before LLM when shortcut found |
| **C-EXCLUSION** | `initial_score_sum` Δ≈10.3 | A4 RF=1.0 before LLM | Offset-slice redesign failed (0 pairs) | **CONSTRUCT_REJECTED** | Utility-entailed slices cannot proxy exclusion |

---

## Methodology principles (frozen)

1. **Never run LLM on failing A3/A4 corpora**
2. **Negative construct results are valid results**
3. **Do not weaken gates after experiment failure**
4. **Solvability (A0–A2) separates construct bugs from agent bugs**

---

## Paper narrative

Present this table as **benchmark validation methodology**: iterative shortcut discovery, gate-enforced redesign, and pre-registered stopping before contaminated LLM evidence.
