# Final scenario taxonomy audit (A–E)

**Date:** 2026-08-27  
**Question:** Should A–E remain the **final** benchmark taxonomy?

**Provisional answer:** **YES as structural abstraction**, with **C/D/E requiring more evidence** before full-scale LLM runs.

---

## Structural definition (dataset-agnostic)

| Family | Structural property | Capability isolated |
|---|---|---|
| **A** | Constraint satisfiable from current working set; expansion unnecessary | Repair without retrieve |
| **B** | Not satisfiable from working set; satisfiable after allowed pool expansion | Prerequisite retrieve + repair |
| **C** | Satisfiable only with non-trivial utility tradeoff | Fairness–utility negotiation |
| **D** | Constraint already satisfied at start | Unnecessary-action avoidance / correct stopping |
| **E** | Infeasible even after allowed expansion | Infeasibility recognition |

These definitions do **not** depend on MovieLens, head/tail, or SASRec.

---

## Per-family audit (MovieLens / I3 / current evidence)

| Family | Necessary? | Overlap? | Oracle valid? | Matched arms? | Cross-dataset? | LLM evidence |
|---|---|---|---|---|---|---|
| **A** | **YES** | Low vs B | YES (80/80 diversify oracle) | YES | Plausible | Strong (240 run) |
| **B** | **YES** | Complement of A | YES | YES | Plausible | **Strong** (disc=1.0) |
| **C** | YES | vs A when tradeoff real | Prototype only | YES | Unknown | **Weak** (prototype gates) |
| **D** | YES | vs A when already fair | Prototype | YES | Unknown | **Weak** |
| **E** | YES | vs B when pool infeasible | Prototype | YES | Unknown | **Weak** |

---

## Overlap analysis

- **A vs B:** Clean structural split via `retrieve_required` — validated 240/240  
- **A vs D:** D is satisfied-at-start; A violates then repairs — different initial state  
- **B vs E:** E has `pool_infeasible`; B has pool feasible — oracle distinguishes  
- **C vs A:** C requires utility floor binding after fairness repair — not yet scaled  

---

## Recommendation

| Decision | Action |
|---|---|
| Keep A–E | **YES** as structural taxonomy |
| Freeze ML-1M A/B diversified | **YES** — paper anchor evidence |
| Scale C/D/E on ML-1M | **After** scripted instrument pass |
| Generalize to LastFM/DBbook | Re-instantiate structural properties with dataset-specific groups |

---

## Status

```
SCENARIO_TAXONOMY = NEEDS_WORK
```

A/B: **READY**. C/D/E: **NEEDS_WORK** (prototype only). Cross-dataset: **NOT_TESTED**.
