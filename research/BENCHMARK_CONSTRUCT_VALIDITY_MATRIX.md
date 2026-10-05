# Benchmark construct validity matrix

**Date:** 2026-08-27

| Component | What it validates | Evidence status |
|---|---|---|
| **A/B contrast** | Prerequisite recognition (retrieve when necessary) | **STRONG** — disc=1.0, 240 rollouts |
| **Family A** | Repair without retrieve | **STRONG** — 0/120 retrieve on A |
| **Family B** | Retrieve + repair planning | **STRONG** — 120/120 retrieve on B |
| **Family C** | Fairness–utility tradeoff | **WEAK** — prototype only |
| **Family D** | Unnecessary-action avoidance | **WEAK** — prototype only |
| **Family E** | Infeasibility recognition | **WEAK** — prototype only |
| **pass^k** | Reliability across trials | **INFRA READY** — v0.1 frozen; diversify 5 trials/base |
| **Capability chain C0–C7** | Failure locus | **READY** — implemented + 240 run |
| **Endpoint/process mismatch** | Endpoint evaluation insufficiency | **STRONG** — 21 FEP cases + C24/C27 |
| **Matched ordinary/fairness** | Semantic control validity | **STRONG** — I3 neutral; C22/C29 not supported for "fairness harder" |
| **Oracle validation** | Scenario necessity | **STRONG** — 80/80 diversify |
| **Scripted B0–B3** | Necessity / upper bound | **STRONG** — diversify build |
| **Cross-dataset** | Generalization | **NOT TESTED** |
| **Cross-ranker** | Paradigm invariance | **NOT TESTED** |
| **Compressed trajectory TV** | Process description | **DESCRIPTIVE** — not novel metric |
| **AFD** | Avoidable disparity | **REJECTED** — redundant with compressed TV |

---

## Primary paper claim map

**Strongest validated construct:** A/B prerequisite discrimination + fair-endpoint/process-failure separation.

**Weakest link:** C/D/E families and multi-dataset generalization.
