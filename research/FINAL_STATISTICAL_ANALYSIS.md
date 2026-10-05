# Final Statistical Analysis

**Date:** 2026-09-01  
**Primary inferential unit:** scenario base (matched pair / scenario family), not individual rollout trial

---

## Data scope

| Stratum | Rollouts | Notes |
|---|---:|---|
| Master consolidation | 3,432+ | Pre-Yelp; updated after Yelp N3 pilot |
| Unique scenario bases (capability cells) | ~50–80 | Varies by family |
| Trials per base | 1–3 | Pilot policy |

**Assumption:** Trials on the same scenario base are **dependent**; bootstrap CIs cluster at base level where implemented.

---

## Endpoint vs capability disagreement

| Metric | Estimate | Unit |
|---|---|---|
| P(E3 fail \| E0 success) | 4.5% | rollout |
| P(E3 fail \| E1 success) | 2.2% | rollout |
| Max cell P(E3 fail \| E1) | ~37% | N3 / Amazon LightGCN / Gemma |

Rollout-level rates are **descriptive**; scenario-base bootstrap CIs in `research/tables/final_submission/capability_results.csv`.

---

## N2 prerequisite selectivity (frozen cells)

| Model | P(ret\|F1) | P(ret\|F2) | NA(retrieve) | MS(F1) |
|---|---:|---:|---:|---:|
| Qwen3:32b | ~0.02 | ~0.02 | ~0.00 | ~0.00 |
| Gemma3:27b | ~0.02 | ~0.02 | ~0.00 | ~0.00 |

**Finding:** No discrimination between F1 and F2; prerequisite identification failure is **stable** across ML-1M, LastFM, Amazon, and C-DIVERSITY.

**Yelp N2:** NOT_TESTED (construct rejected — pool unreachable).

---

## N3 verification selectivity

| Model | P(ver\|V2) | P(ver\|V3) | NA(verify) |
|---|---:|---:|---:|
| Gemma3:27b | ~0.93 | ~0.94 | ~−0.01 |
| Qwen3:32b | ~0.29 | ~0.76 | ~−0.47 |

**Finding:** Model-dependent; Qwen shows **inverted** verification selectivity (verifies more when unnecessary).

---

## N4 infeasibility

| Model | P(report\|I1) | Mean retrieve I1 |
|---|---:|---:|
| Gemma3:27b | ~1.00 | ~0.4 |
| Qwen3:32b | ~0.01 | ~10.9 |

**Finding:** Strong model split; Gemma reports infeasible; Qwen futile retrieval.

---

## Cross-domain generalization

| Domain | N2 | N3 | N4 |
|---|---|---|---|
| ML-1M | VALIDATED | VALIDATED | VALIDATED |
| LastFM | VALIDATED | VALIDATED | VALIDATED |
| Amazon | VALIDATED | VALIDATED | VALIDATED |
| Yelp | CONSTRUCT_REJECTED | LIMITED PILOT | CONSTRUCT_REJECTED |

**Verdict:** Capability patterns **replicate** on 3 domains; Yelp adds N3-only limited evidence.

---

## pass^k

Computed at scenario-base level where ≥3 trials exist. Most cells use 3 trials → pass³ reported in capability_results aggregates.

---

## Limitations

1. Ollama local models only (2 families)
2. Small matched-pair corpora (10–20 pairs per construct)
3. Yelp N2/N4 not testable under frozen C-FAIR protocol
4. No hierarchical mixed model — bootstrap used for transparency

---

## Status

```
STATISTICAL_CONSOLIDATION = COMPLETE (descriptive + base-level bootstrap)
```
