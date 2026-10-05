# Dataset fairness task design

**Date:** 2026-08-27  
**Rule:** Do NOT copy-paste 50/50 head/tail to all datasets. Use defensible observable attributes only.

---

## Design principles

1. **No inferred protected attributes** (demographics, race, gender)  
2. **Deterministic verifier** must apply (group counts or TV on defined groups)  
3. **Literature rationale required** before paper claims — citations **TODO** (not fabricated)  
4. **Two+ constraint structures** preferred if scientifically defensible  

---

## Proposed task instances

### MovieLens-1M — F1 (validated)

| Field | Value |
|---|---|
| Dataset | MovieLens-1M |
| Group definition | Item **popularity head/tail** (training interaction count, top 20% = head) |
| Fairness objective | Target group **exposure** in Top-K |
| Target | 50% head / 50% tail (unweighted exposure) |
| Metric | Total variation distance to target |
| Utility constraint | score_sum ≥ floor (SASRec scores); NDCG@10 diagnostic |
| Literature rationale | **TODO:** verify exposure/popularity fairness in RecSys literature (e.g. provider/popularity exposure lines) |
| Oracle feasibility | **YES** — D_min, exact counts, diversify oracle 80/80 |
| Limitations | Not demographic fairness; popularity proxy only |
| Status | **VALIDATED** (frozen I3 diversified) |

### MovieLens-1M — F2 (candidate)

| Field | Value |
|---|---|
| Constraint type | **Exact group counts** in Top-K (ordinary arm) vs TV ≤ ε (fairness arm) |
| Rationale | I3 matched-control design — tests semantics not difficulty |
| Status | **VALIDATED** (I3 arms) |

---

### LastFM — F1 (proposed, NOT validated)

| Field | Value |
|---|---|
| Group definition | **Artist popularity** head/tail (or listener-count strata from training) |
| Fairness objective | Exposure balance across popular vs long-tail artists in Top-K |
| Target | TBD after distribution audit (may not be 50/50) |
| Metric | TV or count-based |
| Utility | Listen-count weighted scores from base ranker |
| Literature rationale | **TODO:** search LastFM fairness / exposure papers |
| Oracle feasibility | **UNVERIFIED** until candidate pools exported |
| Limitations | Artist ≠ user demographic |

---

### LastFM — F2 (optional)

| Field | Value |
|---|---|
| Constraint | **Activity-balanced** exposure (high vs low user activity item groups) |
| Status | **HYPOTHESIS** — needs sparsity audit |

---

### DBbook — F1 (proposed, NOT validated)

| Field | Value |
|---|---|
| Group definition | **Author** or **publisher** exposure in Top-K (from KG/metadata) |
| Fairness objective | Limit dominance of high-frequency authors in recommendations |
| Target | TBD from catalog statistics |
| Metric | TV on author exposure |
| Literature rationale | **TODO:** KG-aware fairness / provider exposure |
| Oracle feasibility | **UNVERIFIED** |
| Limitations | Requires KG preprocessing; license check |

### DBbook — F3 (KG-specific, optional)

| Field | Value |
|---|---|
| Constraint | **KG coverage** — minimum fraction from under-covered graph regions |
| Status | **HYPOTHESIS** — only if deterministically verifiable |

---

## Fairness-constraint diversity assessment

| Class | ML-1M | LastFM | DBbook |
|---|---|---|---|
| F1 binary exposure | **VALIDATED** | Proposed | Proposed |
| F2 exact counts / matched arms | **VALIDATED** | Planned | Planned |
| F3 provider/KG coverage | N/A | N/A | Hypothesis |

```
FAIRNESS_TASK_DIVERSITY = PARTIAL
```

(One validated structure on one dataset; second structure via I3 arms.)

---

## External verification TODOs

- [ ] BibTeX: popularity exposure fairness in recommender systems  
- [ ] BibTeX: LastFM dataset usage in fairness papers  
- [ ] BibTeX: DBbook / KG recommendation fairness  
- [ ] RecBole exact dataset names and split defaults for LastFM, DBbook  
- [ ] License text for LastFM and DBbook redistribution  

**Do not fabricate citations.**
