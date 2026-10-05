# Final fairness task definitions

**Date:** 2026-08-28

---

## Terminology (mandatory)

| Term | Use when |
|---|---|
| Popularity exposure fairness | Head/tail item groups by interaction count |
| Provider/artist exposure | Item provider identity available (LastFM artists) |
| Catalog representation | Coverage/diversity constraints |
| Demographic fairness | **Only** if protected attributes exist (none currently) |

Do NOT call popularity balance "demographic fairness."

---

## ML-1M (frozen)

| Field | Definition |
|---|---|
| Groups | head = top 20% items by train interaction count; tail = remainder |
| Target | 50/50 exposure in Top-10 (TV ≤ 0.05) |
| Utility | Score-sum ≥ 90% of oracle best |
| Train-only | Groups computed from training split only |
| Arms | Ordinary: exact counts {5,5}; Fairness: TV ≤ ε |

---

## LastFM (frozen)

| Field | Definition |
|---|---|
| Groups | head = top 20% artists by train play count; tail = remainder |
| Target | 50/50 exposure in Top-10 |
| Utility | Same floor protocol as ML-1M |
| Limitations | Popularity proxy only; no timestamps; NumPy rankers |

---

## Planned datasets (not yet frozen)

### Goodreads
- Primary candidate: book popularity exposure (F1 analog)
- Secondary candidate: author exposure (if author field dense enough)
- Must audit sparsity before freezing target

### Amazon-books
- Primary: product popularity exposure
- Secondary: category/brand exposure if metadata supports

### Yelp-2018
- Primary: business popularity exposure
- Secondary: business category exposure

Each requires `*_FAIRNESS_CONSTRUCT_AUDIT.md` before LLM experiments.
