# LastFM fairness construct audit

**Date:** 2026-08-27
**Classification:** `DEFENSIBLE_WITH_LIMITATIONS`

## Primary construct: artist-popularity group exposure

| Field | Value |
|---|---|
| Group definition | Artist/item popularity head/tail from **training** interaction counts |
| Head rule | Top 20% artists by interaction count = head |
| Head items (full-file proxy) | 3526 (20.0%) |
| Tail items | 14106 |
| Head interaction share | 79.9% |
| Fairness objective | Group-exposure balance in Top-K |
| Target distribution | **50% head / 50% tail** (unweighted exposure) |
| Metric | Total variation distance to target (same verifier family as ML-1M) |
| Terminology | **artist-popularity exposure** (not demographic fairness) |

## Why 50/50 (not catalog-proportional)

1. Cross-dataset conceptual comparability with frozen ML-1M A/B instrument.
2. Catalog-proportional target would be ~head_share/20% and largely validates status-quo popularity bias — weak stress test.
3. Both groups have large catalog support (≥100 artists each under 20% head rule).
4. Equal exposure is an explicit **constraint**, not a claim that 50/50 is socially optimal.

## Why head_fraction=0.2

Sensitivity table shows 10/20/30% all yield nontrivial head interaction concentration.
0.2 matches the project's ML-1M **rule family** (not the ML-1M cutoff value), enabling
like-for-like protocol comparison while recomputing the cutoff from LastFM training counts.

## Limitations

- Popularity proxy only; not provider demographics.
- Full-file proxy groups above; **train-only** groups required at ranker export.
- No real interaction timestamps → sequential models not authorized.
- HetRec is a 2k-user sample — external validity limited.

## Verdict

`LASTFM_FAIRNESS_CONSTRUCT = DEFENSIBLE_WITH_LIMITATIONS`

Proceed to ranker training + A/B oracle gate.