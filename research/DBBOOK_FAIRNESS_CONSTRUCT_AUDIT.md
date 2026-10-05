# DBbook fairness construct audit

**Date:** 2026-08-27  
**Status:** NOT_RUN — no DBbook data in repository

---

## Classification

**DBBOOK_SECOND_FAIRNESS_CONSTRUCT = NOT_DEFENSIBLE (data absent)**

Cannot evaluate author/provider/KG coverage groups without dataset integration.

---

## Investigated options (hypothesis only)

| Construct | Feasibility | Notes |
|---|---|---|
| Author exposure in Top-K | PROMISING if metadata available | Requires KG/author field in RecBole atomic files |
| Publisher/provider exposure | PROMISING | Same requirement |
| Item popularity (F1 analog) | READY structurally | Would duplicate ML-1M/LastFM unless paired with author task |
| KG coverage constraint | PROMISING | Needs deterministic verifier on graph regions |
| Demographic fairness | NOT_DEFENSIBLE | No protected attributes in DBbook |

---

## Required before READY

1. Download RecBole `dbbook2014` (or verified name) atomic files  
2. Audit catalog: authors, publishers, interaction sparsity  
3. Define train-only group thresholds with documented rationale  
4. Oracle A/B gate (same protocol as ML-1M)  

---

## Decision

**Do not run LLMs on DBbook tonight.** No data; second fairness structure unverified.

Priority remains cross-ranker + LastFM (when data available).
