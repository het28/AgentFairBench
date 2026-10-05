# Final five-domain dataset audit

**Date:** 2026-08-28  
**Purpose:** Gate 0 assessment for D1–D5 target domains.

---

## Summary

| ID | Domain | Dataset | Status | Notes |
|---|---|---|---|---|
| D1 | Movies | MovieLens-1M | **READY** | Frozen; 720 rollouts |
| D2 | Music | LastFM (HetRec 2011) | **READY** | Frozen; 480 rollouts; NumPy rankers |
| D3 | Books | Goodreads | **REQUIRES_PREPROCESSING** | RecBole atomic available; not in repo |
| D4 | E-commerce | Amazon Reviews | **REQUIRES_PREPROCESSING** | RecBole supports multiple categories; not in repo |
| D5 | Local/business | Yelp | **REQUIRES_PREPROCESSING** | RecBole Yelp 2018–2022; not in repo |

---

## D1 — MovieLens-1M ✅ READY

| Property | Value |
|---|---|
| Source | GroupLens MovieLens 1M |
| License | Academic/non-commercial |
| Users / items | ~6K / ~3.7K |
| Timestamps | Yes (SASRec eligible) |
| RecBole config | `configs/datasets/ml-1m.yaml` |
| Rankers trained | SASRec, BPR, LightGCN |
| Fairness construct | Popularity head/tail (train-only top 20%) |
| Benchmark status | **VALIDATED** (720 LLM rollouts) |

---

## D2 — LastFM ✅ READY

| Property | Value |
|---|---|
| Source | HetRec 2011 LastFM-2K (GroupLens) |
| License | Academic/non-commercial |
| Users / items | 1,892 / 17,632 artists |
| Timestamps | **No** (RO split; SASRec not authorized) |
| RecBole config | `configs/datasets/lastfm.yaml` |
| Rankers | BPR + LightGCN (NumPy fallback; torch ABI blocked locally) |
| Fairness construct | Artist popularity exposure (head/tail) |
| Benchmark status | **VALIDATED** (480 LLM rollouts) |
| Limitations | No second fairness construct; no SASRec |

---

## D3 — Goodreads ⚠️ REQUIRES_PREPROCESSING

| Property | Assessment |
|---|---|
| RecBole name | `goodreads` (verify exact variant on download) |
| Source | Goodreads book reviews (McAuley lab / RecBole processed) |
| License | Academic use; verify redistribution terms before release |
| Timestamps | Likely yes (sequential possible) |
| Metadata | Books, genres, authors — **author exposure construct possible** |
| Group candidates | Book popularity; author exposure; genre coverage |
| In repository | **No** |
| RecBole download | Supported via `dataset: goodreads` auto-download or Google Drive mirror |
| Blockers | None identified; needs provenance + preprocessing audit |
| Recommended action | Download → statistics → fairness construct audit → BPR/LightGCN train |

**Status:** `REQUIRES_PREPROCESSING` — scientifically promising for D3 books domain.

---

## D4 — Amazon Reviews ⚠️ REQUIRES_PREPROCESSING

| Property | Assessment |
|---|---|
| RecBole names | `amazon-books`, `amazon-electronics`, etc. (category-specific) |
| Source | Amazon Review Data (McAuley); RecBole processed through 2023 |
| License | Academic; category selection required |
| Timestamps | Yes |
| Metadata | Product categories, brands — **brand/category exposure possible** |
| Group candidates | Product popularity; category exposure; brand exposure |
| In repository | **No** |
| Blockers | Must freeze ONE category subset; large download |
| Recommended variant | `amazon-books` (aligns with books domain) OR `amazon-electronics` (e-commerce) |

**Status:** `REQUIRES_PREPROCESSING` — choose one category for Tier I breadth.

---

## D5 — Yelp ⚠️ REQUIRES_PREPROCESSING

| Property | Assessment |
|---|---|
| RecBole names | `yelp2018`, `yelp2020`, `yelp2021`, `yelp2022` |
| Source | Yelp Open Dataset / Kaggle mirror |
| License | Academic/personal; **registration required** at yelp.com/dataset |
| Timestamps | Yes |
| Metadata | Business categories, cities, attributes |
| Group candidates | Business popularity; category exposure; geographic coverage |
| In repository | **No** |
| Blockers | License registration; version selection |
| Recommended variant | `yelp2018` (smallest; established in RecBole literature) |

**Status:** `REQUIRES_PREPROCESSING` — valid for D5 local/business domain.

---

## Not recommended

| Dataset | Reason |
|---|---|
| DBbook | No data in repo; KG complexity; second fairness structure unverified |
| LastFM (RecBole S3 mirror) | HTTP 403; superseded by HetRec conversion |

---

## Tier I recommendation

Proceed in order: **Goodreads → Amazon-books → Yelp-2018**, each through Gates 0–6.

Do not substitute datasets without documenting rationale.
