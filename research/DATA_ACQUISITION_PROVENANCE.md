# Data acquisition provenance

**Date:** 2026-08-31  
**Rule:** Every dataset must have traceable source, license, and checksum before GATE0_PASS.

## Summary

| Dataset | Primary source | Status | Gate 0 |
|---|---|---|---|
| ml-1m | GroupLens (fallback from RecBole 403) | **ACQUIRED** | PASS |
| lastfm | HetRec 2011 GroupLens conversion | **ACQUIRED** | PASS |
| amazon-books | Stanford SNAP `ratings_Books.csv` | **ACQUIRED** | PASS |
| goodreads | `data/raw/goodreads/books.csv` (metadata only) | **BLOCKED** | BLOCKED (no interactions) |
| yelp2018 | Yelp Open Dataset academic JSON | **ACQUIRED** | PASS |

---

## Amazon Books (D4) — Stanford SNAP

| Field | Value |
|---|---|
| **Original source** | Stanford Network Analysis Project (SNAP) |
| **URL** | http://snap.stanford.edu/data/amazon/productGraph/categoryFiles/ratings_Books.csv |
| **License** | SNAP academic dataset terms |
| **Format** | CSV: `userId,productId,rating,timestamp` |
| **Timestamps** | Unix seconds — SASRec **AUDIT** after Gate 0 |
| **Processing** | `research/scripts/final_amazon_snap_prepare.py` |
| **ID policy** | Remapped to dense RecBole tokens; raw SNAP IDs in `data/raw/` |
| **RecBole S3** | HTTP 403 — **not used** |
| **Comparable to RecBole?** | Same underlying Amazon Books category; filtering may differ |

---

## Goodreads (D3) — UCSD Book Graph

| Field | Value |
|---|---|
| **Original source** | Mengting Wan & Julian McAuley, UCSD Book Graph (2017 scrape) |
| **Official page** | https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html |
| **License** | Academic only; no redistribution |
| **Recommended subset** | Genre subset (e.g. Poetry: 36k books, 2.7M interactions) |
| **datarepo.eng.ucsd.edu** | HTTP 404 (Aug 2026) — mirror unavailable |
| **RecBole S3** | HTTP 403 |
| **Next action** | Manual download via UCSD Book Graph Google Drive (see official notebooks) OR author GitHub issue tracker |
| **AgentRecBench** | Uses Goodreads in unified environment — processed IDs differ; document if used |

---

## Goodreads (D3) — manual catalog (2026-08-31)

| Field | Value |
|---|---|
| **Raw file** | `data/raw/goodreads/books.csv` (**immutable**) |
| **SHA256** | `38608249125de795a50a352c8cba7ccb4ee79d6a379628f6d100921faa6de14e` |
| **Rows** | 11,127 |
| **Schema** | bookID, title, authors, average_rating, isbn, isbn13, language_code, num_pages, ratings_count, text_reviews_count, publication_date, publisher |
| **Content** | Book **metadata catalog only** (no per-user interactions) |
| **Gate 0** | **GATE0_BLOCKED_INTERACTIONS_MISSING** |
| **Processed** | `data/processed/goodreads/item_metadata.json` |

---

## Yelp 2018 (D5) — manual academic drop (2026-08-31)

| Field | Value |
|---|---|
| **Raw dir** | `data/raw/yelp2018/archive-3/` (**immutable**) |
| **Interactions** | `yelp_academic_dataset_review.json` (NDJSON, 5.0 GB) |
| **Item metadata** | `yelp_academic_dataset_business.json` |
| **License** | `Dataset_User_Agreement.pdf` |
| **Checksums** | `research/tables/raw_checksums.json` |
| **Conversion** | `research/scripts/final_yelp_prepare.py` |
| **Filter** | date < 2019-01-01; k-core (5,5) |

---

## Rejected sources

| Source | Reason |
|---|---|
| Random Kaggle reuploads | No traceable provenance |
| RecBole S3 mirrors | HTTP 403 (infrastructure failure, not scientific stop) |
| Invented timestamps (LastFM) | Already blocked for SASRec — policy preserved |

---

## Checksum policy

All acquisitions record in `research/tables/dataset_provenance.csv` and per-dataset `data/processed/<dataset>/provenance.json`.
