# Gate 0 status — five-domain expansion

**Date:** 2026-08-31 (updated after manual Goodreads/Yelp acquisition)

| Dataset | Raw source | Status | Notes |
|---|---|---|---|
| ml-1m | GroupLens fallback | **GATE0_PASS** | Frozen |
| lastfm | HetRec conversion | **GATE0_PASS** | Frozen |
| goodreads | `data/raw/goodreads/books.csv` | **GATE0_BLOCKED** | Metadata catalog only — no interactions |
| amazon-books | Stanford SNAP | **GATE0_PASS** | 36,877 users; 36,783 items |
| yelp2018 | Yelp Open Dataset academic JSON | **GATE0_PASS** | 200,597 users; 114,610 items; 3.02M interactions |

## Goodreads blocker

`books.csv` (11,127 rows) is a Kaggle-style bestseller catalog with no per-user ratings. Place UCSD Book Graph `goodreads_interactions_*.json.gz` (or equivalent) under `data/raw/goodreads/` to unblock.

## Yelp processing

Script: `research/scripts/final_yelp_prepare.py`  
Filter: `date < 2019-01-01`, k-core (5,5)  
Outputs: `data/processed/yelp2018/`, `data/recbole/yelp2018/yelp2018.inter`

## Classification

`DATA_FAILURE` applies only to Goodreads (incomplete drop). Yelp and Amazon are **READY** for ranker training.
