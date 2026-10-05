# Final ranker applicability matrix

**Date:** 2026-08-28

| Dataset | Domain | Ranker | Paradigm | Applicable | Reason | Framework | Checkpoint | Training | Split | Candidate | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ml-1m | movies | SASRec | sequential | **YES** | Timestamps; LS split | RecBole | `results/ml1m/sasrec/` | Done | LOO | M=100 | **FROZEN** |
| ml-1m | movies | BPR | classical CF | **YES** | Standard implicit CF | RecBole | `results/ml1m/bpr/` | Done | RS 0.8/0.1/0.1 | M=100 | **FROZEN** |
| ml-1m | movies | LightGCN | graph CF | **YES** | User-item graph | RecBole | `results/ml1m/lightgcn/` | Done | RS 0.8/0.1/0.1 | M=100 | **FROZEN** |
| lastfm | music | BPR | classical CF | **YES** | No timestamps needed | NumPy fallback | `results/lastfm/bpr_numpy/` | Done | RO | M=100 | **VALIDATED** |
| lastfm | music | LightGCN | graph CF | **YES** | User-item graph | NumPy fallback | `results/lastfm/lightgcn_numpy/` | Done | RO | M=100 | **VALIDATED** |
| lastfm | music | SASRec | sequential | **NO** | No interaction timestamps | — | — | — | — | — | **BLOCKED** |
| goodreads | books | BPR | classical CF | **YES** (planned) | Standard CF | RecBole | — | Required | TBD | M=100 | **PLANNED** |
| goodreads | books | LightGCN | graph CF | **YES** (planned) | Graph structure | RecBole | — | Required | TBD | M=100 | **PLANNED** |
| goodreads | books | SASRec | sequential | **LIKELY** | If timestamps present | RecBole | — | TBD | TBD | M=100 | **AUDIT** |
| amazon-books | e-commerce | BPR | classical CF | **YES** (planned) | Category subset | RecBole | — | Required | TBD | M=100 | **PLANNED** |
| amazon-books | e-commerce | LightGCN | graph CF | **YES** (planned) | Graph structure | RecBole | — | Required | TBD | M=100 | **PLANNED** |
| yelp2018 | local | BPR | classical CF | **YES** (planned) | Review interactions | RecBole | — | Required | TBD | M=100 | **PLANNED** |
| yelp2018 | local | LightGCN | graph CF | **YES** (planned) | User-business graph | RecBole | — | Required | TBD | M=100 | **PLANNED** |

**Core cross-domain pair:** BPR + LightGCN wherever timestamps do not require sequential modeling.

**Not pursuing for paper:** 8+ ranker leaderboard; NeuMF/XSimGCL/BERT4Rec unless Tier II depth requires.
