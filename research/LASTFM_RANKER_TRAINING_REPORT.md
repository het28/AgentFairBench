# LastFM ranker training report

**Date:** 2026-08-27

## Infrastructure note

Local RecBole/PyTorch training is **BLOCKED** on this host (dyld ABI: missing `_PyCode_GetVarnames` / `_PyDict_AddWatcher` across multiple Python/torch combos).  

**Fallback:** reproducible NumPy BPR and LightGCN-style trainers exporting the same candidate JSONL + `item_groups.json` protocol used by the ML-1M benchmark builders.

This is **not** claimed as RecBole-identical. It is a competent, auditable base ranker for construct validation.

---

## BPR (numpy_bpr_v1) — COMPLETE

| Field | Value |
|---|---|
| Path | `results/lastfm/bpr/seed_0/numpy_bpr/` |
| Split | RS 0.8/0.1/0.1, order **RO** (no timestamps) |
| Seed | 0 |
| Dim | 64 |
| Test Recall@10 | 0.144 |
| Test NDCG@10 | 0.130 |
| Users exported | 1892 |
| Items (train catalog) | 15391 |
| M | 100 |
| Groups | train-only popularity, head_fraction=0.2 |
| Runtime | ~35s |

Competent for sparse CF on HetRec LastFM; not SOTA.

---

## LightGCN (numpy_lightgcn_v1) — COMPLETE

| Field | Value |
|---|---|
| Path | `results/lastfm/lightgcn/seed_0/numpy_lightgcn/` |
| Split | RS 0.8/0.1/0.1, order **RO** |
| Seed | 0 |
| Dim / layers | 64 / 3 |
| Test Recall@10 | 0.088 |
| Test NDCG@10 | 0.082 |
| M | 100 |
| CR-R1 | **PASS** (6A+6B) |
| Runtime | ~51s |

Weaker than NumPy BPR on this host/setup; still sufficient as a second paradigm for construct generalization (not a RecSys leaderboard claim).

---

## SASRec

**NOT AUTHORIZED** — HetRec `user_artists.dat` has no listen timestamps.
