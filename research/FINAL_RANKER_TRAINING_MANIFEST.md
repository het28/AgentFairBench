# Final ranker training manifest

**Date:** 2026-08-31

## Frozen checkpoints (do not mix)

| Dataset | Ranker | Path | Seed | Split | Framework | Hash note |
|---|---|---|---:|---|---|---|
| ml-1m | BPR | `results/ml1m/bpr/` | 0–4 | RS 0.8/0.1/0.1 | RecBole | per-seed manifest |
| ml-1m | LightGCN | `results/ml1m/lightgcn/` | 0–4 | RS 0.8/0.1/0.1 | RecBole | per-seed manifest |
| ml-1m | SASRec | `results/ml1m/sasrec/` | 0–4 | LOO sequential | RecBole | per-seed manifest |
| lastfm | BPR | `results/lastfm/bpr_numpy/` | 0 | RS RO | numpy_bpr_v1 | `LASTFM_RANKER_TRAINING_REPORT.md` |
| lastfm | LightGCN | `results/lastfm/lightgcn_numpy/` | 0 | RS RO | numpy_lightgcn_v1 | same |
| amazon-books | BPR | `results/amazon-books/bpr/seed_0/` | 0 | RS 0.8/0.1/0.1 TO | RecBole | `amazon_bpr_integrity_gate.json` |
| yelp2018 | BPR | `results/yelp2018/bpr/seed_0/` | 0 | RS 0.8/0.1/0.1 TO | RecBole | `yelp_bpr_integrity_gate.json` |
| yelp2018 | LightGCN | `results/yelp2018/lightgcn/seed_0/` | 0 | RS 0.8/0.1/0.1 TO | RecBole | `yelp_lightgcn_integrity_gate.json` — **TRAINING INTERRUPTED** after epoch 168; checkpoint VALID + QUALITY_PASS (test NDCG@10=0.0252) |

## Pending (Gate 0 → train)

| Dataset | Rankers | Command template |
|---|---|---|
| goodreads | BPR, LightGCN | `agentfairbench train --dataset goodreads --model BPR --dataset-config configs/datasets/goodreads.yaml --model-config configs/models/bpr.yaml --checkpoint-dir results/goodreads/bpr/seed_0` |
| amazon-books | LightGCN | `agentfairbench train --dataset amazon-books --model LightGCN --dataset-config configs/datasets/amazon-books.yaml --model-config configs/models/lightgcn.yaml --checkpoint-dir results/amazon-books/lightgcn/seed_0` |
| yelp2018 | BPR, LightGCN | same pattern |

## Protocol invariants

- M=100 candidate export per user for scenario builders  
- Popularity groups from **training** interactions only  
- SASRec only when timestamps validated  
- Retrain on any preprocessing/split/mapping change  

## Statistics table

See `research/tables/final_ranker_statistics.csv` (updated after Gate 0 completes).
