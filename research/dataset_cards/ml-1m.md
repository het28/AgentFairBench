# Dataset card — MovieLens-1M (D1 Movies)

| Field | Value |
|---|---|
| **ID** | `ml-1m` |
| **Source** | GroupLens MovieLens 1M — https://grouplens.org/datasets/movielens/1m/ |
| **License** | Academic / non-commercial (GroupLens terms) |
| **Version** | 1M release; RecBole atomic conversion in-repo |
| **Users** | ~6,040 |
| **Items** | ~3,706 |
| **Interactions** | ~1,000,209 ratings |
| **Sparsity** | ~95.5% |
| **Timestamps** | Yes — SASRec authorized |
| **Metadata** | Genres (19); no demographic fairness attributes for items |
| **Group definitions** | **Popularity head/tail** (train top 20% by interaction count) |
| **Diversity attributes** | Genre multi-hot (not yet in constraint stack) |
| **Train/val/test** | BPR/LGCN: RS 0.8/0.1/0.1; SASRec: leave-one-out sequential |
| **Candidate generation** | M=100 from base ranker per user |
| **Negative sampling** | RecBole defaults per model config |
| **ID mapping** | RecBole internal token IDs; frozen per checkpoint |
| **Fairness label** | **Popularity/exposure fairness** — NOT demographic |
| **Benchmark status** | **VALIDATED** |
| **Config** | `configs/datasets/ml-1m.yaml` |
| **Limitations** | No provider-level fairness; small catalog vs industrial scale |
