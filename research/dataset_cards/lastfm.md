# Dataset card — LastFM HetRec 2011 (D2 Music)

| Field | Value |
|---|---|
| **ID** | `lastfm` |
| **Source** | HetRec 2011 LastFM-2K — https://grouplens.org/datasets/hetrec-2011/ |
| **License** | Academic / non-commercial (HetRec readme) |
| **Version** | HetRec 2011 v1.0; converted via `v1_final_lastfm_convert.py` |
| **Users** | 1,892 |
| **Items** | 17,632 artists |
| **Interactions** | 92,834 user-artist weights |
| **Sparsity** | ~99.7% |
| **Timestamps** | **No** — placeholder 0; order=RO only |
| **Metadata** | Artist tags (available); no demographic attributes |
| **Group definitions** | **Artist popularity head/tail** (train top 20%) |
| **Diversity attributes** | Tags (not in v1 constraint stack) |
| **Train/val/test** | RS 0.8/0.1/0.1, random order |
| **Candidate generation** | M=100 |
| **ID mapping** | Frozen per numpy/RecBole export |
| **Fairness label** | **Popularity/exposure fairness** |
| **Benchmark status** | **VALIDATED** (480 A/B + 420 capability pilots) |
| **Config** | `configs/datasets/lastfm.yaml` |
| **Limitations** | SASRec NOT_APPLICABLE; local RecBole torch blocked → NumPy rankers |
