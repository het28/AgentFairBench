# Final dataset × ranker matrix

**Date:** 2026-08-31  
**Legend:** SUPPORTED | TRAINED | VALIDATED | NOT_APPLICABLE | FAILED | PLANNED

| Dataset | Domain | BPR | LightGCN | SASRec | Notes |
|---|---|---|---|---|---|
| **ml-1m** | Movies (D1) | TRAINED+VALIDATED | TRAINED+VALIDATED | TRAINED+VALIDATED | 720+2676 capability rollouts frozen |
| **lastfm** | Music (D2) | TRAINED+VALIDATED | TRAINED+VALIDATED | NOT_APPLICABLE | No timestamps; NumPy fallback trainers |
| **goodreads** | Books (D3) | PLANNED | PLANNED | AUDIT | Gate 0 pending; timestamps likely |
| **amazon-books** | E-commerce (D4) | TRAINED+VALIDATED | TRAINED+VALIDATED | DEFERRED | SNAP timestamps exist; RS/TO split ≠ SASRec LOO |
| **yelp2018** | Local/POI (D5) | PLANNED | PLANNED | AUDIT | License registration required |

## Cross-cutting rules

- **BPR + LightGCN** are the minimum cross-domain pair when timestamps absent or RO split required.  
- **SASRec** only where real interaction timestamps exist and LS/LOO split is valid.  
- Never mix checkpoints across dataset versions or ID mappings.  
- Retrain if preprocessing compatibility uncertain (`FINAL_RANKER_TRAINING_MANIFEST.md`).

## Capability LLM status (N2/N3/N4s pilots)

| Cell | Construct gates | LLM pilot |
|---|---|---|
| ML-1M × SASRec | PASS | FROZEN (full scale) |
| ML-1M × BPR/LGCN | PASS | COMPLETE (210 each) |
| LastFM × BPR/LGCN | PASS | COMPLETE (210 each) |
| Goodreads × * | NOT_RUN | NOT_STARTED |
| Amazon-books × BPR | PASS | NOT_STARTED (gates ready) |
| Amazon-books × LightGCN | PASS | NOT_STARTED (gates ready) |
| Yelp-2018 × * | NOT_RUN | NOT_STARTED |

## Additional paradigms (Tier II — not required for v1 breadth)

| Paradigm | Candidate | Status |
|---|---|---|
| Neural MF | NeuMF | NOT_APPLICABLE (v1) |
| Graph | NGCF | NOT_APPLICABLE (v1) |
| Sequential | BERT4Rec | NOT_APPLICABLE (v1) |
| KG-aware | — | Only if KG metadata verified |
