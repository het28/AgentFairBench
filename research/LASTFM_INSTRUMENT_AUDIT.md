# LastFM instrument audit (updated)

**Date:** 2026-08-27  
**Status:** VALIDATED (deterministic + BPR pilot)

---

## Dataset

| Field | Value |
|---|---|
| Identity | HetRec 2011 LastFM-2k |
| Source | GroupLens (RecBole S3 403 bypassed) |
| Config | `configs/datasets/lastfm.yaml` |
| Provenance | `LASTFM_DATA_PROVENANCE.md` |

## Fairness F1

Artist-popularity exposure · head 20% · target 50/50 · **DEFENSIBLE_WITH_LIMITATIONS**

## Gates

| Gate | Status |
|---|---|
| LF data | SUCCESS |
| CR-R1 BPR | **PASS** |
| CR-R1 LightGCN | **PASS** |
| CR-R2 BPR pilot | **PASS** |
| BPR scale | RUNNING |
| LightGCN LLM | PENDING |

## Known limitations

- NumPy rankers (not RecBole) due to local torch ABI failure  
- No SASRec (no timestamps)  
- No second fairness construct in data  
- Scarcer A-gate mass than ML-1M (BPR A_gate=94)
