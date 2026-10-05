# Reproducibility checklist

## Frozen ML-1M (do not modify)

- [ ] I3 tool hash `ae2732a9…` matches
- [ ] Diversify 240 SASRec intact
- [ ] BPR/LightGCN 240 each intact under `benchmark_v1_final/ml1m/`

## LastFM

- [ ] HetRec zip SHA-256 matches `LASTFM_DATA_PROVENANCE.md`
- [ ] `lastfm.inter` SHA-256 matches
- [ ] Train-only popularity groups (not full-file proxy)
- [ ] CR-R1 ready_gate PASS before LLM
- [ ] Freeze JSON written before pilot
- [ ] Resume-safe LLM runner; no duplicate trial keys
- [ ] No scenario edits after freeze based on LLM outcomes

## Reporting

- [ ] Scenario base as primary unit
- [ ] Endpoint-fair ∧ ¬MATCHED_SUCCESS reported
- [ ] Unfair-endpoint success must be zero
- [ ] Negative results preserved
