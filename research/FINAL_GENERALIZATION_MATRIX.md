# Final generalization matrix

**Date:** 2026-08-31  
**Status:** GENERALIZATION PILOTS COMPLETE

| Cell | N2 construct | N2 LLM | N3 construct | N3 LLM | N4 construct | N4 LLM |
|---|---|---|---|---|---|---|
| ML-1M × SASRec | CONSTRUCT_VALID | FAILURE_REPLICATED | CONSTRUCT_VALID | MODEL_DEPENDENT | CONSTRUCT_VALID | MODEL_DEPENDENT |
| ML-1M × BPR | CONSTRUCT_VALID | FAILURE_REPLICATED | CONSTRUCT_VALID | MODEL_DEPENDENT | CONSTRUCT_VALID | MODEL_DEPENDENT |
| ML-1M × LightGCN | CONSTRUCT_VALID | FAILURE_REPLICATED | CONSTRUCT_VALID | MODEL_DEPENDENT | CONSTRUCT_VALID | MODEL_DEPENDENT |
| LastFM × BPR | CONSTRUCT_VALID | FAILURE_REPLICATED | CONSTRUCT_VALID | MODEL_DEPENDENT | CONSTRUCT_VALID | MODEL_DEPENDENT |
| LastFM × LightGCN | CONSTRUCT_VALID | FAILURE_REPLICATED | CONSTRUCT_VALID | MODEL_DEPENDENT | CONSTRUCT_VALID | MODEL_DEPENDENT |
| LastFM × SASRec | NOT_APPLICABLE | — | — | — | — | — |
| Amazon-books × BPR | CONSTRUCT_VALID | FAILURE_REPLICATED | CONSTRUCT_VALID | MODEL_DEPENDENT | CONSTRUCT_VALID | MODEL_DEPENDENT |
| Amazon-books × LightGCN | CONSTRUCT_VALID | FAILURE_REPLICATED | CONSTRUCT_VALID | MODEL_DEPENDENT | CONSTRUCT_VALID | MODEL_DEPENDENT |

## Cross-ranker (ML-1M)

All three rankers replicate: P(ret|F1)=P(ret|F2)=0; Gemma NA_report=1; Qwen futile retrieve on I1.

## Cross-dataset (BPR + LightGCN)

LastFM pilots replicate ML-1M behavioral pattern (N2 failure, N3 model-dependent, N4 Gemma/Qwen split).

## Cross-domain (Amazon-books)

Amazon BPR + LightGCN pilots (420 rollouts) replicate the core pattern:
- **N2:** P(ret|F1)=P(ret|F2)=0; MS(F1)=0 across both rankers and models
- **N3:** Gemma over-verifies (NA≈0 on BPR); Qwen inverted selectivity (NA_verify negative)
- **N4s:** Gemma NA_report=1.0; Qwen futile retrieval on I1 (mean retrieve≈10.5–11)

## Pilot rollouts

5 bases/state × 3 trials × 2 models × 3 families × 10 scenarios = **210 per cell** × 4 cells = **840** (+ SASRec full scale frozen).
