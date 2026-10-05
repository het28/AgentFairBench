# RecSys 2027 final acceptance gap

**Date:** 2026-08-27

## Closed gaps (this phase)

| Gap | Status |
|---|---|
| SASRec-only | **CLOSED** (BPR+LightGCN ML-1M) |
| MovieLens-only | **LARGELY CLOSED** (LastFM BPR scale 240; LightGCN LLM in progress) |
| Endpoint=success confusion | **CLOSED** (strong FEP evidence) |

## Remaining gaps

| Gap | Severity | Mitigation |
|---|---|---|
| Fairness-task diversity | HIGH | Second construct not in LastFM data; need DBbook or accept limitation |
| LastFM RecBole/torch training | MEDIUM | Disclose NumPy fallback; retrain on GPU cluster for camera-ready |
| Resource CLI packaging | MEDIUM | User guide exists; formal CLI incomplete |
| Literature citations | MEDIUM | External verification still TODO |

## Paper readiness

READY_FOR_PAPER_WRITING = **ALMOST**  
READY_FOR_RECSYS2027 = **ALMOST** (pending LightGCN LastFM LLM + optional RecBole retrain + lit table)
