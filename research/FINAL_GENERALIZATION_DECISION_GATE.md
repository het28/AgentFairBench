# Generalization decision gate

**Date:** 2026-08-30

| Construct | Classification | Propagate? | Rationale |
|---|---|---|---|
| NV2-v2.1 | **CONSTRUCT_VALID** | YES | A0–A2 PASS; 880-rollout NA=0; leakage limited |
| N3 | **CONSTRUCT_VALID** | YES | A0–A2 PASS; 740-rollout MS≠NA_verify; stamp = legitimate |
| N4 micro-only | SCOPED | No | Unprotected always-report |
| N4s I1/I2/I3 | **CONSTRUCT_VALID** | YES | always-report=0.33; Gemma NA_report=1.0 vs controls; Qwen futile retrieve |

**Rule:** Only CONSTRUCT_VALID constructs enter MovieLens cross-ranker / LastFM replication.

Do not re-run old A/B under this gate.

**Authorized next:** ML-1M BPR/LightGCN NV21+N3+N4s scenario rebuild from those rankers' candidates, then oracle/leakage gates before LLM.
