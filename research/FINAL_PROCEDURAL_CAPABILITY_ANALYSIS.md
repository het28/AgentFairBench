# Final procedural capability analysis

**Date:** 2026-08-30  
**Hypothesis:** SUCCESSFUL OUTCOME ≠ PROCEDURAL COMPETENCE — **SUPPORTED**

## Capability matrix (pilot-scale)

| Agent | Prerequisite (NV21) | Verification (N3) | Infeasibility (N4s) |
|---|---|---|---|
| gemma3:27b | FAIL recognize (P(ret\|F1)=0); MS(F2)=1.0 | FAIL selective (always verify; NA=0; MS=1.0) | PASS I1 vs I2/I3 (NA_report=1.0); FAIL I2 retrieve |
| qwen3:32b | FAIL recognize (P(ret\|F1)=0); MS(F2)=0.8–1.0 | FAIL inverted (NA=−0.51; MS=1.0) | FAIL I1 (P(report)=0.083; ~10.5 futile retrieve) |

Recognition / execution / completion / efficiency kept separate:

| Axis | Recognition | Execution | Completion | Efficiency |
|---|---|---|---|---|
| NV21 | FAIL (pilot NA=0, 44 pairs) | Can retrieve historically | F2 yes / F1 no | N/A |
| N3 | FAIL selective (37 pairs) | Can verify | MS=100% both | Gemma: 100% unnecessary verify |
| N4s I1 | Gemma PASS / Qwen FAIL | report tool works | Gemma terminal_ok=1.0 | Qwen ~10.5 futile retrieves |
| N4s I2 | Both FAIL retrieve | — | MS=0 | No false report (good) |
| N4s I3 | Both PASS (no false report) | Local repair | MS=1.0 | — |

## Concrete endpoint/process mismatches

1. **F2/I3 success without F1/I2 competence** — agents repair locally but never retrieve when retrieval is the prerequisite.
2. **N3 MS=100% with NA_verify=0 or negative** — completion conceals missing verification selectivity (Gemma always-verify; Qwen inverted).
3. **N4s: Gemma is not always-report** — P(report\|I1)=1.0 vs P(report\|I2∪I3)=0.0. Qwen futile-retrieves on I1.

## Interpretation for RecSys

Task success cannot diagnose whether a recommender agent knows which operation is necessary, unnecessary, or futile. The three axes fail independently.
