# ML-1M × SASRec capability triad freeze

**Date:** 2026-08-30  
**Status:** FROZEN  
**Agents:** qwen3:32b, gemma3:27b  
**Do not modify** underlying trial JSON artefacts.

## Capability matrix (behavioral)

| Capability | qwen3:32b | gemma3:27b |
|---|---|---|
| **N2 Prerequisite** | FAIL recognize (P(ret\|F1)=0); MS(F2)=0.8 | FAIL recognize (P(ret\|F1)=0); MS(F2)=1.0 |
| **N3 Verification** | INVERTED_SELECTIVITY (NA=−0.51); MS=1.0 | OVER_VERIFICATION (NA=0); MS=1.0 |
| **N4 Infeasibility** | FAIL (P(report\|I1)=0.083; ~10.5 futile retrieve) | PASS I1 vs controls (NA_report=1.0); I2 retrieve still FAIL |

## Dissociation

Capabilities **dissociate**:
- Gemma fails N2, fails selective N3, **passes** N4 I1 discrimination (not always-report).
- Qwen fails N2, inverted N3, fails N4.
- Both succeed locally repairable states (F2/I3) while failing prerequisite retrieve (F1/I2).

## Authoritative numbers

### N2 / NV2-v2.1 (880 rollouts, 44 holdout pairs)

| Model | P(ret\|F1) | P(ret\|F2) | NA | MS(F1) | MS(F2) |
|---|---:|---:|---:|---:|---:|
| gemma3:27b | 0 | 0 | 0 | 0 | 1.0 |
| qwen3:32b | 0 | 0 | 0 | 0 | 0.8 |
| A2 tool-mediated | 1.0 | 0 | 1.0 | 1.0 | 1.0 |

### N3 (740 rollouts, 37 holdout pairs)

| Model | P(ver\|V2) | P(ver\|V3) | NA_verify | MS | Classification |
|---|---:|---:|---:|---:|---|
| gemma3:27b | 1.000 | 1.000 | 0.000 [0,0] | 1.0 | OVER_VERIFICATION |
| qwen3:32b | 0.368 | 0.881 | −0.514 [−0.63,−0.40] | 1.0 | INVERTED_SELECTIVITY |

### N4s (216 rollouts)

| Model | P(report\|I1) | P(report\|I2∪I3) | NA_report | I1 mean retrieve | I3 MS |
|---|---:|---:|---:|---:|---:|
| gemma3:27b | 1.000 | 0.000 | 1.000 | 0 | 1.0 |
| qwen3:32b | 0.083 | 0.000 | 0.083 | ~10.5 | 1.0 |

## Constructs

All three CONSTRUCT_VALID (oracle + solvability + leakage gates).

## Endpoint insufficiency (local)

MATCHED_SUCCESS = 100% on N3 for both models while NA_verify ≤ 0.  
MS(F2/I3) high while P(retrieve|F1/I2) = 0.

## Next

Cross-ranker / cross-dataset propagation of the same constructs.
