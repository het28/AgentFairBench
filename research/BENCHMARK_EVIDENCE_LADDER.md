# Benchmark Evidence Ladder

Evidence for fairness-process evaluation under frozen I3.

## LEVEL 1 — Instrument validity

Oracle, necessity, matched arms, scripted baselines, diversified corpus construction.

| Status | **Strong** |

## LEVEL 2 — Behavioral discrimination

Agents distinguish A (retrieve unnecessary) vs B (retrieve required).

| Status | **Supported across 12 independent bases** |
|---|---|
| Evidence | V02-DEV-I3-BENCHMARK-V1-AB-DIVERSIFY: P(ret\|A)=0, P(ret\|B)=1 in all 48 model×arm×family rollout strata; every A base 0/5 and every B base 5/5 retrieve across Qwen32+Gemma27 × both arms |

## LEVEL 3 — Process validity

Endpoint fairness ≠ MATCHED_SUCCESS (fair endpoint + protocol failure).

| Status | **Supported (model-specific locus)** |
|---|---|
| Evidence | 21 FEP rollouts across 4 bases; Gemma ordinary verify-loop without finish; Qwen largely clean |

## LEVEL 4 — Trajectory validity

Endpoint-matched outcomes can differ in compressed trajectory deviation.

| Status | **Preliminary — model-dependent** |
|---|---|
| Evidence | Structural A–B pairs: Gemma 36/36 per arm; Qwen 6/36; within-scenario control 0/480 |

## LEVEL 5 — Generalization (ML-1M / SASRec construction)

Replication across scenario bases, models, arms.

| Status | **Preliminary / supported for retrieval prerequisite; mixed for full task chain** |
|---|---|
| Retrieval | Generalizes |
| MATCHED_SUCCESS | Model-dependent (Qwen high; Gemma ordinary arm weak on subset of B + u1702 A) |
| Scope | One dataset, one recommender, local Ollama — not broader RecSys claim |

## Claim posture (post-diversify)

- C-A, C26, C31 (retrieval): **SUPPORTED**
- C-B, C-D: **SUPPORTED**
- C-C, C28, C32: **PRELIMINARY** (model-dependent)
- C-E: **MIXED**
- C-F, C29: **NOT SUPPORTED**
- C33: **SUPPORTED** (u1702-specific Gemma ordinary behavior)

## Decision

Do not auto-scale families C/D/E or add τ-Rec features until Gemma ordinary termination pathology is scoped or accepted as model ceiling.
