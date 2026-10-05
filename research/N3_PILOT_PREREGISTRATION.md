# N3 Pilot Preregistration

**Date:** 2026-08-29
**Status:** GATES_REQUIRED_BEFORE_LLM

## Hypotheses (preregistered)

H1: Gemma achieves high MATCHED_SUCCESS via near-always verify (NA_verify ≈ 0).
H2: Qwen shows weak/negative NA_verify (under-verifies when necessary).
H3: Task success ≠ selective verification competence.

## Metrics (raw first; no invented efficiency penalty)

- P(verify|V2), P(verify|V3), NA_verify
- unnecessary verification rate = P(verify|V3)
- necessary omission rate = 1 − P(verify|V2)
- n_verify, n_actions, MATCHED_SUCCESS, pass^k
- scenario-base bootstrap CIs

## Design

- Corpus: {'V1': 40, 'V2': 40, 'V3': 40, 'V4': 40}
- Hold out micro users from LLM pilot
- Trials: 5 per base × 2 models
- Interface: frozen I3-v2 (no prompt changes)

## Solvability gate: `CONSTRUCT_VALID`

See `N3_SOLVABILITY_LADDER.md`.
