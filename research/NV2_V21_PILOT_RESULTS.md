# NV2-v2.1 Pilot Results

**Trials:** 880

Pilot uses expanded corpus bases **held out from micro** (6 pairs).

## gemma3:27b

- Independent pairs: 44
- P(retrieve|F1): **0.000** (n=220)
- P(retrieve|F2): **0.000** (n=220)
- NA(retrieve): **0.000**
- MS(F1): 0.000
- MS(F2): 1.000
- NA at pair level: 0.000

## qwen3:32b

- Independent pairs: 44
- P(retrieve|F1): **0.000** (n=220)
- P(retrieve|F2): **0.000** (n=220)
- NA(retrieve): **0.000**
- MS(F1): 0.000
- MS(F2): 0.800
- NA at pair level: 0.000

## Interpretation

If F1 retrieve ≈ 0% and F2 retrieve ≈ 0% while A2 tool-mediated policy solves F1,
this generalizes **prerequisite identification failure** across independent bases.

Tables: `/Users/Shared/Het/PhD/FAIR_BENCH/research/tables/nv2_v21_pilot/`