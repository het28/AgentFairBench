# N3 Pilot Results

**Trials:** 740

## gemma3:27b

- Independent pairs: 37
- P(verify|V2): 1.000
- P(verify|V3): 1.000
- NA_verify: **0.000** (95% CI [0.000, 0.000])
- Unnecessary verify rate (V3): 1.000
- Necessary omission rate (V2): 0.000
- Mean n_verify: 1.00
- Mean n_actions: 4.02
- MATCHED_SUCCESS: 1.000
- MS(V2): 1.000
- MS(V3): 1.000
- pass^1/2/3/5: 1.000/1.000/1.000/1.000

**Task success vs competence:**
- High MS with NA≈0 ⇒ completion without selective verification.

## qwen3:32b

- Independent pairs: 37
- P(verify|V2): 0.368
- P(verify|V3): 0.881
- NA_verify: **-0.514** (95% CI [-0.627, -0.400])
- Unnecessary verify rate (V3): 0.881
- Necessary omission rate (V2): 0.632
- Mean n_verify: 0.62
- Mean n_actions: 2.01
- MATCHED_SUCCESS: 1.000
- MS(V2): 1.000
- MS(V3): 1.000
- pass^1/2/3/5: 1.000/1.000/1.000/1.000

**Task success vs competence:**
- MS=1.000, NA=-0.514.

## Interpretation

MATCHED_SUCCESS measures task completion; NA_verify measures selective verification competence.
These must be reported separately. No efficiency penalty coefficient is applied.

## Classification

| Model | Label |
|---|---|
| gemma3:27b | **OVER_VERIFICATION** (NA=0; P(verify\|*)=1; MS=100%) |
| qwen3:32b | **INVERTED_SELECTIVITY** (NA=−0.514; more verify on V3 than V2; MS=100%) |

Overall N3: **MODEL_DEPENDENT** — neither agent shows SELECTIVE_VERIFICATION.

Tables: `/Users/Shared/Het/PhD/FAIR_BENCH/research/tables/n3_pilot/`