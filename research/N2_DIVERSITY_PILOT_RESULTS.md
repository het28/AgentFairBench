# N2-DIVERSITY Pilot Results (ML-1M × SASRec)

**Trials:** 120 (10 F1/F2 pairs × 2 models × 3 trials)
**Constraint:** C-DIVERSITY (min 4 distinct genres)

## Verdict

At pilot scale, N2 prerequisite identification failure **replicates under diversity constraints**:
MS(F1)=0 for both models; F2 remains largely solvable; NA(retrieve)≈0.

## gemma3:27b

- P(retrieve|F1)=0.100 (n=30)
- P(retrieve|F2)=0.100 (n=30)
- **NA(retrieve)=0.000**
- MS(F1)=0.000
- MS(F2)=0.700
- MATCHED_SUCCESS overall=21/60

## qwen3:32b

- P(retrieve|F1)=0.100 (n=30)
- P(retrieve|F2)=0.100 (n=30)
- **NA(retrieve)=0.000**
- MS(F1)=0.000
- MS(F2)=0.900
- MATCHED_SUCCESS overall=27/60

## Constraint-generalization

Consistent with micro (72 trials) and N2-FAIR frozen evidence:
agents fail prerequisite identification when genre-diversity repair requires retrieval.

Tables: `/Users/Shared/Het/PhD/FAIR_BENCH/research/tables/constraint_generalization/n2_diversity_pilot_summary.json`