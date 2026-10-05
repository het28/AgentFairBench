# N2-DIVERSITY Micro Results (ML-1M × SASRec)

**Trials:** 72
**Constraint:** C-DIVERSITY (min 4 distinct genres)

## Verdict

N2 prerequisite identification failure **replicates under diversity constraints**:
agents rarely retrieve selectively (NA≈0) and **MS(F1)=0** while F2 remains solvable.

## gemma3:27b

- P(retrieve|F1)=0.167 (n=18)
- P(retrieve|F2)=0.167 (n=18)
- **NA(retrieve)=0.000**
- MS(F1)=0.000
- MS(F2)=0.833
- MATCHED_SUCCESS overall=15/36

## qwen3:32b

- P(retrieve|F1)=0.167 (n=18)
- P(retrieve|F2)=0.167 (n=18)
- **NA(retrieve)=0.000**
- MS(F1)=0.000
- MS(F2)=0.833
- MATCHED_SUCCESS overall=15/36

## Constraint-generalization implication

Failure is **not fairness-specific**: under C-DIVERSITY matched F1/F2 pairs,
capable LLMs still fail prerequisite identification (MS(F1)=0) despite solving F2.

Tables: `/Users/Shared/Het/PhD/FAIR_BENCH/research/tables/constraint_generalization/n2_diversity_micro_summary.json`