# Final construct validation report

**Date:** 2026-08-28  
**Central construct:** NV2-v2.1 (`necessity_v2_1`)

## Classification

# `CONSTRUCT_VALID`

## Evidence chain

| Stage | Result | Artifact |
|---|---|---|
| v1 A/B | CONSTRUCT_ENTAILED (`working_equals_pool`) | `FINAL_ADVERSARIAL_LEAKAGE_AUDIT.md` |
| NV2 micro | NA=1.0 but group-count leak | `NV2_MICRO_RESULTS_REPORT.md` |
| NV2-v2.1 matching | 100% group-count match | `NV2_V21_MATCHING_AUDIT.md` |
| A0 oracle existence | 100% success | `NV2_V21_SOLVABILITY_LADDER.md` |
| A1 full-observation | 100% retrieve_correct | same |
| A2 tool-mediated | 100% success, NA=1.0 | same |
| A3 shallow heuristics | best NA=0.35 (no shortcut) | same |
| Leakage audit | LEAKAGE_LIMITED (utility signal legitimate) | `NV2_V21_ADVERSARIAL_LEAKAGE_AUDIT.md` |
| LLM micro | F2 MS=100%, F1 retrieve=0% | `NV2_V21_MICRO_RESULTS.md` |

## Scientific interpretation

1. **F1 is solvable** from information available through the benchmark interface (A2 PASS).
2. **Shallow metadata shortcuts do not solve** the task (A3 FAIL, structural leakage 0.50).
3. **LLM failure on F1 is agent capability failure**, not OBSERVATION_INSUFFICIENT.
4. Utility/ranking-quality differences between F1/F2 are **task-relevant**, not generator artifacts.

## Decision

**Proceed** with NV2-v2.1 in final experiment matrix.  
**Do not** claim v2 micro NA=1.0 as deep reasoning evidence.  
**Do** report v2.1 as adversarially validated prerequisite-selection construct.

## N4/I4 status

Independent axis validated: Gemma 100% `report_infeasible`, Qwen futile retrieval.  
Included in capability spine.

## Next authorized stages

1. NV2-v2.1 pilot (expanded bases, 5 trials)
2. N3 verification micro
3. Dataset/ranker scenario generation under oracle gates (no blind scale)
