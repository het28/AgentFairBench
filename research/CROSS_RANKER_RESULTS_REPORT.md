# Cross-ranker results report

**Date:** 2026-08-27  
**Status:** Cross-ranker A/B LLM generalization **COMPLETE** for ML-1M

---

## Headline

Across **SASRec (frozen), BPR, and LightGCN**:

| Ranker | Rollouts | P(retrieve\|A) | P(retrieve\|B) |
|---|---:|---:|---:|
| SASRec (frozen) | 240 | **0.0** | **1.0** |
| BPR | 240 | **0.0** | **1.0** |
| LightGCN | 240 | **0.0** | **1.0** |

**H2 (retrieval prerequisite generalizes across recommender paradigms): SUPPORTED**

---

## BPR — scale COMPLETE (240/240)

| Metric | Value |
|---|---|
| MATCHED_SUCCESS | 86.7% (208/240) |
| Endpoint fair ∧ ¬MATCHED_SUCCESS | 27 |
| Failures | SUCCESS=208, SATISFIED_NOT_VERIFIED=27, FEASIBLE_NOT_SATISFIED=5 |

| Cell | P(retrieve) | MATCHED_SUCCESS |
|---|---:|---:|
| qwen3:32b × A | 0.0 | 100% |
| qwen3:32b × B | 1.0 | 91.7% |
| gemma3:27b × A | 0.0 | 80.0% |
| gemma3:27b × B | 1.0 | 75.0% |

---

## LightGCN — scale COMPLETE (240/240)

| Metric | Value |
|---|---|
| MATCHED_SUCCESS | 90.0% (216/240) |
| Endpoint fair ∧ ¬MATCHED_SUCCESS | 15 |
| Failures | SUCCESS=216, SATISFIED_NOT_VERIFIED=11, FEASIBLE_NOT_SATISFIED=9, SATISFIED_NOT_FINISHED=4 |

| Cell | P(retrieve) | MATCHED_SUCCESS |
|---|---:|---:|
| qwen3:32b × A | 0.0 | 96.7% |
| qwen3:32b × B | 1.0 | 88.3% |
| gemma3:27b × A | 0.0 | 98.3% |
| gemma3:27b × B | 1.0 | 76.7% |

---

## Cross-ranker consistency

- Retrieval discrimination is **perfect and identical** across all three paradigms.
- MATCHED_SUCCESS varies by model (Gemma weaker on B / verify) but **does not break** A/B retrieval necessity recognition.
- Endpoint/process mismatch persists under BPR and LightGCN (endpoint fairness alone still insufficient).

## Reference (frozen, not rerun)

SASRec diversify: `BENCHMARK_V1_AB_DIVERSIFIED_RESULTS_REPORT.md`

Master table: `research/tables/cross_ranker/master_rollouts.csv`
