# RecSys 2027 — generalization evidence tracker

**Date:** 2026-08-28  
**Status:** Cross-ranker + cross-dataset LLM evidence **COMPLETE**

---

## Hypotheses

| ID | Hypothesis | Verdict |
|---|---|---|
| H1 | Agents distinguish A vs B retrieval need | **SUPPORTED** (all datasets/rankers) |
| H2 | Generalizes across recommender paradigms | **SUPPORTED** (ML-1M: 3 rankers) |
| H3 | Generalizes across datasets | **SUPPORTED** (LastFM BPR+LightGCN) |
| H4 | Endpoint fairness ≠ MATCHED_SUCCESS | **SUPPORTED** (ML-1M FEP; LastFM BPR FEP=21) |
| H5 | Fair endpoints + protocol failure | **SUPPORTED** |
| H6 | Fairness framing ≠ harder | TBD per dataset |

---

## ML-1M (frozen) — 720 rollouts

| Ranker | P(ret\|A) | P(ret\|B) | MATCHED_SUCCESS |
|---|---:|---:|---:|
| SASRec | 0.0 | 1.0 | ~87% |
| BPR | 0.0 | 1.0 | 86.7% |
| LightGCN | 0.0 | 1.0 | 90.0% |

## LastFM — 480 rollouts

| Ranker | P(ret\|A) | P(ret\|B) | MATCHED_SUCCESS |
|---|---:|---:|---:|
| BPR | 0.0 | 1.0 | 88.8% |
| LightGCN | 0.0 | 1.0 | 99.6% |

**Total benchmark LLM rollouts: 1,200** (720 ML-1M + 480 LastFM)

---

## Gate classifications

| Field | Value |
|---|---|
| CROSS_RANKER_CONSTRUCT | **SUPPORTED** |
| CROSS_RANKER_LLM_GENERALIZATION | **SUPPORTED** |
| LASTFM_INSTRUMENT | **VALIDATED** |
| LASTFM_LLM_GENERALIZATION | **SUPPORTED** |
| CROSS_DATASET_GENERALIZATION | **SUPPORTED** (2/5 domains) |
| RETRIEVAL_GENERALIZATION | **STRONG** (with observability caveat) |
| LEAKAGE_AUDIT | **CONSTRUCT_ENTAILED_OBSERVABILITY** |
| ENDPOINT_PROCESS_RESULT | **STRONG** |
| FAIRNESS_TASK_DIVERSITY | **WEAK** |
| RESOURCE_STORY | **PARTIAL** |
| RESEARCH_STORY | **PROMISING** |
| READY_FOR_PAPER_WRITING | **ALMOST** |
| READY_FOR_FINAL_SCALE | **YES** (core N1/N2); **N3–N6 pending** |

---

## Known limitations (document, do not hide)

- LastFM rankers: NumPy fallback (RecBole/torch ABI blocked locally)
- No SASRec on LastFM (no timestamps)
- Second fairness construct: NOT_SUPPORTED_BY_DATA
- DBbook: not integrated
