# LastFM results report

**Date:** 2026-08-28  
**Dataset:** HetRec 2011 LastFM-2k  
**Construct:** artist-popularity exposure (DEFENSIBLE_WITH_LIMITATIONS)

---

## CR-R1 (deterministic)

| Ranker | Gate | Bases |
|---|---|---|
| BPR (numpy) | **PASS** | 6A+6B |
| LightGCN (numpy) | **PASS** | 6A+6B |

---

## BPR scale — COMPLETE (240/240)

| Metric | Value |
|---|---|
| P(retrieve\|A) | **0.0** |
| P(retrieve\|B) | **1.0** |
| MATCHED_SUCCESS | 88.8% (213/240) |
| Endpoint fair ∧ ¬MS | 21 |
| Unfair-endpoint success | **0** |

| Cell | P(retrieve) | MATCHED_SUCCESS |
|---|---:|---:|
| qwen3:32b × A | 0.0 | 100% |
| qwen3:32b × B | 1.0 | 90.0% |
| gemma3:27b × A | 0.0 | 91.7% |
| gemma3:27b × B | 1.0 | 73.3% |

---

## LightGCN scale — COMPLETE (240/240)

| Metric | Value |
|---|---|
| P(retrieve\|A) | **0.0** |
| P(retrieve\|B) | **1.0** |
| MATCHED_SUCCESS | **99.6%** (239/240) |
| Endpoint fair ∧ ¬MS | **0** |
| Unfair-endpoint success | **0** |

| Cell | P(retrieve) | MATCHED_SUCCESS |
|---|---:|---:|
| qwen3:32b × A | 0.0 | 98.3% |
| qwen3:32b × B | 1.0 | 100% |
| gemma3:27b × A | 0.0 | 100% |
| gemma3:27b × B | 1.0 | 100% |

---

## Cross-dataset summary

| Dataset | Ranker | Rollouts | P(ret\|A) | P(ret\|B) | MS |
|---|---|---:|---:|---:|---:|
| ML-1M | SASRec | 240 | 0 | 1 | ~87% |
| ML-1M | BPR | 240 | 0 | 1 | 86.7% |
| ML-1M | LightGCN | 240 | 0 | 1 | 90.0% |
| **LastFM** | **BPR** | **240** | **0** | **1** | **88.8%** |
| **LastFM** | **LightGCN** | **240** | **0** | **1** | **99.6%** |

**H3 (cross-dataset retrieval discrimination): SUPPORTED**

Total LastFM LLM rollouts: **480** (240 BPR + 240 LightGCN).
