# RecSys 2027 acceptance gap analysis

**Date:** 2026-08-27

---

## Missing evidence ranked

### CRITICAL

| Gap | Impact | Mitigation |
|---|---|---|
| **Multi-dataset (LastFM minimum)** | "ML-1M-only benchmark" rejection | Integrate LastFM + oracle gate + small LLM smoke |
| **Cross-ranker construct (BPR vs SASRec)** | "SASRec-engineered" rejection | Export BPR scenarios; test A/B discrimination |
| **Literature positioning filled** | Novelty rejection | Complete `LITERATURE_POSITIONING_MATRIX.md` with verified citations |

### HIGH

| Gap | Impact | Mitigation |
|---|---|---|
| C/D/E family evidence | Incomplete taxonomy | Scripted instrument tests on ML-1M |
| Resource release package | Reproducibility | `RESOURCE_RELEASE_READINESS.md` checklist |
| Fairness task diversity | Fairness reviewer | Second group definition on LastFM |
| pass^k with clearer n | Reliability claims | Report scenario-base pass^2 with CIs |

### MEDIUM

| Gap | Impact | Mitigation |
|---|---|---|
| DBbook integration | Full 3-dataset story | Phase after LastFM |
| NeuMF / BERT4Rec | Paradigm completeness | Add only if BPR gap insufficient |
| Cloud replication | External validity | Optional appendix |

### LOW

| Gap | Impact |
|---|---|
| Third LLM family | Diminishing returns |
| More than 5 trials | Unless pass^3 central |

---

## What is already sufficient for a workshop / arXiv benchmark note

- 240 diversified A/B + endpoint/process mismatch + I3 construct  

## What is needed for strong RecSys main track

- **LastFM + cross-ranker + resource release + literature table**

---

## Acceptance prognosis

| Story | Today | After CRITICAL gaps |
|---|---|---|
| Benchmark/evaluation | Borderline | **Competitive** |
| Method (AFD/M3) | Rejected | N/A |
| Full 3-dataset resource | Weak | **Strong** if DBbook added |

---

## Status

```
RECSYS_RESEARCH_STORY = PROMISING (core ML-1M evidence strong)
RECSYS_RESOURCE_STORY = WEAK (missing datasets + release packaging)
READY_FOR_FINAL_SCALE = NO
```
