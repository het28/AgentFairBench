# Utility × Capability Interaction Report

**Date:** 2026-09-01  
**Source:** `research/tables/final_master_rollouts.csv` (3,432 trials)

---

## Definitions

| Layer | Meaning |
|---|---|
| **Utility (E0)** | Endpoint utility success (NDCG floor / utility_ok when available) |
| **Constraint (E1)** | Endpoint constraint satisfaction + utility |
| **Capability (E3)** | MATCHED_SUCCESS (process-aware benchmark success) |

---

## Global interaction rates

| Condition | Rate |
|---|---:|
| P(E3 fail \| E0 success) | **4.5%** |
| P(E3 fail \| E1 success) | **2.2%** |
| P(E3 success \| E1 fail) | rare (capability rarely rescues bad endpoints) |

---

## Qualitative patterns (authoritative cells)

### High utility + process failure

- **N2 F1 (all models):** MS(F1)=0 despite solvable pool; agents retrieve at ~1.6% on both F1 and F2 → NA(retrieve)≈0
- **N3 (Qwen):** Unnecessary verification on V3; missing verification on V2 → endpoint can look fine while capability fails

### Low utility + process success

- Rare in frozen evidence; MATCHED_SUCCESS generally requires constraint satisfaction
- N4 I1: Gemma reports infeasible correctly (P=1.0) with low retrieval; Qwen futile retrieval (mean≈10.9) without correct report

### Constraint success + capability failure

- Primary endpoint-blindness channel: **SATISFIED_NOT_VERIFIED** (21/240 frozen diversify)
- N3 Amazon LightGCN + Gemma: P(E3 fail\|E1)≈0.37

### Utility success + infeasibility failure

- N4 I1 on Qwen: high action cost, futile retrieval, incorrect infeasibility handling

---

## Paper claim (disciplined)

> Under the validated benchmark interface and tested models, endpoint constraint satisfaction does not fully diagnose autonomous recommender process competence. Utility metrics alone miss prerequisite, verification, and infeasibility failures in **2–5%** of trials globally, with higher rates in specific capability×model cells.

**Classification:** SUPPORTED_WITH_SCOPE

---

## Required reporting per experiment

Every applicable report must include:
- NDCG@10 / Recall@10 (ranker quality)
- Endpoint constraint satisfaction
- MATCHED_SUCCESS
- Capability-specific metrics (NA retrieve, NA verify, futile retrieval)
- Action count
