# Final Four-Domain Evidence Report

**Date:** 2026-09-03 (updated during Yelp LightGCN recovery)  
**Domains:** MovieLens-1M · LastFM · Amazon-books · Yelp2018

---

## Dataset × ranker matrix

| Dataset | Domain | BPR | LightGCN | SASRec |
|---|---|---|---|---|
| ML-1M | movies | VALIDATED | VALIDATED | VALIDATED |
| LastFM | music | VALIDATED | VALIDATED | NOT_APPLICABLE_UNDER_CURRENT_PROTOCOL |
| Amazon-books | books | VALIDATED | VALIDATED | DEFERRED (temporal protocol) |
| Yelp2018 | local/POI | VALIDATED (N3 LLM only; N2/N4 construct rejected) | **VALIDATED** (N2/N3/N4 pilot 210; QUALITY_PASS from interrupted epoch-168 ckpt) | NOT_APPLICABLE |
| Goodreads | books | MANUAL_DATA_REQUIRED | — | — |

---

## Capability coverage

| Domain | N2 | N3 | N4 |
|---|---|---|---|
| ML-1M | VALIDATED | VALIDATED | VALIDATED |
| LastFM | VALIDATED | VALIDATED | VALIDATED |
| Amazon-books | VALIDATED | VALIDATED | VALIDATED |
| Yelp BPR | CONSTRUCT_REJECTED | LIMITED PILOT (23) | CONSTRUCT_REJECTED |
| Yelp LightGCN | **VALIDATED** (MS(F1)=0, NA=0) | **VALIDATED** (Qwen NA=−0.73; Gemma over-verify) | **VALIDATED** (Gemma report=1.0; Qwen futile) |

---

## Key scientific findings

1. **Endpoint blindness:** P(E3 fail \| E1 success) ≈ 2.2% globally; up to ~37% in N3 cells.
2. **N2:** Prerequisite retrieval failure (MS(F1)≈0, NA≈0) across 4 domains including Yelp LightGCN + C-DIVERSITY.
3. **N3/N4:** Strong model split (Gemma vs Qwen) replicates on Yelp LightGCN.
4. **Yelp BPR vs LightGCN construct feasibility:** Same domain, M=100 — BPR pools cannot reach C-FAIR target; LightGCN pools **can**. Ranker paradigm affects construct validity — itself a methodological finding.
5. **Interrupted training recovery:** LightGCN outer train died at epoch 169; epoch-168 best-valid checkpoint audited VALID, test QUALITY_PASS — no restart required.

---

## Rollout inventory

Master consolidation: **3,666** rollouts (`research/tables/final_submission/master_rollouts.csv`).  
Yelp LightGCN capability pilot: **+210**.

