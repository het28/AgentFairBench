# Three-dataset benchmark audit

**Date:** 2026-08-27  
**Purpose:** Can the benchmark construct be instantiated on ML-1M, LastFM, DBbook?

---

## Summary

| Dataset | In repo? | RecBole config? | Checkpoints? | Benchmark scenarios? | Status |
|---|---|---|---|---|---|
| **MovieLens-1M** | Yes (gitignored `data/recbole/ml-1m/`) | `configs/datasets/ml-1m.yaml` | BPR, LightGCN, SASRec seeds 0–4 | **428+ LLM trajectories, 240 diversify frozen** | **VALIDATED** |
| **LastFM** | **No** | **No** | **No** | **No** | **NOT_READY** |
| **DBbook** | **No** | **No** | **No** | **No** | **NOT_READY** |

---

## MovieLens-1M (authoritative)

| Property | Value |
|---|---|
| Source | GroupLens MovieLens 1M (Feb 2003) |
| RecBole format | Atomic `ml-1m.inter` |
| Users (test export) | 6040 (benchmark scenarios) |
| Items | ~3706 |
| Feedback | Implicit (all ratings) |
| Sparsity | Standard ML-1M |
| Split (BPR/LightGCN) | RS [0.8, 0.1, 0.1], TO |
| Split (SASRec) | LS leave-one-out |
| Candidate gen | Top-M=100 export per user |
| Group definition | **Popularity head/tail** (top 20% items = head, training counts) |
| Checkpoints | `results/ml1m/{bpr,lightgcn,sasrec}/seed_{0-4}/` |
| Checkpoint status | **COMPATIBLE** (trained in-repo, manifest.json) |
| License | GroupLens / academic use |

**Assets:** ~272–274 MB per model seed (candidates.jsonl + groups).

---

## LastFM (audit only — not integrated)

| Property | Expected (RecBole literature) | Repo status |
|---|---|---|
| RecBole dataset name | `lastfm` (verify version) | **Not present** |
| Users / items | ~1.8K users, ~17K artists (typical) | N/A |
| Feedback | Implicit plays/listens | N/A |
| KG | No | N/A |
| Group candidates | **Artist popularity** (head/tail), activity strata | Needs design — see `DATASET_FAIRNESS_TASK_DESIGN.md` |
| Sequential models | SASRec, BERT4Rec plausible | UNVERIFIED |
| Checkpoint | None in repo | UNVERIFIED |

**Action required:** Download RecBole atomic LastFM; freeze preprocessing; train pilot rankers; **do not copy ML-1M head/tail blindly**.

**Status:** `NOT_READY` → target `INSTRUMENT_ONLY` after data + oracle gate.

---

## DBbook (audit only — not integrated)

| Property | Expected | Repo status |
|---|---|---|
| RecBole dataset | `dbbook2014` or related (verify exact name) | **Not present** |
| KG edges | Book–author–genre relations | Required for KG-aware models |
| Group candidates | **Author exposure**, genre segment, or catalog coverage | Needs design — no fabricated demographics |
| KG-aware models | KGAT, CKE (if RecBole supports) | UNVERIFIED |
| Checkpoint | None | UNVERIFIED |

**Action required:** Verify RecBole DBbook compatibility, license, KG preprocessing.

**Status:** `NOT_READY`

---

## Cross-dataset risks

1. Different splits (RS vs LS) — **do not compare raw NDCG across paradigms**  
2. Different group semantics — **document per dataset**  
3. Scenario generators must be **re-run per dataset** — no scenario ID portability  
4. Do not mix dataset versions silently  

---

## Oracle gate (before LLM on new datasets)

100% deterministic oracle validation on selected bases — same standard as diversify corpus (80/80 PASS).

---

## Classification

| Dataset | Classification |
|---|---|
| MOVIELENS | **VALIDATED** (I3 A/B 240) |
| LASTFM | **NOT_READY** |
| DBBOOK | **NOT_READY** |
