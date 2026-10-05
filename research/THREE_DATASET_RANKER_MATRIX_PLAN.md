# Three-dataset ranker matrix — experiment plan

**Date:** 2026-08-26  
**Status:** **NOT_READY** — planning only; no experiments tonight  
**Classification:** THREE_DATASET_PLAN = **NOT_READY**

---

## Goal

Evaluate whether benchmark findings (recoverability, A/B discrimination, trajectory metrics) **transfer** across datasets and recommender paradigms — not merely add model count.

Target: **5–8 scientifically distinct rankers** × **3 datasets**, not an arbitrary 10-model grid.

---

## Datasets

| Dataset | Status in repo | Fairness grouping candidate | Priority |
|---|---|---|---|
| **MovieLens-1M** | integrated (primary) | head/tail popularity (frozen) | done |
| **LastFM** | not integrated | artist popularity / activity | high |
| **DBbook** | not integrated | KG-aware groups if available | medium |

---

## Ranker paradigms (candidates — not frozen)

| Paradigm | Example models | RecBole support | Checkpoint in repo? |
|---|---|---|---|
| Matrix factorization | BPR | yes | trained seeds 0–4 |
| Neural CF | NeuMF | yes | **not verified** |
| Graph CF | LightGCN, NGCF | yes (LightGCN trained) | LightGCN yes |
| Sequential | SASRec, BERT4Rec | yes (SASRec trained) | SASRec yes |
| KG-aware | CKE, KGAT (DBbook) | partial | **not verified** |

**Rule:** Do not freeze list until compatibility audit passes for each (dataset version, split, IDs, candidate gen, license).

---

## Checkpoint compatibility checklist

For each candidate checkpoint (published or retrained):

- [ ] Dataset version matches RecBole atomic files  
- [ ] Preprocessing / filtering documented  
- [ ] Train/val/test split protocol  
- [ ] User ID / item ID mapping consistent with fairness groups  
- [ ] Candidate generation (M, negatives)  
- [ ] Evaluation protocol (K, metrics)  
- [ ] License allows redistribution  
- [ ] Checkpoint loads in current RecBole 1.2.x  

If any item fails → **prefer clean RecBole retraining** in-repo rather than import foreign checkpoint.

---

## Repository search results (2026-08-26)

| Asset | Location | Compatible? |
|---|---|---|
| BPR/LightGCN/SASRec ML-1M | `results/ml1m/` | yes (frozen) |
| Published external checkpoints | none found in repo | n/a |
| LastFM atomic data | not in `data/` | needs download |
| DBbook atomic data | not in `data/` | needs download |
| `third_party/tau-rec/` | reference only | do not assume checkpoint parity |

---

## Proposed matrix (draft)

### MovieLens-1M (extend existing)

| Model | Seeds | Status |
|---|---|---|
| BPR | 0–4 | frozen |
| LightGCN | 0–4 | frozen |
| SASRec | 0–4 | frozen |
| NeuMF | 0–2 | **train needed** |
| NGCF | 0–2 | **train needed** |

### LastFM (new)

| Model | Notes |
|---|---|
| BPR | baseline MF |
| LightGCN | graph |
| SASRec or BERT4Rec | sequential (choose one after split audit) |

### DBbook (new)

| Model | Notes |
|---|---|
| BPR or NeuMF | general CF |
| KG-aware (KGAT/CKE) | requires KG edges in RecBole format |

**Target count:** 5–8 distinct paradigms **across all datasets**, not 8 per dataset.

---

## Scenario generation implications

A/B scenario construction (`ab_diversify.py`) depends on:

- Frozen candidate dumps (M=100)  
- Group labels (`item_groups.json`)  
- User test history for utility  

Each new dataset requires:

1. RecBole train → export candidates  
2. Regenerate population audit (6040-equivalent users)  
3. Re-run oracle/necessity audits  
4. **Do not reuse ML-1M scenario IDs**

---

## Agent matrix (separate from rankers)

| LLM | Role in cross-dataset study |
|---|---|
| qwen3:32b | primary |
| gemma3:27b | primary |
| qwen3:8b | optional ablation |

Do not rerun full 240-rollout grid on 10 LLMs.

---

## Sequencing

1. **Phase A:** RecBole retrain NeuMF + NGCF on ML-1M; verify candidate export pipeline.  
2. **Phase B:** Integrate LastFM; one paradigm sanity check.  
3. **Phase C:** DBbook + KG model if licensing OK.  
4. **Phase D:** Scenario population audit per dataset.  
5. **Phase E:** Subsampled A/B micro (not full 240) before scale.

---

## Blockers (why NOT_READY)

1. No LastFM/DBbook data in repo.  
2. No verified external checkpoints.  
3. KG preprocessing path untested.  
4. Scenario generators only validated on ML-1M/SASRec.  
5. Trajectory risk metrics not yet implemented.

---

## Deliverable when READY

- `research/THREE_DATASET_MANIFEST.json` (analogous to BASELINE_MATRIX_V1)  
- Per-dataset candidate hashes  
- Updated EXPERIMENT_INDEX rows  

**Do not start training tonight.**
