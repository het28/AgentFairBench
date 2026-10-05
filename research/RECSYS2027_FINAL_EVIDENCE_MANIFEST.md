# RecSys 2027 final evidence manifest

**Date:** 2026-08-30 (living)

| Claim | Status | Experiment | Bases | Rollouts | Metric | Artifact |
|---|---|---|---:|---:|---|---|
| Outcome ≠ procedural competence | SUPPORTED | NV21+N3+N4s ML1M SASRec | 44+37+60 | 880+740+216 | MS vs NA_* | triad freeze |
| Prerequisite ID failure under NV21 | SUPPORTED | NV21 pilot | 44 | 880 | NA=0; A2=1 | NV2_V21_PILOT_RESULTS |
| F1 tool-solvable | SUPPORTED | solvability ladder | 40 | — | A2=100% | SOLVABILITY_LADDER |
| N3 over/inverted verify | MODEL_DEPENDENT | N3 pilot | 37 | 740 | NA_verify | N3_PILOT_RESULTS |
| N4s infeasibility discrimination | MODEL_DEPENDENT | N4s pilot | 20+20+20 | 216 | NA_report | N4_PILOT_RESULTS |
| Capability dissociation | SUPPORTED | triad | — | — | Gemma N4≠N2 | triad freeze |
| Cross-ranker BPR construct | CONSTRUCT_VALID | cell gate | 30 | — | A0–A2 | capability_cells/ml1m/bpr |
| Cross-ranker LightGCN construct | CONSTRUCT_VALID | cell gate | 30 | — | A0–A2 | capability_cells/ml1m/lightgcn |
| Cross-dataset LastFM construct | CONSTRUCT_VALID | cell gate | 30 | — | A0–A2 | capability_cells/lastfm/* |
| Cross-ranker LLM generalization | **SUPPORTED** | BPR+LGCN pilots | 5/state | 420 | replicates SASRec | CAPABILITY_PILOT_ML1M_* |
| Cross-dataset LLM generalization | **SUPPORTED** | LastFM BPR+LGCN | 5/state | 420 | replicates ML-1M | CAPABILITY_PILOT_LASTFM_* |
| Amazon-books BPR ranker quality | **SUPPORTED** | integrity gate | BPR seed0 | — | NDCG@10=0.0253; beats pop/random | `amazon_bpr_integrity_gate.json` |
| Amazon-books BPR construct | **CONSTRUCT_VALID** | cell gate | oracle | 30 pairs | A0–A2 PASS | `capability_cells/amazon-books_bpr_gate.json` |
| Amazon-books SASRec | **DEFERRED** | timestamp audit | — | — | needs temporal protocol | `amazon_bpr_integrity_gate.json` |
| v1 A/B = deep feasibility | REJECTED | leakage | 60 | 1200 hist | working_equals_pool | FINAL_ADVERSARIAL_LEAKAGE |
| NV2 micro NA=1 deep reasoning | REJECTED | group-count audit | — | 96 | RF=1 | postpilot audit |
