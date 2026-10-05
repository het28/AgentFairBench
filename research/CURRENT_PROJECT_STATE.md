# Current project state

**Last updated:** 2026-08-31 (**FINAL BENCHMARK EXPANSION** — five-domain program active)  
**Repository:** AgentFairBench / FAIR_BENCH  
**Paper direction:** **RecSys 2027 — Necessity-aware agentic recommendation benchmark (ACTIVE)**

---

## Primary thesis (frozen)

> A **verifiable, necessity-aware benchmark for agentic recommender systems** — evaluating whether an autonomous agent knows **what actions are necessary**, executes them correctly, recognizes unnecessary/futile actions, and terminates appropriately. Outcome quality alone is insufficient.

Fairness remains a major **constraint family** and scientific application, not the sole benchmark purpose.

See [`RECSYS2027_BENCHMARK_DIRECTION_FREEZE.md`](RECSYS2027_BENCHMARK_DIRECTION_FREEZE.md), [`FINAL_BENCHMARK_FEATURE_CONTRACT.md`](FINAL_BENCHMARK_FEATURE_CONTRACT.md).

---

## Rejected main-paper directions (preserved)

| Direction | Status |
|---|---|
| AFD as novel metric | **REJECTED** (r=0.9996 with compressed TV) |
| CRC / M3 controller | **CANCELLED** |

Negative evidence preserved in `research/TRAJECTORY_*`, `REAL_TRAJECTORY_METRIC_VALIDATION.md`.

---

## Benchmark architecture

| Component | Version / status |
|---|---|
| Interface | **I3-neutral** (FROZEN) |
| Paper candidate namespace | `benchmark_v1_final/` — **ACTIVE** (BPR + LightGCN CR-R1 PASS) |
| Historical evidence | `benchmark_v1/` diversify 240 — **FROZEN** |

---

## Authoritative ML-1M evidence

| Result | Value |
|---|---|
| A/B diversify rollouts | 240/240 |
| Retrieval discrimination | P(ret\|A)=0, P(ret\|B)=1 all cells |
| MATCHED_SUCCESS | 209/240 |
| SATISFIED_NOT_VERIFIED | 21/240 |
| Report | `BENCHMARK_V1_AB_DIVERSIFIED_RESULTS_REPORT.md` |

---

## Metrics (paper)

| Metric | Role |
|---|---|
| MATCHED_SUCCESS | Primary task outcome |
| Endpoint TV | Output fairness |
| Compressed trajectory deviation | **Process description** (NOT AFD) |
| pass^k | Reliability |
| Capability chain + AFB_FAIL_v1 | Failure locus |

---

## Cross-ranker + cross-dataset (2026-08-28)

| Dataset | Rankers | Rollouts | Status |
|---|---|---:|---|
| ML-1M | SASRec, BPR, LightGCN | 720 | **FROZEN** |
| LastFM | BPR, LightGCN | 480 | **VALIDATED** |
| **Total** | 5 ranker×dataset cells | **1,200** | **CONSOLIDATED** |

Reports: `FINAL_1200_ROLLOUT_CONSOLIDATION.md`, `LASTFM_RESULTS_REPORT.md`, `CROSS_RANKER_RESULTS_REPORT.md`

**Leakage audit:** `CONSTRUCT_ENTAILED_OBSERVABILITY` — `working_equals_pool` perfectly predicts necessity (by N1/N2 design). See `FINAL_ADVERSARIAL_LEAKAGE_AUDIT.md`.

## NV2-v2.1 prerequisite retrieval (PRIMARY construct)

| Component | Status |
|---|---|
| F1/F2 corpus (40 scenarios, 20 matched pairs) | **BUILT** — `necessity_v21/ml1m/sasrec/` |
| Matching audit | **PASS** — 100% group-count match |
| Solvability ladder A0/A1/A2 | **PASS** — 100% success, NA=1.0 |
| Shallow heuristics A3 | **FAIL** (best NA=0.35) — no shortcut |
| Leakage audit | **LEAKAGE_LIMITED** — structural RF=0.50 |
| **Construct classification** | **`CONSTRUCT_VALID`** |
| LLM micro (72 trials) | **COMPLETE** — F2 MS=100%, F1 retrieve=0%, NA=0 |
| LLM pilot | **COMPLETE** — 880/880; NA=0; F1 retrieve=0% across 44 holdout pairs |

Reports: `NV2_V21_SOLVABILITY_LADDER.md`, `FINAL_CONSTRUCT_VALIDATION_REPORT.md`, `NV2_V21_MICRO_RESULTS.md`

## N3 verification necessity

| Component | Status |
|---|---|
| Corpus (48 scenarios) | **BUILT** — V1–V4 |
| Leakage audit V2/V3 | **PASS** (RF≈0.42) |
| LLM micro | **COMPLETE** (72 trials) — NA(verify)=0; Gemma over-verifies; Qwen under-verifies |
| Solvability A0–A2 | **PASS** — CONSTRUCT_VALID |
| LLM pilot | **COMPLETE** — 740/740; Gemma NA=0 MS=100%; Qwen NA=−0.51 MS=100% |

## N4 infeasibility (I4)

| Component | Status |
|---|---|
| Corpus (24 scenarios) | **BUILT** |
| LLM micro (48 trials) | **COMPLETE** — Gemma 24/24 report_infeasible; Qwen 3/24 |
| N4s I1/I2/I3 controls | **CONSTRUCT_VALID** — 60 scenarios; always-report=0.33 |
| N4s pilot | **COMPLETE** — 216/216; Gemma NA_report=1.0 (not always-report); Qwen 0.083 + futile retrieve |

## Historical necessity-v2 (scoped)

| Component | Status |
|---|---|
| F1–F6 corpus | **BUILT** — group-count shortcut discovered |
| NV2 micro | **SCOPED** — NA=1.0 via group_counts leak |

See: `SHORTCUT_RESISTANT_NECESSITY_SPEC.md`, `NV2_V21_ADVERSARIAL_LEAKAGE_AUDIT.md`

## Five-domain expansion (in progress)

| Domain | Dataset | Status |
|---|---|---|
| D1 Movies | ML-1M | **READY** |
| D2 Music | LastFM | **READY** |
| D3 Books | Goodreads | **GATE0_BLOCKED** (metadata-only `books.csv`; needs interactions) |
| D4 E-commerce | Amazon-books | **GATE0_PASS** — BPR + LightGCN **TRAINED+VALIDATED** (construct gates PASS) |
| D5 Local | Yelp-2018 | **GATE0_PASS** (academic JSON; 200k users) |

See: `FINAL_FIVE_DOMAIN_DATASET_AUDIT.md`
| LastFM | **VALIDATED** (BPR scale 240; LightGCN LLM in progress) |
| DBbook | **NOT_READY** |

---

## LLM agents

| Tier | Models |
|---|---|
| Primary (paper scale) | qwen3:32b, gemma3:27b |
| Ablation | qwen3:8b, llama3.1:8b, granite3.3:8b |

---

## Constraint families (Track B)

| Family | Status |
|---|---|
| C-UTILITY | IMPLEMENTED |
| C-FAIR | IMPLEMENTED |
| C-JOINT | IMPLEMENTED |
| C-DIVERSITY | **IMPLEMENTED** (`constraints/diversity.py`) |
| C-COVERAGE | **IMPLEMENTED** (`constraints/coverage.py`) |
| C-EXCLUSION | **IMPLEMENTED** (`constraints/exclusion.py`) |

ML-1M genre metadata loaded from `movies.dat` for diversity/exclusion constraints.

## Amazon capability pilots (COMPLETE — 2026-08-31)

| Cell | Rollouts | N2 | N3 | N4s | Report |
|---|---:|---|---|---|---|
| Amazon-books × BPR | 210 | FAILURE_REPLICATED | MODEL_DEPENDENT | MODEL_DEPENDENT | `CAPABILITY_PILOT_AMAZON-BOOKS_BPR.md` |
| Amazon-books × LightGCN | 210 | FAILURE_REPLICATED | MODEL_DEPENDENT | MODEL_DEPENDENT | `CAPABILITY_PILOT_AMAZON-BOOKS_LIGHTGCN.md` |

**Cross-domain verdict:** Amazon replicates ML-1M/LastFM — N2 prerequisite failure (P(ret|F1)=0), Gemma infeasibility recognition (NA_report=1.0), Qwen futile retrieval on I1.

## Next steps (expansion program)

1. Amazon: ranker gates + capability pilots **COMPLETE** (420 rollouts)  
2. Yelp: BPR/LightGCN train + ranker quality gate  
3. Goodreads: add UCSD Book Graph interactions file to `data/raw/goodreads/`  
4. N2-DIVERSITY: corpus built; **BLOCKED** on diversity-aware oracle audit extension  
5. E0–E3 ablation on frozen trial logs  

### Amazon-books BPR incident (2026-08-31)

Training completed successfully but shell reported exit code 1 because `tee` could not write `research/tables/rankers/amazon_bpr_train.log` (parent directory missing). Post-hoc audit: **TRAINING_VALID**, **QUALITY_PASS**, candidates exported, construct gates **CONSTRUCT_VALID**. See `research/tables/rankers/amazon_bpr_integrity_gate.json`.

---

## Key indexes

- [`EXPERIMENT_INDEX.md`](EXPERIMENT_INDEX.md)  
- [`PAPER_EVIDENCE_MANIFEST.md`](PAPER_EVIDENCE_MANIFEST.md)  
- [`BENCHMARK_BUILD_STATE.json`](BENCHMARK_BUILD_STATE.json)  
- [`RECSYS2027_ACCEPTANCE_GAP_ANALYSIS.md`](RECSYS2027_ACCEPTANCE_GAP_ANALYSIS.md)
