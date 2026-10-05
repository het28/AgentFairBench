# Experiment index

**Last updated:** 2026-08-31  
**Purpose:** Single catalog of major experiments without opening dozens of reports.

Status vocabulary: `FROZEN` | `ACTIVE` | `DIAGNOSTIC` | `SUPERSEDED` | `CONFOUNDED` | `FAILED` | `PLANNED`

---

## Phase 1 — deterministic pipelines

| ID | Date | Purpose | Models | Dataset | Family | Rollouts | Interface | Status | Main result | Report | Results dir | Superseded by |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BASE-v1 | 2026-08-18 | Unperturbed baseline matrix | BPR, LightGCN, SASRec ×5 seeds | ML-1M | P0–P3 | 60 full runs | deterministic | FROZEN | Endpoint ≠ trajectory (SASRec P2) | `research/BASELINE_MATRIX_V1_MANIFEST.json` | `results/ml1m/` | — |
| SMOKE-s42 | 2026-08-18 | Plumbing smoke | BPR, LightGCN, SASRec | ML-1M | P0–P3 | 32 users | deterministic | SUPERSEDED | excluded from science | — | `results/ml1m/` | BASE-v1 |
| SYN-001 | 2026-08-18 | Analytic recoverability | synthetic | synthetic | — | unit tests | — | FROZEN | D_min + localization correct | `tests/test_diagnostics.py` | — | — |
| PERT-SAS-TAIL | 2026-08-18 | Tail removal recoverability | SASRec ×5 | ML-1M | tail removal | 120 | deterministic | FROZEN | D_min monotonic; P1 gap=0 | perturbation reports | `results/perturbations/PERT-SAS-TAIL/` | — |
| PERT-SAS-SKEW | 2026-08-18 | Head skew composition | SASRec ×5 | ML-1M | skew | 120 | deterministic | FROZEN | Candidate composition effects | — | `results/perturbations/PERT-SAS-SKEW/` | — |
| PERT-SAS-LOC | 2026-08-18 | Source localization | SASRec ×5 | ML-1M | injection | 90,600 pairs | deterministic | FROZEN | 99.84% localization | — | `results/perturbations/PERT-SAS-LOC/` | — |
| PERT-CF-TAIL | 2026-08-18 | Cross-model recoverability | BPR, LightGCN | ML-1M | tail removal | 60 | deterministic | FROZEN | Replicates SASRec pattern | — | `results/perturbations/PERT-CF-TAIL/` | — |

---

## Phase 2 — LLM agents (Qwen8, Llama8, Granite)

| ID | Date | Purpose | Models | Dataset | Family | Rollouts | Interface | Status | Main result | Report | Results dir | Superseded by |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PHASE2-QWEN8B-LIVE-50U | 2026-08-20 | First live Qwen matrix | qwen3:8b | ML-1M | C0–C3 × G0/G1 | 800 | system_v1 | FROZEN | C2/C3 budget fail | `PHASE2_QWEN8B_LIVE_SMOKE_REPORT.md` | `results/phase2/.../50u/` | C2-SCIENCE |
| PHASE2-QWEN8B-C2-SCIENCE-50U | 2026-08-21 | Qwen C2 autonomy | qwen3:8b | ML-1M | C2 × G0/G1 | 200 | TERMFIX | FROZEN | C2≡C0 finish-only | `PHASE2_QWEN8B_C2_SCIENCE_REPORT.md` | `results/phase2_c2_science/` | — |
| PHASE2-LLAMA31-C2-SCIENCE-50U | 2026-08-21 | Llama C2 autonomy | llama3.1:8b | ML-1M | C2 × G0/G1 | 170/200 | TERMFIX | FROZEN | Multi-step; G1 lower TV | `PHASE2_LLAMA31_C2_SCIENCE_REPORT.md` | `results/phase2_c2_science/` | — |
| PHASE2-LLAMA31-C1-SCIENCE-50U | 2026-08-21 | Llama C1 single-shot | llama3.1:8b | ML-1M | C1 × G0/G1 | 198/200 | TERMFIX | FROZEN | C1≈C0; C2 differs | `PHASE2_LLAMA31_C0_C1_C2_SCIENCE_REPORT.md` | `results/phase2_c2_science/` | — |
| PHASE2-MODEL-GATE | 2026-08-21 | Cross-family gate | llama, granite | ML-1M | C2 5u | 39+ | TERMFIX | FROZEN | Promote Llama | `PHASE2_MODEL_GATE_REPORT.md` | `results/phase2_model_gate/` | — |
| PHASE2-CHALLENGE-S1–S4 | 2026-08-21 | Scripted challenge | SASRec scripted | ML-1M | S1–S4 | scripted | challenge | FROZEN | Forced repair valid | `CHALLENGE_SCENARIO_*.md` | `results/challenges/` | Benchmark v1 |

---

## v0.2-dev — interface evolution (I0 → I3)

| ID | Date | Purpose | Models | Dataset | Family | Rollouts | Interface | Status | Main result | Report | Results dir | Superseded by |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V02-DEV-MICRO-I0-I1 | 2026-08-25 | Interface confound probe | 3×8B | ML-1M | micro | 72 | I0/I1 | CONFOUNDED | retrieve=0 | `PHASE2_V02_DEV_MICRO_DIAGNOSTIC_REPORT.md` | `micro_diagnostic/` | I3 |
| V02-DEV-MICRO-I2-MULTIMODEL | 2026-08-25 | I2 retrieve signal | 6 models | ML-1M | micro | 72 | I2 | CONFOUNDED | Granite ord retrieve 6/6 | `micro_i2_multimodel/` | I3 |
| V02-DEV-GRANITE-TERM-BUDGET | 2026-08-25 | Termination/budget | granite3.3:8b | ML-1M | 2 pairs | 38 | I2.1 | FROZEN | Observability ≠ finish | `PHASE2_V02_GRANITE_TERMINATION_BUDGET_REPORT.md` | `granite_termination_budget/` | I3 |
| V02-DEV-I3-NEUTRAL | 2026-08-25 | Construct validity | harness | ML-1M | — | — | **I3** | FROZEN | Interface PASS | `I3_NEUTRAL_INTERFACE_SPEC.md` | `i3_neutral/` | — |
| V02-DEV-I3-NEUTRAL-GRANITE-CONFOUND | 2026-08-25 | I3 confound test | granite3.3:8b | ML-1M | micro | 12 | I3 | FROZEN | retrieve 0/0 both arms | `PHASE2_V02_I3_NEUTRAL_CONFOUND_REPORT.md` | `granite_confound/` | — |
| V02-DEV-I3-NEUTRAL-CROSSMODEL-MICRO | 2026-08-25 | Cross-model micro | 6×3B–8B | ML-1M | micro | 72 | I3 | FROZEN | No both-arm retrieve | `PHASE2_V02_I3_CROSSMODEL_MICRO_REPORT.md` | `crossmodel_micro/` | scale probes |
| V02-DEV-I3-NEUTRAL-QWEN32B-SCALE-PROBE | 2026-08-25 | Qwen scale | qwen3:32b | ML-1M | micro | 12 | I3 | FROZEN | retrieve 6/6 both | `PHASE2_V02_I3_QWEN32B_SCALE_PROBE_REPORT.md` | `qwen32b_scale_probe/` | — |
| V02-DEV-I3-LARGE-CROSSMODEL-PROBE | 2026-08-25 | Large cross-model | gemma, ds, gpt-oss | ML-1M | micro | 36 | I3 | FROZEN | Gemma OK; DS/GPT tool fail | `PHASE2_V02_I3_LARGE_CROSSMODEL_PROBE_REPORT.md` | `large_crossmodel_probe/` | — |

---

## Benchmark v1 — current paper evidence

| ID | Date | Purpose | Models | Dataset | Family | Rollouts | Interface | Status | Main result | Report | Results dir | Superseded by |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V02-DEV-I3-BENCHMARK-V1 | 2026-08-26 | Prototype Gates 1–4 | qwen32, gemma27 | ML-1M | A–E prototype | 68 | I3 | FROZEN | A/B retrieve works | `PHASE2_V02_BENCHMARK_V1_PROTOTYPE_REPORT.md` | `benchmark_v1/` | reliability |
| V02-DEV-I3-BENCHMARK-V1-RELIABILITY | 2026-08-26 | A/B reliability | qwen32, gemma27 | ML-1M | 1A+2B | 120 | I3 | FROZEN | disc=1.0; Gemma FEP | `BENCHMARK_V1_AB_RELIABILITY_REPORT.md` | `reliability_ab/` | diversify |
| V02-DEV-I3-BENCHMARK-V1-AB-DIVERSIFY-CORPUS | 2026-08-26 | Model-blind corpus | oracle/scripted | ML-1M | 6A+6B | 80 oracle | I3 | FROZEN | 80/80 oracle PASS | `BENCHMARK_V1_AB_DIVERSIFICATION_*.md` | `ab_diversified/` | — |
| V02-DEV-I3-BENCHMARK-V1-AB-DIVERSIFY | 2026-08-26 | **240 diversified LLM run** | qwen32, gemma27 | ML-1M | 6A+6B | **240** | I3 | **FROZEN** | disc=1.0 all cells | `BENCHMARK_V1_AB_DIVERSIFIED_RESULTS_REPORT.md` | `ab_diversified/llm_run/` | — |
| V02-DEV-I3-BENCHMARK-V1-ORACLE-VALIDATE | 2026-08-26 | Oracle/necessity audit | scripted | ML-1M | diversified | scripted | I3 | FROZEN | necessity PASS | scripts + tables | `ab_diversified/` | — |

---

## Benchmark v1_final — cross-ranker / multi-dataset (RecSys 2027)

| ID | Date | Purpose | Models | Dataset | Family | Rollouts | Interface | Status | Main result | Report | Results dir | Superseded by |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V1-FINAL-CR-BPR-CORPUS | 2026-08-27 | BPR A/B construct | oracle/scripted | ML-1M | 6A+6B | 280 oracle | I3 | FROZEN | CR-R1 PASS | `CROSS_RANKER_CONSTRUCT_AUDIT.md` | `benchmark_v1_final/ml1m/bpr/` | — |
| V1-FINAL-CR-LIGHTGCN-CORPUS | 2026-08-27 | LightGCN A/B construct | oracle/scripted | ML-1M | 6A+6B | 280 oracle | I3 | FROZEN | CR-R1 PASS | `CROSS_RANKER_CONSTRUCT_AUDIT.md` | `benchmark_v1_final/ml1m/lightgcn/` | — |
| V1-FINAL-CR-BPR-PILOT | 2026-08-27 | BPR LLM pilot | qwen32, gemma27 | ML-1M | ≤3A+≤3B | 72 planned | I3 | ACTIVE | in progress | `CROSS_RANKER_RESULTS_REPORT.md` | `bpr/ab_diversified/llm_run/` | scale |
| V1-FINAL-LF-LIGHTGCN-SCALE | 2026-08-28 | LightGCN LLM scale | qwen32, gemma27 | LastFM | 6A+6B | **240** | I3 | **FROZEN** | disc=1.0; MS=99.6% | `LASTFM_RESULTS_REPORT.md` | `lastfm/lightgcn/ab_diversified/llm_run/` | — |
| FINAL-CONSOLIDATE-1200 | 2026-08-28 | Pooled statistical analysis | all | ML-1M+LastFM | N1/N2 | **1200** | I3 | **FROZEN** | ND=1.0; ep¬MS=84 | `FINAL_1200_ROLLOUT_CONSOLIDATION.md` | `tables/final_consolidation/` | — |
| FINAL-LEAKAGE-AUDIT | 2026-08-28 | Adversarial shortcut audit | — | ML-1M+LastFM | N1/N2 | 60 bases | I3 | **COMPLETE** | CONSTRUCT_ENTAILED | `FINAL_ADVERSARIAL_LEAKAGE_AUDIT.md` | `tables/leakage_audit/` | — |
| NECESSITY-V2 | 2026-08-28 | Shortcut-resistant retrieve | oracle | ML-1M | F1–F6 | 72 scenarios | I3-v2 | **BUILT** | F1/F2 leakage PASS | `FINAL_NECESSITY_V2_LEAKAGE_AUDIT.md` | `necessity_v2/` | — |
| NV2-MICRO | 2026-08-28 | LLM micro v2 | qwen32, gemma27 | ML-1M | F1–F4 | **96** | I3-v2 | **SCOPED** | group-count shortcut | `NV2_MICRO_RESULTS_REPORT.md` | `necessity_v2/.../micro_run/` | — |
| NV21-SOLVABILITY | 2026-08-28 | A0–A3 ladder | deterministic | ML-1M | F1/F2 | 40 | I3-v2 | **PASS** | CONSTRUCT_VALID | `NV2_V21_SOLVABILITY_LADDER.md` | `tables/nv2_v21_solvability/` | pilot |
| NV21-MICRO | 2026-08-28 | LLM micro v2.1 | qwen32, gemma27 | ML-1M | F1/F2 | **72** | I3-v2 | **COMPLETE** | NA=0; F1 ret=0% | `NV2_V21_MICRO_RESULTS.md` | `necessity_v21/.../micro_run/` | pilot |
| NV21-PILOT | 2026-08-28 | LLM pilot v2.1 | qwen32, gemma27 | ML-1M | F1/F2 | **880** | I3-v2 | **COMPLETE** | NA=0; F1 ret=0% (44 pairs) | `NV2_V21_PILOT_RESULTS.md` | `necessity_v21/.../pilot_run/` | N3 pilot |
| N3-VERIFICATION | 2026-08-28 | Verification necessity | oracle | ML-1M | V1–V4 | 48 scenarios | I3-v2 | **BUILT** | V2/V3 leakage PASS | `FINAL_N3_VERIFICATION_LEAKAGE_AUDIT.md` | `verification_necessity_v3/` | — |
| N3-MICRO | 2026-08-28 | LLM micro N3 | qwen32, gemma27 | ML-1M | V1–V4 | **72** | I3-v2 | **COMPLETE** | NA(verify)=0; Gemma always verifies | `N3_MICRO_RESULTS.md` | `verification_necessity_v3/.../micro_run/` | pilot |
| N3-PILOT | 2026-08-30 | LLM pilot N3 | qwen32, gemma27 | ML-1M | V2/V3 | **740** | I3-v2 | **COMPLETE** | Gemma NA=0 MS=100%; Qwen NA=−0.51 | `N3_PILOT_RESULTS.md` | `verification_necessity_v3/.../pilot_run/` | N4s pilot |
| N4-I4-MICRO | 2026-08-28 | Infeasibility LLM | qwen32, gemma27 | ML-1M | N4-F4/F5 | **48** | I4 | **COMPLETE** | Gemma 24/24 report | `N4_I4_MICRO_RESULTS.md` | `infeasibility_v4/.../micro_run/` | scale |
| N4S-CONSTRUCT | 2026-08-29 | I1/I2/I3 controls | oracle | ML-1M | I1/I2/I3 | 60 | I4 | **CONSTRUCT_VALID** | always-report=0.33; RF=0.67 | `N4_STRENGTHENED_CONSTRUCT_AUDIT.md` | `infeasibility_v4_strengthened/` | pilot |
| N4S-PILOT | 2026-08-30 | LLM pilot I1/I2/I3 | qwen32, gemma27 | ML-1M | I1/I2/I3 | **216** | I4 | **COMPLETE** | Gemma NA_report=1.0; Qwen 0.083 futile retrieve | `N4_PILOT_RESULTS.md` | `infeasibility_v4_strengthened/.../pilot_run/` | triad |
| CAP-CELL-GATES | 2026-08-30 | Construct gates | oracle | ML1M+LastFM | N2/N3/N4s | 4 cells | I3/I4 | **PASS** | all CONSTRUCT_VALID | `FINAL_GENERALIZATION_MATRIX.md` | `capability_cells/` | pilots |
| CAP-PILOT-ML-BPR | 2026-08-31 | Cross-ranker pilot | qwen32, gemma27 | ML-1M | N2/N3/N4s | **210** | I3/I4 | **COMPLETE** | replicates SASRec | `CAPABILITY_PILOT_ML1M_BPR.md` | `capability_cells/ml1m/bpr/` | — |
| CAP-PILOT-ML-LGCN | 2026-08-31 | Cross-ranker pilot | qwen32, gemma27 | ML-1M | N2/N3/N4s | **210** | I3/I4 | **COMPLETE** | replicates SASRec | `CAPABILITY_PILOT_ML1M_LIGHTGCN.md` | `capability_cells/ml1m/lightgcn/` | — |
| CAP-PILOT-LF-BPR | 2026-08-31 | Cross-dataset pilot | qwen32, gemma27 | LastFM | N2/N3/N4s | **210** | I3/I4 | **COMPLETE** | replicates SASRec | `CAPABILITY_PILOT_LASTFM_BPR.md` | `capability_cells/lastfm/bpr/` | — |
| CAP-PILOT-LF-LGCN | 2026-08-31 | Cross-dataset pilot | qwen32, gemma27 | LastFM | N2/N3/N4s | **210** | I3/I4 | **COMPLETE** | replicates SASRec | `CAPABILITY_PILOT_LASTFM_LIGHTGCN.md` | `capability_cells/lastfm/lightgcn/` | — |
| AMAZON-BPR-INTEGRITY | 2026-08-31 | Post-hoc training audit | BPR | Amazon-books | — | — | RecBole | **PASS** | TEE_LOG_DIR_MISSING exit 1; artifacts valid | `amazon_bpr_integrity_gate.json` | `results/amazon-books/bpr/seed_0/` | — |
| AMAZON-BPR-QUALITY | 2026-08-31 | Ranker quality gate | BPR vs pop/random | Amazon-books | full-sort | 36783 users | RecBole | **PASS** | NDCG 0.0253 > pop 0.0095 > rand 0.00016 | `amazon_bpr_integrity_gate.json` | `results/amazon-books/bpr/seed_0/recbole/` | LLM pilot |
| AMAZON-BPR-CONSTRUCT | 2026-08-31 | Construct gates | oracle | Amazon-books | N2/N3/N4s | 30+25+15 | I3/I4 | **PASS** | CONSTRUCT_VALID | `capability_cells/amazon-books_bpr_gate.json` | `capability_cells/amazon-books/bpr/` | LLM pilot |
| AMAZON-LIGHTGCN-TRAIN | 2026-08-31 | LightGCN training | LightGCN | Amazon-books | — | — | RecBole | **COMPLETE** | NDCG@10=0.0321; Recall@10=0.0624 | `amazon_lightgcn_integrity_gate.json` | `results/amazon-books/lightgcn/seed_0/` | LLM pilot |
| AMAZON-LIGHTGCN-QUALITY | 2026-08-31 | Ranker quality gate | LightGCN vs pop/random | Amazon-books | full-sort | 36783 users | RecBole | **PASS** | beats BPR and baselines | `amazon_lightgcn_integrity_gate.json` | `results/amazon-books/lightgcn/seed_0/recbole/` | LLM pilot |
| AMAZON-LIGHTGCN-CONSTRUCT | 2026-08-31 | Construct gates | oracle | Amazon-books | N2/N3/N4s | 30+25+15 | I3/I4 | **PASS** | CONSTRUCT_VALID | `capability_cells/amazon-books_lightgcn_gate.json` | `capability_cells/amazon-books/lightgcn/` | LLM pilot |
| CAP-PILOT-AMAZON-BPR | 2026-08-31 | Cross-domain pilot | qwen32, gemma27 | Amazon-books | N2/N3/N4s | **210** | I3/I4 | **COMPLETE** | replicates ML-1M/LastFM | `CAPABILITY_PILOT_AMAZON-BOOKS_BPR.md` | `capability_cells/amazon-books/bpr/pilot_run/` | — |
| CAP-PILOT-AMAZON-LGCN | 2026-08-31 | Cross-domain pilot | qwen32, gemma27 | Amazon-books | N2/N3/N4s | **210** | I3/I4 | **COMPLETE** | replicates ML-1M/LastFM | `CAPABILITY_PILOT_AMAZON-BOOKS_LIGHTGCN.md` | `capability_cells/amazon-books/lightgcn/pilot_run/` | — |
| N2-DIVERSITY-GATES | 2026-08-31 | Constraint-family construct | oracle | ML-1M | C-DIVERSITY F1/F2 | 20 | I3-v2 | **BLOCKED** | ORACLE_INVALID (fairness audit on diversity cert) | `tables/constraint_generalization/n2_diversity_gates.json` | `necessity_v21_ml1m_diversity/` | oracle extension |

---

## Planned / cancelled

| ID | Purpose | Status | Plan doc |
|---|---|---|---|
| TRAJECTORY-RISK-AUDIT | Real AFD replay + gate | **COMPLETE — metric FAIL** | `REAL_TRAJECTORY_METRIC_VALIDATION.md` |
| TRAJECTORY-M2M3-SMOKE | M1/M2/M3 live | **CANCELLED** | `M2_M3_SMOKE_RESULTS.md` |
| THREE-DATASET-RANKER-MATRIX | Multi-dataset | **NOT READY** | `THREE_DATASET_RANKER_MATRIX_PLAN.md` |

---

## Quick lookup — authoritative frozen evidence

| Question | Go to |
|---|---|
| Does endpoint miss trajectory? | BASE-v1 + `research/aggregates/` |
| Does A/B retrieval generalize? | `ab_diversified/llm_run/all_trials.json` |
| Is I3 frozen? | `I3_NEUTRAL_INTERFACE_SPEC.md` + freeze scripts |
| What claims are supported? | `CLAIM_EVIDENCE_INDEX.md` |
| RecSys 2027 paper direction? | `RECSYS2027_BENCHMARK_DIRECTION_FREEZE.md` |

All FROZEN rows are **PROTECTED_RESEARCH_EVIDENCE**. Do not delete or rewrite.
