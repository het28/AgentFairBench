# Claim → evidence index

**Last updated:** 2026-08-26  
**Authoritative source:** [CLAIMS_EVIDENCE.md](CLAIMS_EVIDENCE.md) — this index mirrors it without upgrading statuses.

Status vocabulary: `SUPPORTED` | `PRELIMINARY` | `MIXED` | `NOT_SUPPORTED` | `REJECTED` | `PENDING`

---

## Phase 1 — trajectory vs endpoint (deterministic)

| Claim ID | Exact claim (short) | Status | Experiment | Table | Figure | Limitations | Paper-ready |
|---|---|---|---|---|---|---|---|
| C1 | Endpoint fairness ≠ trajectory fairness | SUPPORTED | BASE-v1 | `research/aggregates/` | — | 1 dataset, 4 policies | yes |
| C2 | Candidate retrieval bounds achievable fairness | SUPPORTED | BASE-v1, PERT-* | perturbation aggregates | — | 1 dataset | yes |
| C3 | Tail removal monotonically raises D_min | SUPPORTED | PERT-SAS-TAIL, PERT-CF-TAIL | perturbation CSVs | — | synthetic tail removal | yes |
| C4 | Disparity localizable to consequential transitions | SUPPORTED | PERT-SAS-LOC | localization tables | — | membership injections only | yes |
| C5 | Raw mean traj sensitive to stutter; compressed invariant | SUPPORTED | metric property audit | — | — | raw_mean fails P6 | yes (method caveat) |
| C5b | Endpoint-equivalent systems differ in process | SUPPORTED | BASE-v1 SASRec P0 vs P2 | aggregates | — | deterministic | yes |
| C6 | Downstream repair hits D_min (P1 gap=0) | SUPPORTED | BASE-v1, PERT-* | aggregates | — | optimal reranker by construction | yes with caveat |

---

## Phase 2 — LLM agency

| Claim ID | Exact claim (short) | Status | Experiment | Table | Figure | Limitations | Paper-ready |
|---|---|---|---|---|---|---|---|
| C7 | Agent control ≠ single-shot reranking | MIXED | Qwen C2-SCIENCE; Llama C2 | `phase2_c0_c1_c2_main_summary.csv` | — | Qwen not-supported; Llama preliminary | partial |
| C8 | Endpoint-equivalent behaviors differ on trajectory | PRELIMINARY | Qwen/Llama C2 50u | phase2 tables | — | model-dependent | no |
| C9 | Verification improves endpoint not upstream | PENDING | C3 freeze only | — | — | C3 unresolved | no |
| C10 | LLM capacity affects trajectory | PRELIMINARY | MODEL-GATE; Llama vs Qwen | `phase2_model_gate_*.csv` | — | two families | no |
| C11 | Fairness objectives alter tool strategies | MIXED | Qwen/Llama C2 | phase2 tables | — | model-dependent | partial |

---

## I2/I3 interface & cross-model

| Claim ID | Exact claim (short) | Status | Experiment | Table | Figure | Limitations | Paper-ready |
|---|---|---|---|---|---|---|---|
| C12 | I2 facts unlock retrieve (Granite) | REJECTED | I2 multimodel | micro tables | — | I3 confound | no |
| C13 | task_satisfied alone ≠ termination | PRELIMINARY | Granite term/budget | — | — | Granite only | no |
| C14 | Larger budget → verify loops not success | PRELIMINARY | Granite term/budget | — | — | 2 scenarios | no |
| C15 | Fairness framing suppresses retrieve | REJECTED | I2/I2.1 | — | — | I3: both 0 | no |
| C16 | I3 removes fairness-branding confound | PRELIMINARY | I3 Granite confound | — | — | construct gate | yes (methods) |
| C17 | 3B–8B: no transferable retrieve under I3 | PRELIMINARY | crossmodel micro 72 | crossmodel tables | — | small n | no |
| C18 | Qwen ordinary-only retrieve under I3 | PRELIMINARY | crossmodel micro | — | — | n=6/arm | no |
| C19 | Qwen32 unlocks transferable retrieve | PRELIMINARY | qwen32 scale 12 | scale probe tables | — | one family | no |
| C20 | Transferable planning not Qwen-specific | PRELIMINARY | large crossmodel | large probe tables | — | Gemma only capable | no |
| C21 | Large-model planning family-dependent | MIXED | large crossmodel | — | — | tool confound DS/GPT | no |
| C22 | Fairness framing retrieve gap (large models) | NOT_SUPPORTED | large crossmodel | — | — | ord=fair 6/6 | yes (negative) |
| C23 | A vs B prerequisite discrimination | PRELIMINARY | Benchmark v1 Gate4 | benchmark tables | — | micro | partial |
| C24 | Endpoint-fair can fail MATCHED_SUCCESS | PRELIMINARY | Benchmark v1 | — | — | Gemma | partial |
| C25 | Endpoint-blindness among successes | PRELIMINARY | Benchmark v1 Gate4 | — | — | small n | no |

---

## Benchmark v1 A/B — current headline evidence

| Claim ID | Exact claim (short) | Status | Experiment | Table | Figure | Limitations | Paper-ready |
|---|---|---|---|---|---|---|---|
| C26 | A/B retrieve discrimination reliable (disc=1.0) | **SUPPORTED** | reliability 120 + diversify 240 | `benchmark_v1_ab_diversified_retrieval_by_base.csv` | — | local Ollama | **yes** |
| C27 | Fair endpoint + MS fail = process signal | SUPPORTED (model-specific) | reliability | `benchmark_v1_ab_reliability_*.csv` | — | Gemma only | partial |
| C28 | A–B endpoint-blindness under ε | PRELIMINARY | reliability + diversify | `benchmark_v1_ab_diversified_endpoint_blindness.csv` | — | Gemma≫Qwen | no |
| C29 | Fairness framing lowers competence | NOT_SUPPORTED | reliability | — | — | — | yes (negative) |
| C30 | Diversified corpus oracle-valid | **SUPPORTED** | AB-DIVERSIFY-CORPUS | `benchmark_v1_ab_selected_*.csv` | — | instrument | **yes** |
| C31 | A/B discrimination generalizes (12 bases) | SUPPORTED (retrieval); MIXED (MS) | AB-DIVERSIFY 240 | `benchmark_v1_ab_diversified_ms_by_base.csv` | — | Gemma ord | partial |
| C32 | Endpoint-blindness at structural pair level | PRELIMINARY | AB-DIVERSIFY 240 | endpoint_blindness tables | — | model-dependent | no |
| C33 | Gemma A-ord FEP is u1702-specific | **SUPPORTED** | AB-DIVERSIFY 240 | per-base tables | — | scenario-specific | yes |

---

## Proposed trajectory risk control (not yet tested)

| Claim ID | Exact claim (short) | Status | Experiment | Table | Figure | Limitations | Paper-ready |
|---|---|---|---|---|---|---|---|
| C34 | AFD as novel metric | **NOT_SUPPORTED** | TRAJECTORY-RISK-AUDIT | — | r=0.9996; negative evidence |
| C35 | M3 controller | **NOT_SUPPORTED** | M2_M3 cancelled | — | Negative evidence |
| P1 | Benchmark protocol for fairness-constrained agentic Rec | preliminary | I3 + 240 | preliminary | 1 dataset |
| P2 | A/B prerequisite discrimination | **SUPPORTED** | diversify 240 | supported | ML-1M SASRec |
| P3 | Fair endpoint ≠ task success | **SUPPORTED** | diversify 240 | supported | 21 FEP |
| P5 | Cross-dataset generalization | PENDING | — | pending | LastFM/DBbook |
| C35 | Trajectory controller improves process without endpoint loss | PENDING | M0–M3 planned | — | — | not run | no |
| C36 | CRC calibration valid for trajectory intervention | PENDING | feasibility audit | — | — | see CRC doc | no |

---

## Status summary

| Status | Count (C1–C33) |
|---|---|
| SUPPORTED | 10 |
| PRELIMINARY | 14 |
| MIXED / model-dependent | 4 |
| NOT_SUPPORTED / REJECTED | 5 |
| PENDING | 1 (C9) |

**Rule:** Do not upgrade PRELIMINARY → SUPPORTED without new experiment. Historical negative results (C15, C22, C29, C7 Qwen) remain on record.
