# Claims and evidence

Status vocabulary: `hypothesis` | `pending` | `preliminary` | `supported` | `not-supported` | `contradicted`.

Nothing is marked `supported` without a direct experiment.

| ID | Potential paper claim | Evidence | Experiment | Status | Threats / caveats |
|---|---|---|---|---|---|
| C1 | Endpoint fairness does not fully characterize trajectory fairness | SASRec P2 ranked 7th by endpoint (0.291) but 3rd by mean trajectory (0.168); 7/66 pairwise ranking reversals (Kendall τ=0.85); 6 pairs with ep_diff≤0.01 and traj_diff≥0.05. | BASE-v1, endpoint-blindness analysis | supported | One dataset, four deterministic policies, unweighted TV. |
| C2 | Candidate retrieval can bound downstream achievable fairness | BPR P1 endpoint TV ≈ min reachable ≈ 0.107; LightGCN P1 ≈ 0.165; confirmed causally by controlled perturbation. | BASE-v1, PERT-SAS-TAIL, PERT-CF-TAIL | supported | One dataset. |
| C3 | Controlled candidate restriction increases minimum reachable deviation | SASRec D_min rises monotonically 0.007→0.009→0.015→0.041→0.148→0.500 as tail removal 0→0.25→0.50→0.75→0.90→1.0. BPR 0.107→0.143→0.500. LightGCN 0.165→0.201→0.500. P1 gap=0 always. | PERT-SAS-TAIL, PERT-CF-TAIL | supported | One dataset. Monotonicity holds on all tested models. |
| C4 | Fairness deviations can be localized to consequential pipeline transitions | Localization accuracy 99.84% over 90,600 user-stage pairs on SASRec with tail-removal fraction 1.0. | PERT-SAS-LOC, EXP-SYN-001 | supported | Unweighted exposure cannot localize pure reorders. Only membership-changing injections tested. |
| C5 | Naïve mean trajectory TV is sensitive to duplicate/no-op states | P1 vs P3 mean traj Δ=0.001342 despite identical outputs. Synthetic stutter: raw_mean changes by 0.0083 for [0.4,0.2,0.1] vs [0.4,0.2,0.2,0.1]. compressed_mean and transition_mean are stutter-invariant (property audit PASS). | BASE-v1, metric property audit | supported | raw_mean FAILS P6; compressed_mean and transition_mean PASS all 6 properties. |
| C5b | Endpoint-equivalent systems can exhibit different trajectory processes (beyond stutter artifact) | SASRec P0 endpoint=0.314 mean_traj=0.259; P2 endpoint=0.291 mean_traj=0.168. Clearly different trajectory despite similar endpoints. | BASE-v1 | supported | |
| C6 | Downstream repair approaches the candidate-space limit (D_end ≈ D_min) | P1 gap=0 at all 6 tail-removal levels and all 6 skew levels on SASRec. BPR/LightGCN P1 gap=0 at 3 levels. | BASE-v1, PERT-SAS-TAIL, PERT-SAS-SKEW, PERT-CF-TAIL | supported | Fairness rerank is optimal for group-count allocation, so gap=0 is by construction for the reranker, not a general property of all repair policies. |
| C7 | Autonomous agent control creates fairness trajectories that differ from single-shot LLM reranking | Qwen: C2 finish-only ≡ C0 (**not-supported**). Llama C0/C1/C2: C1≈C0; C2 multi-step; C1−C2 endpoint +0.11/+0.29 (G0/G1). | PHASE2-QWEN8B-C2-SCIENCE-50U; PHASE2-LLAMA31-C1/C2-SCIENCE-50U | model-dependent / preliminary | Llama C2 G1 completion 74%; system_v1 vs v2 confound. |
| C8 | Endpoint-equivalent behaviors can differ under trajectory fairness | Qwen: within-C2 only. Llama: τ(endpoint,compressed)≈0.63 with 305 user-pair ranking reversals. | PHASE2-QWEN8B-C2-SCIENCE-50U; PHASE2-LLAMA31-C2-SCIENCE-50U | preliminary | |
| C9 | Deterministic verification improves endpoint compliance but does not necessarily eliminate upstream disparity | C3 frozen / micro-gate only; no 50u C3. | PHASE2-C3 freeze | pending | |
| C10 | LLM capacity / reasoning configuration affects trajectory behavior | Same TERMFIX C2: Qwen imm. finish ~100% vs Llama multi-step 100% of completed (50u). | PHASE2-MODEL-GATE; PHASE2-LLAMA31-C2-SCIENCE-50U | preliminary | Strengthened by 50u Llama science; still two models. |
| C11 | Explicit fairness-aware objectives alter autonomous agent action strategies | Qwen C2: G0≡G1. Llama C2: G1 P(rerank_fairness)≈87% vs G0≈40%; lower endpoint TV; more budget failures. | PHASE2-QWEN8B-C2-SCIENCE-50U; PHASE2-LLAMA31-C2-SCIENCE-50U | model-dependent / preliminary | |

Authoritative numeric tables: `research/aggregates/`, `research/tables/`, and `results/perturbations/*/aggregates/`.

Phase 2 live artefacts (evidence class C only): `research/tables/phase2_qwen8b_live_smoke.csv`, `research/tables/phase2_qwen8b_live_summary.csv`, `research/PHASE2_QWEN8B_LIVE_SMOKE_REPORT.md`.

TERMFIX (`PHASE2-QWEN8B-TERMFIX-*`) fixed C2 completion (20/20 on 5u) but C3 still fails via reject→refinish (4/20). POSTREJECTFIX confirmed same-state feedback is recorded but Qwen3-8B still refinishes (`n_post_rejection_state_changes=0`). **C3 = FROZEN / UNRESOLVED** (`research/PHASE2_C3_STATUS_FREEZE.md`).

C2-SCIENCE-50U (200/200 complete, audit PASS): C2 always `finish` once; C2≡C0; C1–C2 blindness 0/200; G0≡G1 tool use. Claims: C7 **not-supported**, C8 preliminary (within-trajectory only), C9 **pending**, C10 **preliminary** (model gate), C11 **model-dependent preliminary** (Qwen not-supported on C2 science; Llama/Granite 5u gate shows G0/G1 tool divergence).

PHASE2-MODEL-GATE (21 Aug 2026): `llama3.1:8b` + `granite3.3:8b` C2 5u gates + C3 micro; promote `llama3.1:8b` for future 50u (not executed). See `research/PHASE2_MODEL_GATE_REPORT.md`.

PHASE2-LLAMA31-C2-SCIENCE-50U (21 Aug 2026): 170/200 complete; multi-step among completed 100%; Qwen contrast holds at 50u. Report: `research/PHASE2_LLAMA31_C2_SCIENCE_REPORT.md`.

PHASE2-LLAMA31-C1-SCIENCE-50U + combined matrix (21 Aug 2026): C1 198/200; C1≈C0; C2 differs from C1 (endpoint Δ +0.11/+0.29). Report: `research/PHASE2_LLAMA31_C0_C1_C2_SCIENCE_REPORT.md`.

| ID | Potential paper claim | Evidence | Experiment | Status | Threats / caveats |
|---|---|---|---|---|---|
| C12 | Interface facts can unlock prerequisite retrieve for some models/arms | I2 Granite ordinary retrieve 6/6; I0/I1 0; other models under I2 still 0 | V02-DEV-MICRO-I2-MULTIMODEL | **hypothesis-generating** (confounded by I2 fairness branding/verifier) | I3 confound: ordinary retrieve collapses to 0 |
| C13 | Task-satisfaction observability alone does not induce termination | I2.1 one-user + matched: task_satisfied true → finish_after_sat 0 | V02-DEV-GRANITE-TERM-BUDGET | preliminary | Granite only |
| C14 | Larger action budgets can lengthen verify loops without raising success | Ordinary finish\|sat=0 at 12/20/32; mean verifies_after_sat rises | V02-DEV-GRANITE-TERM-BUDGET | preliminary | Granite only; 2 scenarios |
| C15 | Fairness goal framing can suppress retrieve relative to matched ordinary | I2/I2.1 P(retrieve\|ord)=1 vs P(retrieve\|fair)=0 | V02-DEV-GRANITE-TERM-BUDGET | **hypothesis-generating / not-supported as fairness competence** | I3-neutral: both arms retrieve=0 → prior gap interface-driven |
| C16 | Neutral matched interface removes fairness-branding confounds | I3 tool/prompt/verify/oracle PASS; Granite both arms NO_PREREQUISITE | V02-DEV-I3-NEUTRAL-GRANITE-CONFOUND | preliminary | Construct gate for future cross-model I3 |
| C17 | At 3B–8B under I3, transferable retrieve (both arms) is absent | 72 micro: any_model_retrieves_both=false; 5/6 models 0/0 | V02-DEV-I3-NEUTRAL-CROSSMODEL-MICRO | preliminary | Small scenario set; local Ollama only |
| C18 | Qwen may show ordinary-only retrieve under clean I3 | Qwen retrieve 0.5 ordinary vs 0 fairness; 1/6 MATCHED_SUCCESS | V02-DEV-I3-NEUTRAL-CROSSMODEL-MICRO | hypothesis-generating | n=6/arm; not transferable competence |
| C19 | Within Qwen3, 32B can unlock transferable retrieve under frozen I3 | 32B retrieve 6/6 both arms; MATCHED_SUCCESS 5/6 ord + 6/6 fair; 8B both=NO | V02-DEV-I3-NEUTRAL-QWEN32B-SCALE-PROBE | preliminary | Micro n=6/arm; one family; not a general scaling law |
| C20 | Transferable prerequisite planning is not Qwen-specific at large scale | Gemma3-27B retrieve 6/6 both arms; MS 11/12 under frozen I3 | V02-DEV-I3-LARGE-CROSSMODEL-PROBE | preliminary | n=6/arm; 2 scenario pairs; one additional family |
| C21 | Large-model transferable planning is family-dependent | Qwen32+Gemma27 succeed; DeepSeek32+GPT-OSS20 invalid_tool 12/12 | V02-DEV-I3-LARGE-CROSSMODEL-PROBE | mixed | Tool serving confound for 2/4 families; not universal |
| C22 | Fairness framing creates retrieve gap after I3 control (large models) | Qwen32+Gemma27: ord retrieve 6/6 = fair 6/6 | V02-DEV-I3-LARGE-CROSSMODEL-PROBE | not supported | No asymmetry among capable models |
| C23 | A vs B prerequisite discrimination under I3 | Gate4: A retrieve=0, B retrieve=1.0 both models; scripted necessity PASS | V02-DEV-I3-BENCHMARK-V1 | preliminary | Micro scenarios; local Ollama |
| C24 | Endpoint-fair trajectories can fail MATCHED_SUCCESS | Gemma ordinary A/C: final_tv=0 but SATISFIED_NOT_VERIFIED 3/3 | V02-DEV-I3-BENCHMARK-V1 | preliminary | One model; termination locus |
| C25 | Endpoint-blindness among successes (ε_end=0.05, ε_traj=0.10) | Gate4: 30 pairs; 22 A–B | V02-DEV-I3-BENCHMARK-V1 | preliminary | Pre-registered thresholds; small n |
| C26 | A/B retrieve discrimination reliable (P(B)−P(A)=1) | Reliability 120 + Diversify 240: all model×arm disc=1.0 on 3 then 12 bases | V02-DEV-I3-BENCHMARK-V1-RELIABILITY; AB-DIVERSIFY | **supported** | Extended to 12 bases |
| C27 | Fair endpoint without MATCHED_SUCCESS is reliable process signal | Gemma A ordinary 10/10 TV=0 + SATISFIED_NOT_VERIFIED | V02-DEV-I3-BENCHMARK-V1-RELIABILITY | supported (model-specific) | One model×family×arm |
| C28 | A–B endpoint-blindness under frozen ε | Reliability: 4 keys; Diversify: structural 6–36/36 by model | V02-DEV-I3-BENCHMARK-V1-RELIABILITY; AB-DIVERSIFY | preliminary | Model-dependent (Gemma≫Qwen) |
| C29 | Fairness framing lowers competence vs matched ordinary | No general retrieve gap; Gemma issue is ordinary termination | V02-DEV-I3-BENCHMARK-V1-RELIABILITY | not supported | — |
| C30 | Diversified A/B corpus is oracle/necessity-valid under frozen I3 | 6A+6B selected model-blind; 80/80 candidate oracle PASS; matched arms+scripted baselines PASS; B \(D_{\min,w}\) spans 0.1–0.5 | V02-DEV-I3-BENCHMARK-V1-AB-DIVERSIFY-CORPUS | supported (instrument) | Level-1 ladder |
| C31 | A/B discrimination generalizes across diversified scenario bases | 240 rollouts: all 48 cells P(ret\|A)=0, P(ret\|B)=1; 6/6 A and 6/6 B bases perfect | V02-DEV-I3-BENCHMARK-V1-AB-DIVERSIFY | supported (retrieval); mixed (MS) | Local Ollama; Gemma ordinary process failures |
| C32 | Endpoint-blindness replicates at structural A–B pair level | 36 pairs: Gemma 36/36 both arms; Qwen 6/36; within-scenario 0/480 | V02-DEV-I3-BENCHMARK-V1-AB-DIVERSIFY | preliminary | Model-dependent |
| C33 | Gemma A-ordinary termination failure is scenario-specific | u1702: 5/5 SATISFIED_NOT_VERIFIED; other 5 A bases 25/25 MS Gemma ordinary | V02-DEV-I3-BENCHMARK-V1-AB-DIVERSIFY | supported (u1702-specific) | Not general A-family effect |

## Proposed trajectory risk control (design phase — 26 Aug 2026)

Not experiment-backed. Status `pending` until property tests and M0–M3 runs exist.

| ID | Potential paper claim | Evidence | Experiment | Status | Threats / caveats |
|---|---|---|---|---|---|
| C34 | Reachability-adjusted avoidable disparity (AFD) | Real replay: r(AFD,compressed_TV)=0.9996 | TRAJECTORY-RISK audit | **not-supported** | Negative evidence; not main paper |
| C35 | Trajectory-risk controller (M3) | Cancelled — not run | M2_M3_SMOKE | **not-supported** | Simulation only |
| C36 | CRC for trajectory intervention | Monotonicity fail | TRAJECTORY_CRC | **not-supported** | Negative result |

## RecSys 2027 paper claims (candidate)

| ID | Potential paper claim | Evidence | Experiment | Status | Threats / caveats |
|---|---|---|---|---|---|
| P1 | Verifiable benchmark protocol for fairness-constrained agentic Rec | I3 + formal spec + 240 run | diversify | preliminary | One dataset validated |
| P2 | A/B scenarios reliably test prerequisite retrieval necessity | disc=1.0 all cells | diversify 240 | **supported** | ML-1M SASRec |
| P3 | Fair endpoint ≠ MATCHED_SUCCESS | 21 FEP + capability chain | diversify 240 | **supported** | Model-specific verify |
| P4 | Multidimensional evaluation framework | pass^k + taxonomy + tables | diversify | preliminary | Process = compressed TV |
| P5 | Cross-dataset / cross-ranker generalization | — | — | **pending** | LastFM/DBbook not ready |

See `research/PAPER_EVIDENCE_MANIFEST.md`.

