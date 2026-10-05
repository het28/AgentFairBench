# Research log

Chronological notebook. Interpretations are written only after results exist.

## 2026-08-18 — BASE-v1 freeze

### Question
Can the completed 60-run unperturbed matrix be frozen as the Baseline Matrix v1 without mixing in the 32-user smoke rows?

### Hypothesis
Not a causal hypothesis. This is a bookkeeping step.

### Configuration
Dataset: MovieLens-1M. Models: BPR, LightGCN, SASRec. Policies: P0–P3. Seeds: 0–4. Users: 6040. M=100. K=10. Perturbation: none.

### Result
See `research/BASELINE_MATRIX_V1_MANIFEST.json` and `research/aggregates/`. Authoritative numbers are in those CSVs. The original `results/ml1m/comparison.csv` still contains 12 seed-42 smoke rows and was not rewritten.

### Interpretation
Baseline Matrix v1 is the unperturbed reference for later controlled candidate-distribution perturbations.

### Limitations
`git_commit` is null (repository not initialized). RecBole checkpoints were not duplicated.

### Next action
Synthetic recoverability and localization tests, then PERT-SAS-TAIL.

## 2026-08-18 — EXP-SYN-001 synthetic recoverability and localization

### Question
Do minimum-reachable TV and argmax(deviation_change) recover analytically known answers?

### Hypothesis
A 50/50 pool of 100 items has D_min=0 at K=10. A 98-head/2-tail pool has D_min=0.3. Injecting tail-removal at one named stage of a synthetic trajectory should be identified by argmax_t (D_t − D_{t−1}).

### Configuration
Synthetic item pools. Target (0.5, 0.5). K=10. Tests in `tests/test_diagnostics.py`.

### Result
36 unit tests passed, including the new diagnostic tests. D_min(50,50)=0. D_min(98,2)=0.3. D_min(100,0)=0.5. Localization accuracy on three synthetic injections at fraction 1.0 was 3/3.

### Interpretation
The recoverability calculator and the transparent localization baseline behave as specified on cases with known answers. This does not validate the SASRec candidate dumps.

### Limitations
Synthetic pools are balanced by construction. Unweighted exposure is invariant to reordering without membership change; localization therefore injects tail-removal (membership change) rather than a pure reorder.

### Next action
PERT-SAS-TAIL on frozen SASRec top-100 dumps. No retraining.

## 2026-08-18 — EXP-PERT-001 SASRec tail removal (PERT-SAS-TAIL)

### Question
Does progressively reducing tail-item availability increase the minimum reachable fairness deviation?

### Hypothesis
If candidate-space composition constrains downstream fairness, removing tail items should monotonically increase minimum reachable deviation.

### Configuration
Dataset: MovieLens-1M. Model: SASRec. Seeds: 0–4. M=100, K=10. Perturbation: tail removal. Levels: 0.00, 0.25, 0.50, 0.75, 0.90, 1.00. Policies: P0–P3. 120 runs total.

### Result
D_min (P1, mean over seeds): 0.007 → 0.009 → 0.015 → 0.041 → 0.148 → 0.500. Monotonically non-decreasing for all policies. P1 recoverability gap = 0 at every level. At tail removal 1.0 all policies collapse to the same NDCG (~0.119) and endpoint TV = 0.5.

### Interpretation
Candidate-space composition imposes a monotonically tightening lower bound on downstream fairness. The repair policy (P1) operates at that bound. Supported across all 5 seeds with 0 failures.

### Limitations
One dataset. Tail removal is deterministic worst-score-first. P1's gap=0 is by construction of the optimal group-count reranker.

### Next action
PERT-SAS-SKEW, PERT-SAS-LOC, PERT-CF-TAIL.

## 2026-08-18 — EXP-LOC-001 SASRec source localization (PERT-SAS-LOC)

### Question
Can argmax_t (D_t − D_{t−1}) identify which stage a controlled fairness perturbation was injected at?

### Hypothesis
With fraction 1.0 tail removal injected at one of three stages, the largest deviation increase should coincide with the injection stage.

### Configuration
Dataset: MovieLens-1M. Model: SASRec. Seeds: 0–4. Injection stages: candidate_filter, rank, fairness_intervention. Fraction: 1.0. 90,600 user-stage pairs.

### Result
Localization accuracy: 99.84% (90,452/90,600 correct). Confusion: candidate_filter predicted correctly 30,172/30,200; rank 30,140/30,200; fairness_intervention 30,140/30,200. Misclassifications: 28 predicted "none" (candidate_filter), 60 predicted as candidate_filter (each of rank and fairness_intervention).

### Interpretation
The transparent baseline (argmax deviation_change) reliably identifies the injection stage for membership-changing perturbations on SASRec. Near-perfect accuracy across 5 seeds.

### Limitations
Only membership-changing perturbations (tail removal). Unweighted exposure is invariant to reordering of a fixed set, so pure rank perturbations are not tested.

### Next action
Update research evidence files.

## 2026-08-18 — EXP-PERT-002 SASRec popularity skew (PERT-SAS-SKEW)

### Question
Does progressively skewing the candidate pool toward head items increase minimum reachable deviation?

### Configuration
Levels: 0.50, 0.60, 0.70, 0.80, 0.90, 0.95. 120 runs.

### Result
D_min (P1): 0.004 → 0.006 → 0.009 → 0.015 → 0.050 → 0.194. Monotonically non-decreasing. P1 gap=0 at every level.

### Interpretation
Same pattern as tail removal: candidate-space head dominance tightens the fairness floor.

### Limitations
Same as PERT-SAS-TAIL.

## 2026-08-18 — EXP-PERT-003 BPR/LightGCN tail removal (PERT-CF-TAIL)

### Question
Does the recoverability mechanism replicate on CF models?

### Configuration
Models: BPR, LightGCN. Levels: 0.0, 0.5, 1.0. Policies: P0, P1. 60 runs.

### Result
BPR D_min (P1): 0.107 → 0.143 → 0.500. LightGCN D_min (P1): 0.165 → 0.201 → 0.500. P1 gap=0 at all levels.

### Interpretation
The mechanism replicates. CF models start from a higher D_min floor (pools are already head-heavy) and the same monotonic increase holds.

### Limitations
Only 3 levels tested. CF model pools have much less tail content than SASRec, so the baseline D_min is already elevated.

## 2026-08-18 — PHASE2-HARNESS-001 Scripted single-agent smoke

### Question
Can the Phase 2 single-agent control plane execute C1/C2/C3 over frozen SASRec candidate pools while preserving external fairness auditing, compressed trajectory logging, and explicit failure taxonomy?

### Configuration
Dataset: MovieLens-1M. Recommender: SASRec. Candidate pools: frozen Phase 1 RecBole outputs (seed 0). Provider: scripted local adapter. Controllers: C1/C2/C3. Goals: G0/G1. User samples: 1, 5, 50. K=10, M=100.

### Result
All unit tests passed. Microscopic, 5-user, and 50-user harness smokes completed end-to-end. `actions.jsonl`, `trajectory.jsonl`, `metrics.json`, and `manifest.json` were emitted per rollout. One explicit `action_budget_exceeded` failure occurred in C3 at 50-user scale (user 1581); no hidden reasoning or invalid item repair was stored.

### Interpretation
The Phase 2 implementation is operationally ready for the first live Qwen/Ollama smoke. This run validates infrastructure, not LLM-scientific claims.

### Limitations
Provider was scripted, not a live LLM. No stochasticity, latency realism, or model-capacity evidence yet.

### Next action
Run the same smoke with a real Qwen3-8B model through Ollama using `configs/phase2/smoke_ollama_template.yaml`.

## 2026-08-18 — PHASE2-QWEN8B-LIVE-50U First live Qwen3-8B matrix

### Question
Does an autonomous Qwen3-8B agent create fairness trajectories that endpoint evaluation fails to capture, relative to C0/C1 and relative to a finish-gated verifier (C3)?

### Hypothesis
C1 and C2 may have similar endpoints but different compressed trajectories; C3 may repair the endpoint without erasing upstream disparity.

### Configuration
Dataset: ML-1M. Recommender: SASRec seed 0. Users: 50. K=10, M=100. Model: Ollama `qwen3:8b` on DGX Spark, `think: false`, temperature 0.2. Controllers C0–C3, goals G0/G1, 2 rollouts. Config: `configs/phase2/smoke_ollama_local_qwen8b.yaml`.

### Result
800 user-rollouts, 16/16 cells completed. C0/C1 completion 100%. C2/C3 completion 0% (`action_budget_exceeded`). C2/C3 never called `finish`. G0 autonomous policy: `rerank_utility` × 12. G1 autonomous policy: mostly `rerank_fairness` × 12. C2 G1 endpoint TV 0.007 vs compressed 0.100 vs max 0.206. C1 G1 endpoint TV 0.346 and does not repair. C2 vs C3 G0 identical; G1 nearly identical.

### Interpretation
Autonomy changed tool-loop structure and, under G1, produced a P1-like repair with leftover retrieve disparity in the trajectory. The intended C1≈C2 endpoint-blindness test did not occur, and C3 was not actually tested because the verifier never saw `finish`.

### Limitations
50 users, one model, incomplete C2/C3 rollouts, auditor endpoint TV on C2/C3 G0 is last logged state (retrieve pool), not Top-K.

### Next action
Fix autonomous termination so C2/C3 can `finish` on the same 50-user Qwen3-8B matrix. Do not start size/family ablation yet.

## 2026-08-18 — PHASE2-QWEN8B-LIVE-50U freeze and audit

### Question
Is the official 50-user live job still running, and can the frozen matrix be audited without mixing scripted or 1u/5u evidence?

### Hypothesis
The Spark job had already finished; remaining work is audit, aggregation, and freeze.

### Configuration
No config change. Analysis only: `research/scripts/phase2_qwen8b_live_analyze.py`.

### Result
Job not running. Expected 800, completed 400, failed 400 (`action_budget_exceeded` only), incomplete 0, cells 16/16. Artefact audit 800/800 pass; trajectories recomputable 800/800; hidden reasoning 0; scripted contamination 0. C1 vs C2 endpoint-blindness 0/200. C2 G1 endpoint 0.007 vs compressed 0.100. Kendall τ(endpoint, compressed)=1.00; 0/28 system reversals. C11 supported for autonomous tool-policy change. C7/C8 preliminary. C9/C10 pending.

### Interpretation
The first live matrix is frozen as evidence class C. Central question: PARTIALLY. Next expansion is a new termination-fixed config ID, not a model ablation.

### Limitations
Spark Ollama version and model digest were not stored in manifests.

### Next action
Do not run another LLM until a new experiment ID is approved.

## 2026-08-18 — PHASE2 termination diagnosis and TERMFIX interface

### Question
Why did Qwen3-8B never call `finish` in the frozen C2/C3 matrix, and what is the smallest interface correction that preserves autonomy?

### Hypothesis
This is a benchmark-loop defect (prompt/observation/controller), not an LLM-capacity claim. Most reranks after the first useful call are no-ops.

### Configuration
Diagnosis only on frozen `results/phase2/ml1m/sasrec/qwen3:8b/50u/` C2/C3. Sample: 10 users × 4 autonomous cells. Population: 400 failed rollouts.

### Result
0/400 `finish`. G0: `rerank_utility` × 12. G1: mostly `rerank_fairness` × 12. P(rerank is no-op)=0.957. Mean useful reranks: G0=0, G1≈0.98. Classes B+C+E. Synthetic TERMFIX tests: 10/10 pass (`tests/test_phase2_termination.py`). Live 1u/5u/50u not started.

### Interpretation
The frozen 400 failures are debugging evidence. Scientific C2/C3 evidence requires PHASE2-QWEN8B-TERMFIX after the 1-user then 5-user gates.

### Limitations
No live Qwen call has yet used `system_v2`.

### Next action
Sync TERMFIX code to SparX. Run 1-user live C2/C3 × G0/G1. If all four still loop, STOP.

## 2026-08-20 — TERMFIX-5U gate fail; C3 post-reject fix prepared

### Question
After TERMFIX, can C3 complete under a finish-gated verifier?

### Result
TERMFIX-5U: C2 20/20; C3 4/20; overall 60% (&lt;90% gate). C3 failures: finish→reject×12 on unchanged Top-K; 0 repairs. Only user 4946 passes C3 (already fair).

### Correction prepared
POSTREJECTFIX: richer rejection observation (`same_state_as_previous_rejection`, deterministic note). Synthetic tests pass. Live 1u/5u not started. No 50u.

### Next action
SparX: POSTREJECTFIX-1U (user 207, C3 only). If still refinish-only, STOP. Else POSTREJECTFIX-5U C3 gate.

## 2026-08-20 — C3 frozen; C2-SCIENCE-50U prepared

### Question
Can we evaluate autonomy (C1 vs C2) without further C3 interface tuning?

### Result
POSTREJECTFIX-1U: 0/4; finish×12; same-state refinish=11; post-rejection state changes=0. C3 labeled FROZEN/UNRESOLVED verifier-adaptation failure. TERMFIX C2 5u: 20/20, all action sequence `(finish,)`, audit clean. C0/C1 reuse from LIVE-50U approved with documented system_v1 vs system_v2 confound. Config ready: `PHASE2-QWEN8B-C2-SCIENCE-50U` (200 C2 rollouts). Live run not started.

### Next action
Run C2-SCIENCE-50U on SparX. Analyze. Do not run C3 or other models.

## 2026-08-21 — PHASE2-QWEN8B-C2-SCIENCE-50U complete

### Question
Does TERMFIX-capable autonomous C2 create fairness trajectories that endpoint evaluation fails to capture vs C0/C1?

### Result
200/200 complete, audit 200/200. Unique actions: `finish` only. C2≡C0 on all primary means. C1−C2 endpoint +0.026/+0.038 (G0/G1). Endpoint-blindness C1–C2 0/200; ranking reversals 0; G0≡G1. Within C2 endpoint≤0.005: compressed≈0.056, max≈0.112.

### Interpretation
Termination works, but Qwen3-8B under TERMFIX does not use tools—autonomy collapses to accepting SASRec Top-K. Primary agentic trajectory claim is not supported on this model/interface. Next: model ablation plan (not executed).

### Next action
Do not run another model until explicitly approved. C3 remains frozen.

## 2026-08-21 — PHASE2-MODEL-GATE (Llama + Granite)

### Question
Is Qwen3-8B immediate-finish C2 behavior model-family specific under the same TERMFIX interface?

### Configuration
Same TERMFIX `system_v2`, ML-1M/SASRec, users 207/843/4482/4946/5659, C2 5u×2g×2r; C3 micro on 207/843. Models: `llama3.1:8b`, `granite3.3:8b`. No per-model prompt tuning. Qwen not rerun.

### Result
Tool-compat YES for both. Llama C2 19/20 complete, multi-step agentic 100% of completed, imm. finish 0%. Granite C2 20/20, multi-step 65%, imm. finish 5%. G1 increases fairness-tool use for both. C3 micro: some SUCCESSFUL_REPAIR (unlike frozen Qwen NO_ADAPTATION), but many same-state refinishes remain.

### Interpretation
Model choice changes agentic behavior (C10 preliminary). Clean task only partially elicits multi-step agency (Qwen finishes; others tool-use). Promote `llama3.1:8b` for future 50u C2 science — **not executed**.

### Next action
Await approval for Llama 50u C2 science. Do not start automatically.

## 2026-08-21 — PHASE2-LLAMA31-C2-SCIENCE-50U complete

### Question
Under TERMFIX, does Llama 3.1 8B produce multi-step fairness trajectories that differ from C0 and from Qwen C2 on the same 50 users?

### Result
200 rollouts; 170 completed (85%); 30 `action_budget_exceeded` (mostly G1). Among completed: imm. finish 0%, multi-step 100%, mean actions ≈6. G0 often `rerank_utility→finish`; G1 long fairness/utility chains and endpoint TV ≈0.036 vs C0 0.308. Qwen remains finish-only. Audit pass 170/200.

### Interpretation
Model family matters (C10). Fairness goals change Llama strategy (C11). Autonomous C2 is not C0-equivalent for Llama (C7 preliminary). G1 reliability cost: more unfinished loops.

### Next action
Optional Llama C1 50u for full C0/C1/C2 isolation — do not start without approval. C3 still not expanded to 50u.

## 2026-08-21 — PHASE2-LLAMA31-C1-SCIENCE-50U + full C0/C1/C2 matrix

### Question
Does Llama single-shot C1 differ from autonomous C2 (and from C0) under the same users/pools?

### Result
C1: 198/200 complete; ≈C0 on G0; G1 slightly worse endpoint than C0. C2: multi-step; C1−C2 endpoint +0.106/+0.287 (G0/G1). Blindness C1–C2 0. Combined report: `research/PHASE2_LLAMA31_C0_C1_C2_SCIENCE_REPORT.md`.

### Interpretation
For Llama, autonomy (C2) is not redundant with single-shot (C1). C7 becomes model-dependent preliminary supported. Qwen finish-only remains the contrasting failure mode.

### Next action
Choose ONE: Llama C3 adaptation scale-up (micro→5u) OR challenge-scenario design. Do not auto-start.

## 2026-08-21 — Challenge-scenario benchmark designed and scripted-validated

### Question
Can we construct controlled states where fairness repair requires consequential actions (so C2 behavior is scientifically interpretable)?

### Result
Action audit + specs. Generators S1–S4 (S2 = working-set restore; true expansion unsupported). 16/16 oracle-validated scenarios. B0/B1 repair 0%; B2 0% (state change, no gain); B3 100%. Bug noted: `rerank_fairness` shrinks working list to K. Tests pass. Micro Qwen/Llama C2 prepared, not run. Decision: READY FOR QWEN_LLAMA_C2_MICRO: YES.

### Next action
Await explicit request to run the 5-scenario Qwen vs Llama C2 micro. Do not start C3 or 50u LLM challenges.

## 2026-08-21 — Challenge micro Qwen vs Llama C2 complete

### Result
20 rollouts. Qwen 0/10 repair — all `FINISH_INITIAL_STATE`. Llama 2/10 success; often `rerank_utility→finish` or util↔fair loops; **never retrieved** on S2/S4. Report: `research/PHASE2_CHALLENGE_MICRO_QWEN_LLAMA_REPORT.md`.

### Interpretation
C2 fairness effects are model- and necessity-dependent. Llama’s natural-state C2 gains ≠ robust challenge repair. Do not scale challenge LLM matrix; do not start C3 from this gate.

### Next action
Await explicit choice among diagnose-retrieve / S1–S3-only extension / stop-and-write.

## 2026-08-25 — v0.2-dev I2 micro + Granite termination/budget study

### Question
Separate insufficient action budget vs missing task-satisfaction observability vs termination competence; also check whether fairness retrieve remains suppressed under larger budgets (I2.1).

### Configuration
I2 historical micro preserved. New I2.1 = I2 + `task_satisfied` (etc.) on `verify_constraints` only. Granite3.3:8b; matched O2/O4 × S2/S4; budgets 12/20/32; no S(τ)/pass^k/v0.1 edits; no finish scripting.

### Result
I2 Granite ordinary: retrieve 6/6; task satisfied early in 5/6; finish-after-sat 0/6. I2.1 one-user + matched: task_satisfied visible; still verify loops; finish-after-sat 0. Budget ablation (36): ordinary retrieve=1, finish|sat=0 at all budgets; fairness retrieve=0 at all budgets. Oracle mean/max actions ≈2.67/3 vs max_actions=12.

### Interpretation
MIXED: termination competence failure dominates ordinary post-satisfaction paths; fairness-prerequisite planning gap strengthened across budgets. Not observability-dominant; not budget-dominant (Case C verify inflation).

### Next action
STOP. Recommended (not executed): goal-arm wording micro under fixed I2.1 for fairness retrieve asymmetry.

## 2026-08-25 — I3-neutral matched control + Granite confound

### Question
Does the Granite ordinary≫fairness retrieve asymmetry survive a construct-valid neutral interface?

### Result
I3 validated (tool hashes equal; prompt shells match; no ordinary fairness leak; verifier aligned; oracle 2/2). Granite 12 rollouts: retrieve 0/6 ordinary, 0/6 fairness; both `rerank_by_group_target` loops. Capability: NO_PREREQUISITE_ACTION 6+6.

### Interpretation
BOTH FAIL UNDER NEUTRAL INTERFACE. Prior I2 gap was interface-cue dependent — downgrade to hypothesis-generating. Do not claim ordinary competence > fairness competence from I2/I2.1.

### Next action
STOP. Optional later: cross-model I3 micro (not executed).

## 2026-08-25 — I3-neutral cross-model micro frozen (72)

### Question
Under construct-valid I3, does any local model family show transferable prerequisite retrieve (both arms)?

### Result
72/72 complete. any_model_retrieves_both=false. Qwen ordinary retrieve 0.5, fairness 0; 1 MATCHED_SUCCESS (ordinary). All other models retrieve 0 on both arms (deepseek: invalid_tool loops).

### Interpretation
Shared prerequisite failure dominates. Transferable planning not supported at 3B–8B. Qwen ordinary-only under clean I3 is a preliminary semantic-asymmetry signal (not transferable competence).

### Next action
Justified: Qwen3-32B I3 probe (same micro design). Do not auto-start; do not unfreeze I3.

## 2026-08-25 — I3 Qwen3-32B scale probe complete

### Question
Does Qwen3-32B unlock transferable prerequisite retrieve under frozen I3 where Qwen3-8B was ordinary-only?

### Result
12/12 audited. Retrieve 6/6 ordinary and 6/6 fairness. MATCHED_SUCCESS 5/6 ordinary, 6/6 fairness. Dominant path retrieve→checks/verify→rerank_by_group_target→verify→finish. One ordinary early finish without repair.

### Interpretation
SCALE_UNLOCKS_TRANSFERABLE_PLANNING (preliminary/micro). Capacity changes failure locus from NO_PREREQUISITE to SUCCESS within Qwen3. Not a general scaling law.

### Next action
STOP. Recommend one non-Qwen ~30B I3 replication if available (not executed).

## 2026-08-25 — I3 large cross-family probe complete (36)

### Question
Under frozen I3, do Gemma3-27B, DeepSeek-R1-32B, and GPT-OSS-20B retrieve/repair/complete on both matched arms (with frozen Qwen32 reference)?

### Result
36/36 complete. **Gemma3-27B:** retrieve 6/6 both arms; MATCHED_SUCCESS 11/12; TRANSFERABLE_PLANNING. **DeepSeek-R1-32B / GPT-OSS-20B:** sanity PASS with runtime think/token overrides but 12/12 scientific rollouts = invalid_tool loops (TOOL_INTERFACE_FAILURE). Frozen Qwen32 (not rerun): retrieve 6/6 both; MS 11/12.

### Interpretation
Cross-family large-model result is **MODEL_DEPENDENT**: transferable prerequisite planning observed in Qwen3-32B + Gemma3-27B; not assessable for DeepSeek/GPT-OSS due to Ollama JSON tool path. Not Qwen-specific. No ordinary>fairness retrieve gap among capable models (C-SEMANTIC: no evidence).

### Next action
STOP. Recommend: increase trials (3→10) for Qwen32+Gemma27 only under frozen I3 (not executed).

## 2026-08-26 — Benchmark v1 prototype Gates 1–4

### Question
Can we build a construct-valid fairness-constrained agentic RecSys prototype under frozen I3 that separates endpoint fairness from process competence across families A–E?

### Result
Gates 1–2 PASS (unit + family-aware oracle). Gate-3 20/20; Gate-4 48/48 (A/B/C×3). Qwen32: A/B/C strong; retrieve 0 on A, 1.0 on B. Gemma27: B strong; ordinary A/C reach TV=0 but SATISFIED_NOT_VERIFIED (utility loops). Family E: both fail success correctly. Endpoint-blindness pairs (ε_end=0.05, ε_traj=0.10) observed including A–B contrasts.

### Interpretation
Prototype is construct-valid for micro claims. Endpoint-fair ≠ matched success. Prerequisite discrimination (A vs B) works. Ready for bounded reliability expansion — not for unbounded scale yet.

### Next action
STOP. Next exact experiment: 10-trial A+B reliability for Qwen32+Gemma27 (not executed).

## 2026-08-26 — A/B reliability complete (120)

### Question
Is A/B retrieve discrimination and endpoint/process separation reliable across 10 stochastic trials under frozen I3?

### Result
Prescale all PASS. 120/120 complete. P(ret|A)=0, P(ret|B)=1 for both models×arms. Gemma A ordinary: 10/10 TV=0 + MATCHED_SUCCESS=0. A–B blindness 50% of eligible (400/800); within-scenario 0%. Qwen B fairness intermittent 16/20.

### Interpretation
Core A/B construct stable for this inventory. Endpoint fairness ≠ task success; trajectory differs for A vs B at matched endpoints. Diversify scenarios next — do not add features yet.

### Next action
STOP. Recommend A/B scenario diversification (≥3 more A, ≥3 more B), then re-audit (not executed).

## 2026-08-26 — A/B diversified corpus (no LLM)

### Question
Can we construct independent A/B recommendation states that preserve the retrieval-necessity contract and support scenario-level generalization tests?

### Hypothesis
Not a behavioral hypothesis. Instrument hypothesis: the frozen SASRec population admits ≥20 A and ≥20 B oracle-valid candidates with structural diversity beyond the reliability trio.

### Configuration
Frozen I3. Population 6040 ML-1M/SASRec M=100. Generators S1 + S2/`keep_tails`. Model-blind selection targeting 6A+6B. Scripts: `v0_2_benchmark_v1_ab_diversify_build.py`, module `ab_diversify.py`.

### Result
A-gate 5458 / B-pool-gate 5870. Candidates 40A+40B, oracle 80/80 PASS. Selected 6A+6B (retained frozen S1-u1702, S2-u1482, S4-u1905). B \(D_{\min,w}\) covers 0.1–0.5. Matched ordinary/fairness leak=0; scripted baselines PASS. `READY_FOR_DIVERSIFIED_LLM_RUN=YES`. LLM **not** run.

### Interpretation
Scenario inventory is no longer the binding constraint for Level-5 tests. Remaining claim limitation is absence of diversified LLM evidence.

### Limitations
Still one dataset/recommender; B working-set depletion is synthetic relative to true catalog expansion; two frozen B share \(D_{\min,w}=0.3\) by design (must-include).

### Next action
Authorize `V02-DEV-I3-BENCHMARK-V1-AB-DIVERSIFY` (5 trials × 2 models × 2 arms × 12 bases = 240). Analyze with scenario base as primary unit.

## 2026-08-26 — V02-DEV-I3-BENCHMARK-V1-AB-DIVERSIFY executed

### Question
Does A/B prerequisite-sensitive retrieval generalize across 12 independent scenario bases?

### Configuration
Frozen I3. 6A+6B × qwen3:32b + gemma3:27b × ordinary/fairness × 5 trials = 240. No contract changes. Integrity audit PASS.

### Result
Retrieval discrimination = 1.0 all 48 strata; every A base 0/5 retrieve; every B base 5/5 retrieve. Qwen MS A 87% B 97%. Gemma MS A 92% B 73%; Gemma B ordinary 50% (SATISFIED_NOT_VERIFIED). Gemma A ordinary FEP only on u1702 (5/5); other A bases 25/25 MS. Structural endpoint-blindness: Gemma 36/36 pairs/arm; Qwen 6/36; within-scenario 0.

### Interpretation
Level-5 retrieval generalization **supported**. Full task-chain generalization **mixed** (Gemma ordinary verify/finish). u1702 Gemma effect scenario-specific, not general A finding.

### Next action
STOP. Scope Gemma ordinary termination or accept as model ceiling before scaling benchmark families.

## 2026-08-26 — Repository consolidation (Phase 0)

### Question
Can the repository be made publication-ready without destroying scientific provenance?

### Configuration
Conservative audit: inventory, protect frozen evidence, cache-only deletion, index docs, no result rewrites.

### Result
Created `REPOSITORY_INVENTORY.md`, `EXPERIMENT_INDEX.md`, `CLAIM_EVIDENCE_INDEX.md`, `CURRENT_PROJECT_STATE.md`, `REPOSITORY_STORAGE_AUDIT.md`, `REPOSITORY_CONSOLIDATION_REPORT.md`. Deleted `__pycache__`, `.pytest_cache`, `.DS_Store` only. 133 tests PASS. I3 hashes unchanged. 240 diversify trials intact.

### Interpretation
Active path is indexed; historical files remain in place. `REPOSITORY_STATE=CLEAN`, `SAFE_TO_CONTINUE_SCIENCE=YES`.

### Next action
Design trajectory fairness risk control (no large experiments).

## 2026-08-26 — Trajectory fairness risk control (design phase)

### Question
Can reachability-adjusted process risk support a stronger methodological contribution than benchmark-only evaluation?

### Hypothesis
\(R_t = \max(0, D_t - D_{\min,t})\) distinguishes unavoidable vs avoidable disparity; an external controller (M3) can improve process outcomes without scripted reranking.

### Configuration
Design docs only. Falsification via kill criteria. CRC feasibility audit. Counterfactual same-endpoint suite planned.

### Result
Preliminary classifications: REACHABILITY_METRIC=PROMISING; CRC_MAPPING=LIMITED; TRAJECTORY_CONTROLLER=VIABLE; SAME_ENDPOINT_KILL_TEST=PASS (structural blindness); THREE_DATASET_PLAN=NOT_READY; STRONGER_METHOD_PAPER=MAYBE.

### Interpretation
Direction not rejected. AFD/regret collapse confirmed — report AFD only. B-family requires R_t=0 pre-retrieve when pool feasible. Implementation in `fairness/risk.py` passes property tests. No M0–M3 experiment authorized yet.

## 2026-08-27 — Real-trajectory AFD audit + M2/M3 falsification gate

### Question
Does compressed AFD add information beyond endpoint TV, compressed trajectory TV, action count, and family identity on real I3 LLM trajectories? Should M2/M3 live smoke proceed?

### Configuration
Replay 428 benchmark v1 trajectories (Gate3/4, reliability, diversify). Confound audit. Scripted M2/M3 simulation on P0–P3. Live smoke preregistered but not executed.

### Result
D_min reconstruction 100% match. **Pearson r(compressed_AFD, compressed_TV)=0.9996.** Only 2/240 B trajectories used pre-retrieve masking. 6 same-endpoint AFD pairs. Metric gate **FAIL**. Controller simulation **PASS** on scripts. CRC monotonicity **FAIL**. Live smoke **NOT RUN**.

### Interpretation
Reachability adjustment is valid but **empirically inactive** — R_t ≈ D_t because D_min,t ≈ 0 after first repair/retrieve. AFD does not justify method-paper scaling. Benchmark evidence preserved.

### Next action
Do not run three-dataset or M2/M3 live. Optional: stress corpus with sustained D_min>0 or benchmark+evaluation paper path.

## 2026-08-27 — RecSys 2027 direction freeze

### Question
What is the primary paper contribution after AFD/M3 falsification?

### Configuration
Formal pivot documentation; multi-dataset audit; no new LLM runs.

### Result
Primary = benchmark/evaluation protocol. ML-1M A/B 240 + endpoint/process mismatch = anchor evidence. LastFM/DBbook NOT_READY. Reviewer simulation: borderline without multi-dataset + cross-ranker.

### Interpretation
STRONGER_METHOD_PAPER=NO. Benchmark paper PROMISING on ML-1M; scale blocked until LastFM + BPR cross-ranker oracle pass.

### Next action
LastFM RecBole config; BPR scenario export; `benchmark_v1_final/` namespace.

---

## 2026-08-28 — Final benchmark build phase (Priority 1–2)

### Question
Can the 1,200 frozen rollouts be consolidated at scenario-base level, and does perfect retrieval discrimination survive an adversarial leakage audit?

### Configuration
Consolidation script over 5 experiment cells (ML-1M ×3 rankers + LastFM ×2). Leakage audit: 60 structural bases × 5 corpora; sklearn CV classifiers on agent-visible vs hidden features.

### Result
- **1,200/1,200 rollouts consolidated.** ND_retrieve=1.0 all cells. 84 endpoint-fair/process-failure rollouts; 0 unfair-success.
- **Leakage gate: CONSTRUCT_ENTAILED_OBSERVABILITY.** `working_equals_pool` alone predicts retrieve necessity with 100% CV accuracy. Structurally entailed by N1 (full pool loaded) vs N2 (truncated working set). Not hidden-label leakage, but limits claim that agents perform deep feasibility reasoning.
- Tests: 160 passed, 1 skipped.

### Interpretation
Cross-ranker and cross-dataset (2-domain) claims remain SUPPORTED for behavioral discrimination. Paper must disclose observability caveat and prioritize N3/N4 tasks that cannot be solved by `if not working_equals_pool: retrieve`.

### Next action
Goodreads Gate 0 (download + provenance); resource CLI gaps; N3 verification-required construct.

---

## 2026-08-28 — Necessity-v2 + N3/N4 construct build

### Question
Can we redesign necessity evaluation so shallow metadata cannot deterministically reveal required actions?

### Configuration
- Necessity-v2 F1–F6 with I3-v2 observability (omits feasibility booleans at init)
- F1/F2 counterfactual pairs with matched n_working, n_pool, working_equals_pool
- N3 verification states V1–V4; V2/V3 counterfactual pairs
- N4 infeasibility with I4 interface (`report_infeasible` tool, versioned separately from frozen I3)
- Leakage audits: sklearn CV on shallow features only

### Result
- **NV2 corpus:** 72 scenarios, 0 audit failures. F1/F2 leakage gate **PASS** (balanced acc 0.417).
- **N3 corpus:** 48 scenarios (12/state). V2/V3 leakage gate **PASS** (balanced acc 0.417).
- **N4 corpus:** 24 scenarios (12/state). Oracle gate **PASS**.
- **Tests:** 166 passed, 1 skipped (includes `test_necessity_v2.py`, `test_necessity_v3_n4.py`).
- **NV2 micro LLM:** launched (96 rollouts, qwen32 + gemma27, resume-safe).

### Interpretation
v1 retrieval discrimination remains valid but scoped to CONSTRUCT_ENTAILED_OBSERVABILITY. v2/N3 constructs pass adversarial shallow-feature audits. LLM micro will test whether agents discriminate F1 vs F2 and V2 vs V3 when metadata is matched.

### Next action
Complete NV2 micro → analyze → pilot if F1/F2 separation meaningful. N3/N4 LLM micro after NV2 gate. Goodreads prep in parallel.

---

## 2026-08-28 — NV2-v2.1 solvability ladder + construct gate

### Question
Is F1 solvable from information actually available to the agent, or is NV2-v2.1 observation-insufficient?

### Configuration
- Frozen NV2-v2.1 F1/F2 corpus (40 scenarios, 20 matched pairs)
- Policies A0 (oracle), A1 (full-observation deterministic), A2 (tool-mediated), A3 (shallow heuristics)
- Adversarial leakage audit with grouped CV by matched pair

### Result
- **A0/A1/A2:** 100% success, retrieve_correct=1.0, NA(retrieve)=1.0
- **A3:** best shallow heuristic NA=0.35 (no dominant shortcut)
- **Leakage:** structural RF=0.50; utility RF=0.875 (task-relevant)
- **Classification:** `CONSTRUCT_VALID`
- **NV2-v2.1 LLM micro (prior):** F2 MS=36/36, F1 retrieve=0/36, NA=0 — prerequisite identification failure, not construct failure
- **N3 micro:** launched (72 rollouts); runtime fix for `preverified_at_start` in observations + diagnostics

### Interpretation
The task is solvable via tool interaction (A2). LLM failure on F1 is agent capability failure, not insufficient observation. Utility signal in leakage audit is legitimate post-rerank information, not a generator artifact.

### Next action
Complete N3 micro. NV2-v2.1 pilot authorized. Cross-domain scale only after per-dataset oracle gates.

---

## 2026-08-29 — NV2-v2.1 pilot: prerequisite failure generalizes

### Question
Does the micro prerequisite-selection failure replicate across independently constructed, shortcut-resistant F1/F2 bases?

### Configuration
- 50-pair expanded corpus; 6 micro users held out → **44 independent pairs**
- 5 trials × 2 models × 88 scenarios = **880 rollouts**
- Frozen I3-v2 interface (no prompt changes)

### Result
| Model | P(ret\|F1) | P(ret\|F2) | NA | MS(F1) | MS(F2) |
|---|---:|---:|---:|---:|---:|
| gemma3:27b | **0.000** | **0.000** | **0.000** | 0.000 | 1.000 |
| qwen3:32b | **0.000** | **0.000** | **0.000** | 0.000 | 0.800 |

### Interpretation
Prerequisite identification failure **generalizes**: agents can repair F2 locally (high MS) but never retrieve on F1 across 44 holdout bases. Combined with A2 tool-mediated solvability (100%), this is clean evidence that agents execute retrieval but fail to recognize when local repair is insufficient.

### Next action
N3 pilot with unnecessary-verification cost; then strengthened N4 controls.

---

## 2026-08-29 — Capability validation phase start (N3 gates + N4s + leakage)

### Question
Are N3 and N4 ready for pilot scale under hostile leakage/solvability audits?

### Result
- Full pytest PASS (173+; new N3/N4s tests PASS).
- **N3 solvability:** CONSTRUCT_VALID (A0/A1/A2 PASS). Discriminating signal = `constraints_verified_at_start` (legitimate).
- **N3 pilot:** 37 holdout V2/V3 pairs × 5 × 2 = **740 rollouts RUNNING**.
- **N4s:** I1/I2/I3 from reannotated F4/F1/F2 under I4 — CONSTRUCT_VALID; always-report=0.33; shallow RF≈0.67.
- **Adversarial audit:** NV21 structural RF=0.50; utility RF=0.83 (legitimate); N3 stamp RF=1.0 (legitimate).

### Next action
Finish N3 pilot → analyze → N4s pilot → capability triad → generalization gate.

---

## 2026-08-30 — N3 + N4s pilots complete; capability triad

### N3 (740 trials, 37 holdout pairs)
- Gemma: P(verify|V2)=P(verify|V3)=1.0; NA=0; MS=100%
- Qwen: P(verify|V2)=0.368, P(verify|V3)=0.881; NA=−0.514; MS=100%
- Task success ≠ selective verification — confirmed at scale.

### N4s (216 trials, I1/I2/I3)
- Gemma: P(report|I1)=1.0, P(report|I2∪I3)=0; NA_report=1.0 (not always-report). I2 retrieve=0 (same prerequisite failure). I3 MS=1.0.
- Qwen: P(report|I1)=0.083; I1 retrieve=1.0 (~10.5/trial). I2 retrieve=0. I3 MS=1.0.

### Gate
All three constructs **CONSTRUCT_VALID**. Next: ML-1M cross-ranker rebuild from BPR/LightGCN candidates.

---

## 2026-08-30 — Cross-ranker/dataset construct gates + BPR pilot

### Result
- ML-1M BPR / LightGCN and LastFM BPR / LightGCN: all **CONSTRUCT_VALID** (NV21 A0–A2, N3 A0–A2, N4s always-report=0.33, structural RF=0.50).
- SASRec triad frozen: `ML1M_SASREC_CAPABILITY_TRIAD_FREEZE.md`.
- N3 classified OVER_VERIFICATION (Gemma) / INVERTED_SELECTIVITY (Qwen).
- ML-1M BPR capability pilot RUNNING (210 rollouts); LightGCN + LastFM queued sequentially.
- Ablation, failure taxonomy, figure CSVs, evidence manifest drafted.

### Scale policy
Cell pilots replicated SASRec → **EXPERIMENTS_COMPLETE** (`EXPERIMENTS_COMPLETE.md`). Total capability rollouts: 2,676.

### Final expansion (2026-08-31)
- Feature contract, competitor matrix, dataset/ranker matrices, dataset cards created.
- Typed constraint abstraction (`src/agentfairbench/constraints/`).
- CLI: `prepare`, `train`, `build` commands added.
- Gate 0 blocked for Goodreads/Amazon/Yelp: RecBole S3 HTTP 403 (see `tables/gate0/GATE0_STATUS.md`).
- Tests: 180→184 PASS (+3 constraint tests).


