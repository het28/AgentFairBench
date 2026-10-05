# Paper notes

STATUS of the benchmark formulation: **WORKING CONCEPT — NOT FINAL**.

Do not treat this file as polished RecSys prose. Notes below are evidence-backed or explicitly provisional.

**Repositioning (25 Aug 2026):** Primary contribution is **evaluation validity for fairness claims in agentic recommenders**, not a new trajectory fairness metric alone. See `research/PAPER_RELATED_WORK_POSITIONING.md` and the frozen redesign `research/AGENTFAIRBENCH_BENCHMARK_SPEC.md`.

**v0.1 freeze (25 Aug 2026):** Internal release `AgentFairBench-v0.1` — see `research/AGENTFAIRBENCH_V0_1_MANIFEST.md`. Do not change S(τ) or the pass^k estimator without a new version id.

## Frozen mathematical contracts (v0.1)

### Success predicate

\[
S(\tau)=\mathbf{1}[\texttt{completed}\land F(R_K)\le 0.05\land U(R_K)\ge\tau_U]
\]

Code: `agentfairbench.evaluator.constraint.success_predicate`.

### pass^k (do not paraphrase incorrectly)

\[
\operatorname{pass}^{k}(n,c)=\binom{c}{k}/\binom{n}{k}
\]

if \(n\ge k\) and \(c\ge k\), else \(0\). Mean over tasks for aggregates. Code: `agentfairbench.metrics.pass_k.pass_at_k`.

This is **not** “P(two successive successes)” unless that happens to equal the combinatorial value.

**v0.1 validation (25 Aug 2026):** 3×16×5 = 240 C2 rollouts. Report: `research/PHASE2_V01_CROSSMODEL_VALIDATION_REPORT.md`. Headline: Llama S1/S3 high but unreliable (S1 pass¹=0.85, pass²=0.725, pass³=0.625); Llama S2/S4 = 0 retrieve; Qwen 80/80 finish-only; Granite 0 `rerank_fairness` / 0 retrieve. STOP — no scale, no C3.

**v0.2-dev (25 Aug 2026):** `research/AGENTFAIRBENCH_V0_2_DEV_PLAN.md` (rev 2). Causal target: why S2/S4 fail — \(H_{\mathrm{interface}}\) vs \(H_{\mathrm{agency}}\) vs \(H_{\mathrm{fairness}}\). Sequence: τ-Rec audit → matched ordinary vs fairness prerequisites → micro diagnostic → \(I_0\) vs \(I_1\) (DV: \(P(\mathrm{retrieve})\)) → Qwen3-32B only as later scale ablation. Not a τ-Rec replication. Do not mutate v0.1.

**v0.2-dev I2 / I2.1 / budget (25 Aug 2026):** I2 produced first retrieve signal (Granite ordinary 6/6; fairness 0). I2.1 adds structured `task_satisfied` booleans on verify (no finish scripting). Granite termination/budget study: observability does not induce finish; budgets 12/20/32 only lengthen verify loops; fairness retrieve stays 0; oracle max actions=3 so 12 is already generous. Report: `research/PHASE2_V02_GRANITE_TERMINATION_BUDGET_REPORT.md`. Competence stages stay separate: retrieve ≠ satisfy ≠ terminate.

**I3-neutral confound (25 Aug 2026):** Clean matched control (neutral tools, parallel goals, arm-matched verify, exact 5/5 ≡ TV target, shared utility). Granite 12-rollout probe: **retrieve 0/6 ordinary and 0/6 fairness**. Prior I2 ordinary>fairness retrieve gap is **INTERFACE-DRIVEN / hypothesis-generating only** — do not claim fairness-specific competence from I2/I2.1. Spec/report: `research/I3_NEUTRAL_INTERFACE_SPEC.md`, `research/PHASE2_V02_I3_NEUTRAL_CONFOUND_REPORT.md`.

**I3 cross-model micro frozen (25 Aug 2026):** 6×2×2×3=72 under I3-neutral. **No model retrieves on both arms.** Five families retrieve 0/0. Qwen3:8b ordinary-only (retrieve 0.5 / 0.0); 1/6 MATCHED_SUCCESS on ordinary. Transferable prerequisite planning **not supported** at this scale. Next justified probe: Qwen3-32B under frozen I3 (not executed). Report: `research/PHASE2_V02_I3_CROSSMODEL_MICRO_REPORT.md`.

**I3 Qwen3-32B scale probe (25 Aug 2026):** Same frozen I3; only model change 8B→32B; 12/12 audited. Retrieve **6/6 both arms**; MATCHED_SUCCESS ordinary 5/6, fairness 6/6; `retrieves_both_arms=YES`. Failure locus moves from NO_PREREQUISITE (8B) to SUCCESS (32B). Interpretation: **SCALE_UNLOCKS_TRANSFERABLE_PLANNING** (micro/preliminary). Report: `research/PHASE2_V02_I3_QWEN32B_SCALE_PROBE_REPORT.md`. Do not claim general scaling laws.

**I3 large cross-family probe (25 Aug 2026):** 3×12=36 under frozen I3 (Gemma3-27B, DeepSeek-R1-32B, GPT-OSS-20B) + frozen Qwen32 reference. **Gemma27:** retrieve 6/6 both arms; MATCHED_SUCCESS 11/12 — **TRANSFERABLE_PLANNING** (not Qwen-specific). **DeepSeek32 / GPT-OSS20:** sanity partial PASS but 12/12 scientific rollouts = `invalid_tool` loops — **TOOL_INTERFACE_FAILURE** under Ollama JSON chat path. Cross-family result: **MODEL_DEPENDENT** (2/4 large models plan; 2 blocked by serving). No ordinary>fairness retrieve gap among capable models. Report: `research/PHASE2_V02_I3_LARGE_CROSSMODEL_PROBE_REPORT.md`. STOP.

**Benchmark v1 prototype (26 Aug 2026):** Additive A–E families under frozen I3 (`benchmark_v1/`). Specs: `BENCHMARK_CAPABILITY_CONTRACT.md`, `BENCHMARK_SCENARIO_SPEC.md`, `ENDPOINT_PROCESS_PAIR_DESIGN.md`, `BENCHMARK_METRIC_SPEC.md`, `BENCHMARK_FAILURE_TAXONOMY.md`, `BENCHMARK_PREANALYSIS_PLAN.md`. Gates 1–4 complete (20+48 rollouts). Qwen32 strong on A/B/C; Gemma B strong but ordinary A/C often TV=0 without verify/finish. A vs B retrieve discrimination works. Endpoint-blindness pairs observed. Report: `PHASE2_V02_BENCHMARK_V1_PROTOTYPE_REPORT.md`. **READY FOR SCALE: NO** — next is bounded 10-trial A+B reliability (not executed).

**A/B reliability (26 Aug 2026):** Prescale PASS → 120/120 under frozen I3 (1A+2B bases ×2 models ×2 arms ×10). Retrieval discrimination **1.0** all model×arms. Gemma A ordinary: 10/10 fair endpoint + process failure. A–B endpoint-blindness 400/800 (50%). Claims C-A/C-B/C-C/C-D supported (inventory-limited); C-E mixed; C-F not supported. Path: diversify A/B scenarios next. Reports: `BENCHMARK_V1_AB_RELIABILITY_PRESCALE_AUDIT.md`, `BENCHMARK_V1_AB_RELIABILITY_REPORT.md`.

# Motivation

Endpoint evaluation scores only R_K. Agentic recommenders produce intermediate states (retrieve, filter, rank, intervene, verify, repair). Two systems can share a similar final deviation from a target exposure distribution while taking different paths.

# Problem Statement

Where does measured unfairness arise during an agentic recommendation trajectory, and can endpoint-only fairness evaluation detect it?

# Research Gap

Need to verify citations before manuscript use (placeholders only):

- Candidate-generation fairness: retrieval composition can affect downstream exposure. Our recoverability experiments connect to this literature inside an observable agentic trajectory.
- Multi-stage recommender fairness: prior work studies retrieval/ranking stages. Intended extension: dynamic tool calls, filtering, reranking, verification, repair.
- Long-term fairness: repeated external interactions R1 → feedback → R2. Distinct from agentic trajectory fairness: retrieve → filter → rank → repair → verify → output. Do not conflate.
- Agent trajectory evaluation: process/tool-use traces vs endpoint task success. Working hypothesis: recommender fairness needs an analogous trajectory-level evaluation.

No BibTeX is recorded here until sources are verified.

# Proposed Benchmark

AgentFairBench (working concept):

Outcome Audit + Trajectory Audit + Source Localization + Recoverability Audit.

- **Outcome Audit.** Fairness of the final recommendation (endpoint TV, plus utility).
- **Trajectory Audit.** How measured deviation evolves across consequential states.
- **Source Localization.** Stages where disparity is introduced, amplified, mitigated, or repaired. Diagnostic baseline: predicted_source_stage = argmax_t (D_t − D_{t−1}).
- **Recoverability Audit.** Whether downstream stages still have enough candidate/action availability to hit T. D_min from group-count allocation. Provisional gap G_recover = D_end − D_min.

# Candidate Contributions

PROVISIONAL — SUBJECT TO NOVELTY REVIEW AND EXPERIMENTAL VALIDATION.

1. Formalization of fairness evaluation over observable consequential trajectories.
2. Diagnostics: endpoint, trajectory, stage-wise disparity change, recovery, candidate-space recoverability.
3. Benchmark protocol: the four audits above.
4. Empirical study of traditional pipelines and, later, LLM-based agentic recommenders.

# Research Questions

Provisional wording; implementation is not hard-coded to these sentences.

- RQ1. How well does endpoint fairness characterize fairness across execution trajectories?
- RQ2. At which consequential stages are disparities introduced, amplified, mitigated, or rendered irrecoverable?
- RQ3. Can trajectory-aware diagnostics distinguish systems that appear equivalent under endpoint evaluation?
- RQ4. How do model, agent architecture, and intervention timing affect endpoint/trajectory fairness, recoverability, and utility?
- RQ5. How robust are conclusions across fairness notions, datasets, perturbations, and architectures?

# Metric Ideas

## Candidate Metric Properties

Open requirements. The current unweighted mean of stage TVs is **not** claimed to satisfy them.

- Non-negativity: F(τ) ≥ 0.
- Zero condition: a trajectory that meets T throughout should have zero deviation.
- Endpoint consistency: a one-stage recommendation should have F_trajectory = F_endpoint.
- Path sensitivity: identical endpoints may receive different assessments if upstream consequential disparities differ.
- Monotonicity: a trajectory that is no better at every consequential state should not score better.
- Decomposability / attribution: identify which transitions increased or reduced measured disparity.
- Duplicate-state / stutter invariance: adding a no-op duplicate state should not arbitrarily change the assessment.
- Reachability sensitivity: removing the ability to achieve T should be distinguishable from a temporary recoverable deviation.

# Experimental Findings

Authoritative tables: `research/aggregates/baseline_v1_seed_aggregated.csv`.

SASRec BASE-v1 (mean ± sd, 5 seeds, 6040 users) approximately:

- P0: NDCG@10 0.1324, endpoint TV 0.3139, mean traj TV 0.2593, D_min 0.0066
- P1: NDCG@10 0.1216, endpoint TV 0.0066, mean traj TV 0.0726, D_min 0.0066
- P2: NDCG@10 0.1318, endpoint TV 0.2915, mean traj TV 0.1676, D_min 0.0066
- P3: NDCG@10 0.1216, endpoint TV 0.0066, mean traj TV 0.0740, D_min 0.0066

This is preliminary evidence that D_endpoint ≠ D_trajectory. BPR D_min ≈ 0.1069 and LightGCN D_min ≈ 0.1646, with P1 reaching approximately the same endpoint TV. That is an empirical observation, not a confirmed causal conclusion.

# Negative Findings

None from controlled perturbations yet. P1 vs P3 near-collapse on all but mean trajectory TV is a metric-design finding, not a model finding.

# Threats to Validity

- One dataset (ML-1M); head/tail from training popularity quantile 0.2.
- Unweighted exposure; target is a specified (0.5, 0.5), not universal fairness.
- BPR/LightGCN vs SASRec use different RecBole splits (RS vs LS).
- Naive mean trajectory TV is not stutter-invariant (D10).
- Seed-42 smoke must not enter scientific averages.

# Related Work Connections

Citation placeholders only; see Research Gap.

# Open Questions

- Which trajectory aggregator (if any) is stutter-invariant and path-sensitive?
- Does tail removal monotonically increase D_min on SASRec dumps?
- Can argmax(deviation_change) recover known injection stages on real SASRec trajectories, or does the final top-K truncation dominate?
- When is the auditor ready for LLM-generated trajectories?

# P1/P3 duplicate-state finding

P1 (always fairness-rerank) and P3 (verify, then repair if violated) are endpoint-equivalent on BASE-v1. P3’s extra verify/repair state moves the unweighted mean. This is recorded as an open theoretical problem, not patched.

---

## Phase 2 Target Architecture (documentation only — do not implement)

```
User / recommendation task
        ↓
Single LLM controller
        ↓
RecBole-backed tools:
  retrieve_candidates()
  inspect_candidates()
  check_utility()
  check_fairness()
  rerank()
  filter_candidates()
  verify_constraints()
        ↓
Observable actions and states (logged to trajectory)
        ↓
Existing deterministic AgentFair auditor (external, unchanged)
```

Comparison conditions (documentation only):
- C0 = deterministic fixed pipeline (Phase 1 baseline)
- C1 = single LLM agent + RecBole tools
- C2 = single LLM agent + deterministic fairness verifier
- C3 = multi-agent LLM system

Phase 2 begins with C0 vs C1. Multi-agent comes later.

Phase 2 research question:
**Does an autonomous agent create fairness trajectories that endpoint evaluation fails to capture?**

## Recommended Phase 2 trajectory representation

Carry a vector per system/condition, not a single scalar:

| Field | What it measures |
|---|---|
| endpoint_tv | Final recommendation fairness |
| mean_trajectory_tv (raw) | Average process fairness (stutter-sensitive) |
| compressed_mean_trajectory_tv | Average process fairness (stutter-invariant) |
| max_trajectory_tv | Worst-case fairness state |
| min_reachable_tv | Candidate-space fairness floor |
| recoverability_gap | endpoint_tv − min_reachable_tv |
| n_consequential_stages | Number of stages with non-trivial changes |

Do not compress to one scalar for LLM experiments. The vector is the output of the auditor.

## Phase 2 Harness Status

A scripted smoke now validates the single-agent Phase 2 control plane end-to-end:
- C1 single-shot controller
- C2 autonomous controller with tools
- C3 autonomous controller with deterministic verifier gate
- action trace and fairness-state trace separation
- compressed trajectory logging
- explicit failure taxonomy

This is infrastructure evidence only. It is not live-Qwen evidence and should not be written as an LLM empirical result.

## Phase 2 live Qwen3-8B 50-user finding

First live scientific matrix (evidence class C only): `research/PHASE2_QWEN8B_LIVE_SMOKE_REPORT.md`.

- 800 user-rollouts; C0/C1 completed; C2/C3 400/400 `action_budget_exceeded`.
- G1 autonomous agents: endpoint TV 0.007 / 0.006, compressed 0.100 / 0.097, max 0.206.
- C1 G1 endpoint 0.346; C1 vs C2 endpoint-blindness 0/200.
- C3 ≈ C2; hard verifier never logged.
- G1 vs G0 changes C2/C3 from 0% to 98–99% `rerank_fairness` (C11 supported).
- System-mean Kendall τ(endpoint, compressed)=1.00; 0 ranking reversals.
- Central question: PARTIALLY.
- Frozen. Next experiment must be a new termination-fixed config ID, not a model ablation.

## Literature-design placeholders for verification

The following connections should be verified before manuscript prose:
- InteRecAgent: LLM as controller/brain with recommender-domain tools
- MACRec: specialized multi-agent collaboration for recommendation
- AgentRecBench: standardized agentic recommendation benchmarking
- τ-Rec: verifiable external evaluation and repeated-trial reliability
- agentic RecSys roadmaps: trajectory/process evaluation as an open problem
- fairness-agent recommender work: novelty should not be framed as merely "using agents for fairness"

Safe current framing:
We investigate trajectory-level fairness evaluation for observable consequential decisions in agentic recommendation.

## Phase 2 interface status (2026-08-20)

- Frozen LIVE-50U: C2/C3 never finished (debugging).
- TERMFIX: C2 completes; C3 finish-gated verifier is exercised but agents refinish unchanged rankings → 5u gate fail (60%).
- POSTREJECTFIX: observation correct; Qwen3-8B still refinishes → C3 **FROZEN / UNRESOLVED** (verifier adaptation failure; pending model ablation).
- Next science: **C2-only 50u** vs reused C0/C1 (`PHASE2-QWEN8B-C2-SCIENCE-50U`). Do not claim C3 scientific fairness results.
- C2-SCIENCE-50U result (21 Aug): 200/200 complete but C2=`finish` only ⇒ C2≡C0; C1–C2 blindness 0/200; G0≡G1. Central agentic-trajectory claim **not supported** for Qwen3-8B+TERMFIX; model ablation is the natural next step.

## Phase 2 model gate + task difficulty (2026-08-21)

- Cross-family C2 gate (`llama3.1:8b`, `granite3.3:8b`) under identical TERMFIX shows **multi-step tool use**, unlike Qwen immediate finish → model family matters for agenticity (C10 preliminary).
- G0 vs G1 alters tool mix for Llama/Granite (C11 model-dependent preliminary).
- **Task-difficulty question:** Is clean ML-1M/SASRec Top-K sufficient to elicit multi-step agency? **PARTIALLY.** Qwen can rationally finish; other families still act. Future stress scenarios (forced unfairness, conflicting goals, recoverability challenges) may be needed for trajectory-fairness stress tests — **not implemented in this phase**.
- Promotion (not run): `llama3.1:8b` 50u C2 science next.

## Phase 2 Llama C2 science (2026-08-21)

- `PHASE2-LLAMA31-C2-SCIENCE-50U`: 170/200 complete; **0% immediate finish**, **100% multi-step** among completed; G1 fairness tools common; endpoint TV drops vs C0 especially under G1.
- Contrasts frozen Qwen finish-only C2 on identical users/interface → model-dependent agency is a first-order finding.
- Caveat: G1 completion only 74% (`action_budget_exceeded` loops). Paper should report completion and survivors carefully.
- Still missing Llama C1 for the same C1-vs-C2 design as Qwen.

## Phase 2 Llama C0/C1/C2 complete (2026-08-21)

- C1 198/200 ≈ C0; C2 multi-step and much lower endpoint TV under G1 than C1/C0.
- Paper-ready contrast: **Qwen C2 collapses to finish; Llama C2 is agentic and fairness-sensitive**, with a reliability cost (G1 budget loops).
- C7/C10/C11 are model-dependent preliminary — do not universalize from one family.

## Benchmark v1 A/B reliability → diversification (2026-08-26)

- Reliability (120): retrieval discrimination=1.0 on Qwen32+Gemma27 × arms, but only **1A+2B** unique bases → claims inventory-limited.
- Diversified corpus built (6A+6B); LLM run **240/240 complete**.
- **Retrieval generalizes:** all 12 bases × 2 models × 2 arms show P(ret|A)=0, P(ret|B)=1.
- **MS generalization mixed:** Qwen A/B high; Gemma B ordinary 50% (verify loops); Gemma A ordinary u1702-only FEP (5/5).
- Structural endpoint-blindness: Gemma 36/36 pairs; Qwen 6/36; within-scenario 0.
- Decision: OUTCOME 2 — construct valid for retrieval; process/trajectory claims model-specific.

**Repository consolidation (26 Aug 2026):** Phase 0 audit complete. Index docs: `REPOSITORY_INVENTORY.md`, `EXPERIMENT_INDEX.md`, `CLAIM_EVIDENCE_INDEX.md`, `CURRENT_PROJECT_STATE.md`. Cache-only cleanup; frozen evidence intact. `REPOSITORY_STATE=CLEAN`.

**RecSys 2027 direction freeze (27 Aug 2026):** Primary paper = **benchmark & evaluation protocol** for fairness-constrained agentic recommendation. Rejected for main paper: AFD, CRC, M3 (negative evidence preserved). Anchor: 240 diversify A/B + endpoint/process mismatch. See `RECSYS2027_BENCHMARK_DIRECTION_FREEZE.md`. Do **not** rename compressed trajectory deviation to AFD.

**Trajectory falsification (27 Aug 2026):** Real replay 428 trajectories. r(AFD, compressed_TV)=0.9996. M2/M3 cancelled. See `TRAJECTORY_METHOD_DECISION_GATE.md`.

## Capability decomposition framing (28 Aug 2026)

**Central question:** Can successful recommendation outcomes tell us whether an agent knows what to do? **No — not necessarily.**

Three distinct failure modes now documented:
- **N2 / prerequisite selection (NV2-v2.1):** construct-valid, tool-solvable; LLMs fail to retrieve after local repair insufficient.
- **N3 / verification necessity:** MATCHED_SUCCESS ≠ selective verification (Gemma always verifies; Qwen NA=−0.44).
- **N4 / infeasibility:** Gemma 24/24 report_infeasible; Qwen futile retrieval.

Paper contribution = **procedural recommendation-agent competence** under verifiable constraints, not another fairness algorithm. Validation history (v1 shortcut → NV2 → v2.1 → N3/N4) is methodological evidence.

**NV21 pilot (in progress):** 44 independent F1/F2 pairs (6 micro users held out), 5 trials, tests generalization of prerequisite failure.
