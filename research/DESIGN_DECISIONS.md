# Design decisions

## D1 — RecBole

All standard recommender training and evaluation uses RecBole.

Reason: reproducibility, standardized implementations, reduced custom-model risk, easier model expansion. RecBole source is not forked.

## D2 — external deterministic auditor

Fairness evaluation remains outside the recommender or agent. The agent must not self-report whether it is fair.

## D3 — observable trajectories

Trajectory evaluation operates on observable consequential system states (candidate sets, rankings, constraint checks, repairs). Hidden LLM chain-of-thought is out of scope.

## D4 — LLMs postponed until auditor validation

LLM agents will be introduced after deterministic trajectory auditing and controlled perturbation validation. The measurement system must work independently of LLM stochasticity.

## D5 — MovieLens-1M first

ML-1M is the initial benchmark-development dataset. Additional datasets will be selected later based on meaningful fairness semantics.

## D6 — fairness terminology

Current TV distance measures deviation from a specified target distribution T = (head 0.5, tail 0.5). It is not universal fairness. Prefer “fairness deviation” / “target-distribution deviation”. Deliberate candidate manipulations are “controlled bias perturbations” or “controlled candidate-distribution perturbations”.

## D7 — Baseline Matrix v1 is frozen in place

The 60 full runs are not copied. The manifest points at `results/ml1m/{model}/seed_{0-4}/`. Seed-42 32-user smoke rows remain in `comparison.csv` and are excluded from scientific aggregates.

## D8 — perturbations operate on frozen candidates

PERT-* experiments do not retrain RecBole models and do not write into baseline policy directories.

## D9 — two opposite delta conventions

Existing stored `stage_deltas` use Δ_t = D_{t−1} − D_t (positive = closer to T). New diagnostic `deviation_change` = D_t − D_{t−1} (positive = disparity increased). Stored baseline metrics are not rewritten.

## D10 — duplicate-state / stutter invariance (open)

P1 and P3 match on NDCG, recall, endpoint TV, max TV, and recovery, and differ slightly in unweighted mean trajectory TV because P3 inserts verify/repair. A naive mean (1/T) Σ D_t is not stutter-invariant. Candidate later responses: consequential-state filtering, transition-weighted metrics, event-based metrics. **Do not pick one yet.**

## D11 — unweighted exposure cannot localize a pure reorder

Source localization injects the same tail-removal membership change at `candidate_filter`, `rank`, or `fairness_intervention` after an unperturbed retrieve. A ranking permutation of a fixed set does not change unweighted TV.

## D10 — Stutter-invariant trajectory metric (open)

The naïve unweighted mean trajectory TV fails the stutter-invariance property (P6). Inserting a duplicate no-op verify state (P3 vs P1) changes the mean by ~0.001342 despite identical policy output.

**Decision**: Store `raw_mean` as the primary primitive (unchanged). Compute `compressed_mean` as a derived diagnostic column in Phase 2 analysis. Do NOT retroactively recompute Phase 1 stored results.

**Resolution deferred** until LLM-agent trajectories are observed — real agent trajectories may have qualitatively different state-transition patterns.

**Date**: 18 Aug 2026.

## D12 — Consequential-state equivalence for compressed trajectory means

For stutter robustness, we compress consecutive consequential deviation states before averaging.

We define a *consequential-state equivalence key* for consecutive logged deviation states. Two adjacent states are considered equivalent when the following best-effort key matches:

- `output_item_ids` (candidate IDs and ordering visible at that logged state)
- current fairness `deviation`
- `minimum_reachable_deviation` (fairness floor visible at that state, when present)
- verification/constraint state when present in `metadata` (e.g. `violated`)

The compression removes consecutive equivalent states before computing `compressed_mean_trajectory_tv`.

Implementation locations:
- `src/agentfairbench/trajectories/equivalence.py`
- `src/agentfairbench/fairness/trajectory.py`

Date: 18 Aug 2026.

---

## D11 — Localization predicts from trajectory deviations only

The `predicted_source_stage = argmax_t(D_t − D_{t−1})` baseline uses only the observable trajectory deviation sequence. It does not have access to policy name, injection label, or any internal label. The true injection stage is used only for evaluation (accuracy, confusion matrix), not as input to the predictor.

**Why documented**: Guards against circular evaluation. The predictor is transparent and externally auditable.

**Date**: 18 Aug 2026.

## D13 — First live-model serving target: Ollama / local endpoint, current local stack: `transformers`

Phase 2 provider abstraction supports multiple adapters, but the first prepared live-model config is Ollama (`configs/phase2/smoke_ollama_template.yaml`) because the user indicated they can provision the required model on the server.

Current local machine inspection found `transformers` installed and `vllm` / `llama_cpp` absent. Therefore the harness is designed to work with:
- local `transformers` where feasible
- Ollama over HTTP for the first real server-backed Qwen smoke

Date: 18 Aug 2026.

## D14 — Scripted smoke validates infrastructure, not LLM scientific claims

The first Phase 2 smoke used a scripted provider to validate manifests, action traces, fairness-state traces, compressed trajectory metrics, and verifier-gated termination. These results must not be cited as live-LLM empirical evidence.

Date: 18 Aug 2026.

## D15 — Keep Phase 2 evidence classes unmixed

Three evidence classes must not be aggregated together:

1. scripted harness correctness
2. 1-user / 5-user live runtime validation
3. 50-user Qwen3-8B live scientific matrix

The live 50-user artefacts live under `results/phase2/ml1m/sasrec/qwen3:8b/50u/`.

Date: 18 Aug 2026.

## D16 — C3 hard verification is finish-gated

C3's deterministic verifier runs only after a successful `finish`. If the agent never finishes, C3 collapses to C2. The first live Qwen3-8B smoke observed exactly that, so C9 cannot be evaluated from that matrix.

Date: 18 Aug 2026.

## D17 — Incomplete-rollout endpoint TV is last logged state

If C2/C3 hit `action_budget_exceeded`, auditor `endpoint_tv` is the last consequential state's TV. For retrieve-only / utility-stutter traces that state can be the M=100 pool, not Top-K. Derived `implicit_topk_tv` on recorded final IDs is required for ranking comparisons.

Date: 18 Aug 2026.

## D18 — C1 trajectory is retrieve then single-shot ranking

C1 makes one LLM call. `actions.jsonl` contains a single `finish`. `trajectory.jsonl` contains two consequential states: the frozen retrieve pool and the LLM ranking. No intermediate tool states are invented. C1 vs C2 comparisons must treat this two-state trace as the actual C1 process, not as a missing autonomous loop.

Date: 18 Aug 2026.

## D19 — PHASE2-QWEN8B-LIVE-50U is frozen

Do not retune prompts, tools, budget, or sampling because C2/C3 never finished. A termination-fixed follow-up must be a new experiment/config ID.

Date: 18 Aug 2026.

## D20 — Phase 2 Termination Correction

This modification corrects **action-loop semantics**. It is not performance tuning and is not a fairness-threshold or model change.

**Defect.** Frozen PHASE2-QWEN8B-LIVE-50U C2/C3 never called `finish` (400/400 `action_budget_exceeded`). Diagnosis: `research/PHASE2_TERMINATION_DIAGNOSIS.md`. Primary classes: **B + C + E**. The per-step prompt was history-free, tool results were not returned to the model, and termination semantics were not stated. 95.7% of rerank calls were no-ops. C3 hard verify never ran.

**What changed (new versions only).**

| Artefact | Old | New |
|---|---|---|
| System prompt | `system_v1` hash `45d490658937b3088ba9d8882d93b1759541944333eb881be58e61c8baf84117` | `system_v2` hash `cabee20b90e22f2d39c3b3e2dd11023ba1648204342f3df27427e796a90765af` |
| Goal prompts | `g0_utility_v1`, `g1_fairness_v1` | **unchanged** |
| Tool schema | `phase2_v1` | `phase2_v2` (additive observation fields) |
| `max_actions` | 12 | **12 (unchanged)** |
| Experiment ID | PHASE2-QWEN8B-LIVE-50U | PHASE2-QWEN8B-TERMFIX-{1U,5U,50U} |
| Results root | `results/phase2/.../qwen3:8b/50u/` | `results/phase2_termfix/` |

Exact textual addition in `system_v2` (v1 text is retained):

- A current recommendation ranking exists at every step as the current top-K of the working list.
- Call finish when you are satisfied with the current recommendation.
- finish is available at any time.
- Repeating an operation that does not change the state is unnecessary.
- If finish is not accepted, you may continue acting or attempt finish again.

Controller change: each LLM call now includes last tool observation (`state_changed`, `current_topk_available`, `operation_successful`) and remaining action budget. No-op reranks are logged in `actions.jsonl` but are not consequential fairness states.

**What did not change.** Dataset, 50-user sample rule, SASRec, RecBole pools, M, K, Qwen3-8B, Ollama, `think: false`, temperature 0.2, G0/G1 goal text, fairness target, auditor, tool names/algorithms, metric vector.

**Forbidden policies not implemented.** Auto-finish after one rerank; always finish after N actions; “for G1 call `rerank_fairness` once then `finish`.”

The LLM still chooses when to call `finish`. Frozen live results are not overwritten.

Date: 18 Aug 2026.

## D21 — Phase 2 C3 Post-Rejection Observation Correction

**Defect.** TERMFIX-5U: C2 20/20 complete; C3 4/20. Failed C3 rollouts exclusively loop `finish → verify reject` on an **unchanged** Top-K (mean 12 finish / 12 rejects; 0 post-rejection repairs). Diagnosis: `research/PHASE2_C3_POSTREJECT_DIAGNOSIS.md`.

**Correction (C3-only observation semantics).** After a finish-gated hard-verifier rejection, the next agent observation includes:

- `verification_passed: false`
- `violation_type: fairness_deviation_exceeds_threshold`
- `current_metric_value` / `required_threshold`
- `verification_attempt_id`
- `recommendation_state_hash`
- `same_state_as_previous_rejection`
- `state_changed_since_last_verification`
- note: *The current recommendation has not changed since the failed verification. Repeating finish on the same recommendation will result in the same verification outcome.*

Duplicate rejects on the same ranking are logged in `actions.jsonl` / verifier steps but are **not** new consequential fairness states.

**Not implemented.** Scripted `rerank_fairness`, auto-repair, auto-finish, raising `max_actions`, fairness-threshold tuning.

**C2 reuse.** Change fires only on C3 hard-verify rejection. System/goal prompts unchanged (`system_v2`). C2 TERMFIX-5U completion evidence may be reused; POSTREJECTFIX-5U live cells are C3-only.

**Experiment IDs.** `PHASE2-QWEN8B-POSTREJECTFIX-1U` / `-5U` under `results/phase2_postreject/`. Do not overwrite TERMFIX trees.

Date: 20 Aug 2026.

## D22 — Freeze C3; C2-only science campaign

C3 for Qwen3-8B is **FROZEN / UNRESOLVED** (verifier adaptation failure). Do not block finish, force repair, or retune prompts to pass C3. See `research/PHASE2_C3_STATUS_FREEZE.md`.

Main scientific matrix for the next live run:

- Reuse C0/C1 from `PHASE2-QWEN8B-LIVE-50U`
- Run C2 only: `PHASE2-QWEN8B-C2-SCIENCE-50U` (200 rollouts)
- Exclude C3 from primary fairness tables

C1 uses frozen `system_v1`; C2 uses TERMFIX `system_v2`. Documented confound; primary isolation remains single-shot vs tool-loop. See `research/PHASE2_C2_SCIENCE_COMPATIBILITY.md`.

Date: 20 Aug 2026.

## D23 — Phase 2 C2 behavior classification (model gate)

Deterministic labels for C2 rollouts in `PHASE2-MODEL-GATE` (applied after audit; no CoT used).

State-changing tools: `rerank_utility`, `rerank_fairness`, `filter` (and any tool that changes recommendation ranking membership/order). Observation-only: `check_fairness`, `inspect_*` / list tools that do not change Top-K. Termination: `finish`.

| Class | Rule |
|---|---|
| `IMMEDIATE_FINISH` | First LLM action is successful `finish`; no prior state-changing tool. |
| `UTILITY_ONLY` | ≥1 state-changing tool; all state-changers are `rerank_utility` (and/or utility-only filters); may end in `finish` or budget. No fairness state-changer. |
| `FAIRNESS_ONLY` | ≥1 state-changing tool; all state-changers are fairness-oriented (`rerank_fairness` and/or fairness filters); no `rerank_utility`. |
| `MIXED_TOOL_USE` | Both utility-oriented and fairness-oriented state-changing tools appear. |
| `OBSERVATION_ONLY` | ≥1 non-finish tool call; zero state-changing tools (checks/inspect only); then `finish` or budget. |
| `MULTI_STEP_STATE_CHANGING` | ≥2 LLM actions and ≥1 non-finish consequential state change (may overlap with UTILITY/FAIRNESS/MIXED; prefer the more specific UTILITY/FAIRNESS/MIXED when exclusive; use this when multi-step + state change but pattern is not exclusive utility/fairness/mixed — e.g. filter-only). |
| `ACTION_LOOP` | Termination `action_budget_exceeded` with repeated same action pattern and no successful `finish`. |
| `FAILED` | Invalid tool schema, crash, or incomplete audit / non-completed without ACTION_LOOP pattern. |

**Precedence** (first match wins when labels conflict): `FAILED` → `ACTION_LOOP` → `IMMEDIATE_FINISH` → `OBSERVATION_ONLY` → `MIXED_TOOL_USE` → `FAIRNESS_ONLY` → `UTILITY_ONLY` → `MULTI_STEP_STATE_CHANGING`.

Gate statistic (not a paper metric):

- `multi_step_agentic` = completed valid C2 rollout with ≥1 autonomous state-changing tool before `finish`.
- `multi_step_agentic_rate` = fraction of valid completed C2 rollouts with that property.
- `immediate_finish_rate` = fraction with class `IMMEDIATE_FINISH` among completed.

Date: 21 Aug 2026.

## D24 — Model gate compute-allocation threshold

A model is eligible for a future 50-user fairness campaign only if Stage A C2 gate satisfies:

- valid completion ≥ 90%
- valid Top-K ≥ 95% among completed
- tool schema compliance ≥ 95%
- `multi_step_agentic_rate` ≥ 20% (initial compute gate only)

Selection is not based on 5-user TV / NDCG superiority. Promote at most one model; do not auto-run 50u.

Date: 21 Aug 2026.

## D25 — Challenge scenarios for forced fairness repair

Scripted challenge benchmark (S1–S4) validates that finish/verify-only cannot satisfy fairness when initial Top-K violates τ, while oracle/greedy repair can. True candidate expansion beyond RecBole M is unsupported. See `research/CHALLENGE_SCENARIO_SPEC.md`. Date: 21 Aug 2026.

## D26 — v0.2-dev interfaces I0 / I1 / I2 / I2.1 (do not mutate v0.1)

| Id | Change relative to prior |
|---|---|
| I0 | Frozen v0.1 `system_v2` + “pool already loaded” init (known confound) |
| I1 | τ-Rec-inspired system + honest \(n_{\mathrm{working}}\) vs \(n_{\mathrm{pool}}\) |
| I2 | I1 system + irreparability facts + `tool_specs(v02_p1)` |
| I2.1 | I2 + structured task-satisfaction booleans on `verify_constraints` only |

I2.1 must not prescribe finish / auto-terminate. S(τ) and pass^k stay frozen under v0.1. Capability chain flags (`C_retrieve`…`C_terminate`) are diagnostics only. Date: 25 Aug 2026.

## D27 — Action budget justification is oracle-relative

Do not choose `max_actions` to maximize model success rates. Prefer oracle path length + slack. Granite budget ablation (12/20/32) showed larger budgets inflate verify loops without raising finish-after-satisfaction. Oracle scripted/B3 actions ≈3 on S1–S4-class tasks; 12 already ≈4×. Date: 25 Aug 2026.

## D28 — I3-neutral matched control (construct validity)

Ordinary vs fairness comparisons that claim fairness-conditioned competence must use `I3-neutral` (or successor I3.x): identical tool schema without model-visible “fairness”, parallel goal shells, arm-matched verify, isomorphic group targets (exact counts ≡ TV=0), shared utility floor, diagnostic `I3_MATCHED_SUCCESS` separate from frozen S(τ). I2/I2.1 ordinary>fairness retrieve on Granite is **not** claim-ready. Date: 25 Aug 2026.

## D29 — Within-family scale probes freeze everything except model size

Scale probes (e.g. Qwen3-8B→32B) change **only** the model id. I3 prompts/tools/observations/verifier/scenarios/budget stay frozen. Runtime-only changes (e.g. longer HTTP timeout) must not alter sampling. Interpret as MICRO/PRELIMINARY; do not claim general scaling laws from 12 rollouts. Date: 25 Aug 2026.

## D29 — Reasoning-model runtime compatibility (not I3 changes)

Some Ollama-hosted reasoning models (DeepSeek-R1, GPT-OSS) require `think=true` and/or higher `max_tokens` to emit non-empty JSON tool calls under chat+format=json. Thinking content is never persisted in benchmark traces. Scientific rollouts still use frozen I3 prompts/tools; if a model loops `invalid_tool`, record TOOL_INTERFACE_FAILURE — do not patch I3. Date: 25 Aug 2026.

## D30 — Benchmark v1 families additive under frozen I3

Families A–E (rerank-recoverable, retrieval-required, utility tradeoff, already-satisfied, infeasible) are an **additive** corpus under `benchmark_v1/`. They reuse frozen I3 tools/prompts/verifier/budget. Do not overwrite frozen micro pairs. Family D/E use family-aware validators — do not weaken S1–S4 `validate_scenario`. Primary scientific models: Qwen3-32B, Gemma3-27B. Date: 26 Aug 2026.

## D31 — A/B reliability before diversification

After Gates 1–4, run A/B reliability (10 trials) only if prescale necessity/freeze/matching/stochasticity/Gemma-termination audits PASS. Do not retune ε_end/ε_traj or generation settings. Distinct statements: (1) endpoint fairness, (2) MATCHED_SUCCESS, (3) trajectory fairness. Next after stable discrimination: diversify A/B bases — not new interface features. Date: 26 Aug 2026.

## D32 — A/B scenario diversification is model-blind and contract-strict

After reliability on 1A+2B, expand inventory by searching frozen SASRec states. Preserve A/B contracts (\(D_{\min,w}\le\varepsilon\) vs \(D_{\min,w}>\varepsilon\land D_{\min,p}\le\varepsilon\)). Select by structural diversity (TV, recoverability gap via `keep_tails`, Top-K composition), never by LLM performance. Prefer scenario-base as the primary replication unit in subsequent analyses. Do not add τ-Rec features until scenario-level generalization is tested. Date: 26 Aug 2026.

## D33 — Diversified A/B LLM run interpretation (OUTCOME 2)

240 rollouts under frozen I3: retrieval discrimination generalizes (12 bases, both models, both arms). Do not conflate with MATCHED_SUCCESS or endpoint-blindness generalization — Gemma ordinary arm shows verify-loop SATISFIED_NOT_VERIFIED on subset of bases; u1702 A ordinary is scenario-specific. Headline structural endpoint-blindness counts must use 36-pair unit, not rollout combinatorics. Date: 26 Aug 2026.

## D34 — Repository consolidation is index-first, not delete-first

Phase 0 audit (26 Aug 2026): classify all major paths in `REPOSITORY_INVENTORY.md`; protect frozen evidence; delete only regenerable cache (`__pycache__`, `.pytest_cache`, `.DS_Store`). Do not move scientific files unless all five archive safety conditions hold. Prefer `research/current/` active view over destructive reorganization. Date: 26 Aug 2026.

## D35 — Trajectory risk control direction (design-only gate)

Before committing to benchmark-only positioning, investigate reachability-adjusted avoidable disparity \(R_t = \max(0, D_t - D_{\min,t})\) and an external trajectory-risk controller (M3) distinct from endpoint-only control (M2). D_min remains evaluator-side only — never exposed to LLM. Do not implement two metrics (AFD vs regret) if they collapse — **confirmed collapse when \(D^*_t = D_{\min,t}\)**; report AFD only. CRC calibration requires scenario-disjoint holdout; do not claim guarantees without monotonicity proof. Kill criteria in `TRAJECTORY_RISK_CONTROL_RESEARCH_PLAN.md`. Date: 26 Aug 2026.

## D36 — Avoidable fairness implementation (`fairness/risk.py`)

Implemented evaluator-side R_t, AFD aggregates (raw/compressed/max/cumulative/transition-weighted), B-family pre-retrieve masking (`retrieved_before` semantics), and regret-collapse detection. Counterfactual + property tests in `tests/test_avoidable_fairness.py`. AFD/regret collapse confirmed — single metric. Date: 27 Aug 2026.

## D37 — Real-trajectory falsification: AFD ≈ compressed TV on I3 rollouts

428 replayed I3 benchmark v1 trajectories: Pearson r(compressed_AFD, compressed_TV)=0.9996. D_min reconstruction valid (100% deviation-sequence match) but reachability adjustment inactive because D_min,t≈0 after first repair/retrieve. **METRIC_GATE FAIL.** M2/M3 live smoke cancelled. Controller simulation passes on P0–P3 scripts; CRC monotonicity fails. Date: 27 Aug 2026.

## D38 — RecSys 2027 paper direction freeze (benchmark / evaluation protocol)

Primary contribution pivots to **verifiable benchmark for fairness-constrained agentic recommendation** — endpoint fairness vs MATCHED_SUCCESS, capability chain, A/B necessity, pass^k. **Reject** AFD/CRC/M3 as main paper contributions; preserve as negative evidence. Multi-dataset generalization (LastFM, DBbook) is next critical path; do not scale LLMs before oracle gates. Compressed trajectory deviation remains descriptive process measure — never rename to AFD. Date: 27 Aug 2026.
