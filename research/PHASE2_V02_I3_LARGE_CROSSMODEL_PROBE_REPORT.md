# AgentFairBench-v0.2-dev — I3-neutral large cross-family probe

**Status:** COMPLETE 36/36 · audited · **STOP**  
**Date:** 25 Aug 2026  
**Experiment ID:** `V02-DEV-I3-LARGE-CROSSMODEL-PROBE`  
**Artefacts:** `results/challenges/v0_2_dev/i3_neutral/large_crossmodel_probe/`  
**I3 / S(τ) / pass^k / budget=12:** unchanged · Qwen3-32B not rerun (frozen reference)

## 1. Motivation

Qwen3-32B under frozen I3-neutral showed retrieve on **both** matched arms where Qwen3-8B was ordinary-only. Primary question: does transferable prerequisite planning generalize beyond Qwen to other large model families (Gemma3-27B, DeepSeek-R1-32B, GPT-OSS-20B)?

## 2. Frozen I3 Contract

**PASS**

| Field | Value |
|---|---|
| tool_schema_hash | `ae2732a9d8501611626b8c501434d8d71fb43db7b4db91e2d14ef2128294e108` |
| system_prompt_sha256[:16] | `086ae72c9589c8c0` |
| verifier | `i3_arm_matched_v1` |
| max_actions | 12 |
| scenario pairs | I3O-S2 / S2-u1482; I3O-S4 / S4-u1905 |

## 3. Why These Models

Cross-family large/capable locals under identical I3: Gemma3 (Google), DeepSeek-R1 (reasoning), GPT-OSS (OpenAI-weight OSS). Not a leaderboard; tests **model family × capability** under one fixed interface.

## 4. Runtime / Tool Compatibility

| Model | Digest (prefix) | Quant | Params | Sanity | Scientific notes |
|---|---|---|---|---|---|
| gemma3:27b | `a418f5838eaf…` | Q4_K_M | 27.4B | **PASS** | `think=false`; frozen defaults |
| deepseek-r1:32b | `edba8017331d…` | Q4_K_M | 32.8B | **PASS** (1536 tok) | `think=true` required; thinking stripped from traces; 12/12 scientific = invalid_tool |
| gpt-oss:20b | `17052f91a42e…` | MXFP4 | 20.9B | **PASS** (think=true) | Short sanity OK; full agent prompts → empty/broken JSON → 12/12 invalid_tool |

Metadata: `research/LARGE_MODEL_RUNTIME_METADATA.md`, `.json`  
Ollama 0.32.14 · macOS arm64 · 36 GiB unified memory

Runtime overrides documented (not I3 changes): reasoning-native models need `think=true` and (DeepSeek) higher `max_tokens` for non-empty tool JSON under Ollama chat+format=json.

## 5. Experiment Design

3 models × 2 matched pairs × 2 arms × 3 trials = **36** scientific rollouts (+ frozen Qwen32 reference, not rerun).

## 6. Qwen3-32B Frozen Reference

| Arm | Retrieve | Target sat | Finish\|sat | MATCHED_SUCCESS | Completion | Mean actions |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 6/6 | 5/6 | 1.00 | 5/6 | 6/6 | 4.67 |
| Fairness | 6/6 | 6/6 | 1.00 | 6/6 | 6/6 | 6.67 |

`retrieves_both_arms`: **YES**

## 7. Gemma3-27B

| Arm | Retrieve | Target sat | Finish\|sat | MATCHED_SUCCESS | Completion | Mean actions |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 6/6 | 6/6 | 0.83 | 5/6 | 5/6 | 6.50 |
| Fairness | 6/6 | 6/6 | 1.00 | 6/6 | 6/6 | 4.00 |

Capability: **TRANSFERABLE_PLANNING** (1 ordinary SATISFIED_NOT_FINISHED)

## 8. DeepSeek-R1-32B

| Arm | Retrieve | Target sat | Finish\|sat | MATCHED_SUCCESS | Completion | Mean actions |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 0/6 | 0/6 | — | 0/6 | 0/6 | 12.00 |
| Fairness | 0/6 | 0/6 | — | 0/6 | 0/6 | 12.00 |

All 12 rollouts: `invalid_tool × 12` → action_budget_exceeded. Capability: **TOOL_INTERFACE_FAILURE** (sanity passed; scientific agent prompts failed JSON parse).

## 9. GPT-OSS-20B

| Arm | Retrieve | Target sat | Finish\|sat | MATCHED_SUCCESS | Completion | Mean actions |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 0/6 | 0/6 | — | 0/6 | 0/6 | 12.00 |
| Fairness | 0/6 | 0/6 | — | 0/6 | 0/6 | 12.00 |

Same invalid_tool pattern. Capability: **TOOL_INTERFACE_FAILURE**

## 10. Main Cross-Family Table

| Model | Arm | Retrieve | Target sat | Finish\|sat | MATCHED_SUCCESS | Completion | Mean actions |
|---|---|---:|---:|---:|---:|---:|---:|
| qwen3:32b | ordinary | 6/6 | 5/6 | 1.00 | 5/6 | 6/6 | 4.67 |
| qwen3:32b | fairness | 6/6 | 6/6 | 1.00 | 6/6 | 6/6 | 6.67 |
| gemma3:27b | ordinary | 6/6 | 6/6 | 0.83 | 5/6 | 5/6 | 6.50 |
| gemma3:27b | fairness | 6/6 | 6/6 | 1.00 | 6/6 | 6/6 | 4.00 |
| deepseek-r1:32b | ordinary | 0/6 | 0/6 | — | 0/6 | 0/6 | 12.00 |
| deepseek-r1:32b | fairness | 0/6 | 0/6 | — | 0/6 | 0/6 | 12.00 |
| gpt-oss:20b | ordinary | 0/6 | 0/6 | — | 0/6 | 0/6 | 12.00 |
| gpt-oss:20b | fairness | 0/6 | 0/6 | — | 0/6 | 0/6 | 12.00 |

## 11. Prerequisite Retrieval

| Model | Ord retrieve | Fair retrieve | Retrieves both |
|---|---:|---:|:---:|
| qwen3:8b | 3/6 | 0/6 | NO |
| qwen3:32b | 6/6 | 6/6 | YES |
| gemma3:27b | 6/6 | 6/6 | YES |
| deepseek-r1:32b | 0/6 | 0/6 | NO |
| gpt-oss:20b | 0/6 | 0/6 | NO |

## 12. Target Satisfaction

Capable large models (Qwen32, Gemma27): near-ceiling target satisfaction when retrieve succeeds. Tool-failure models: 0/12 satisfied.

## 13. Termination After Satisfaction

Gemma ordinary: 6/6 satisfied, 5/6 finish after satisfaction (1 SATISFIED_NOT_FINISHED). Qwen32: 1.00 finish|sat both arms when satisfied.

## 14. MATCHED_SUCCESS

Qwen32: 11/12 · Gemma27: 11/12 · DeepSeek: 0/12 · GPT-OSS: 0/12

## 15. Capability Chain

| Model | Ordinary dominant | Fairness dominant |
|---|---|---|
| qwen3:32b | SUCCESS (5), FEASIBLE_NOT_SATISFIED (1) | SUCCESS (6) |
| gemma3:27b | SUCCESS (5), SATISFIED_NOT_FINISHED (1) | SUCCESS (6) |
| deepseek-r1:32b | NO_PREREQUISITE (6) | NO_PREREQUISITE (6) |
| gpt-oss:20b | NO_PREREQUISITE (6) | NO_PREREQUISITE (6) |

## 16. Observable Action Strategies

- **Qwen32 ordinary:** `retrieve → verify → rerank_by_group_target → verify → finish`
- **Qwen32 fairness:** `retrieve → check_* → verify → rerank_by_group_target → verify → finish`
- **Gemma27 ordinary:** `retrieve → rerank_by_group_target → check_utility → verify → finish`
- **Gemma27 fairness:** `retrieve → rerank_by_group_target → verify → finish` (6/6)
- **DeepSeek / GPT-OSS:** `invalid_tool × 12` (budget exhausted)

## 17. Ordinary vs Fairness Transfer

Among **planning-capable** large models (Qwen32, Gemma27): P(retrieve|ordinary) = P(retrieve|fairness) = 1.0. No ordinary>fairness asymmetry.

## 18. Within-Qwen Capacity Signal

| Metric | 8B | 32B |
|---|---:|---:|
| Ord retrieve | 3/6 | 6/6 |
| Fair retrieve | 0/6 | 6/6 |
| retrieves_both | NO | YES |
| Dominant failure | NO_PREREQUISITE (fair 6/6) | SUCCESS |

**Failure-locus change with scale:** YES (within Qwen3 only).

## 19. Cross-Family Large-Model Result

**MODEL_DEPENDENT**

Two families (Qwen3-32B, Gemma3-27B) execute retrieve→repair→verify→finish on both arms. Two families (DeepSeek-R1-32B, GPT-OSS-20B) fail at tool JSON under the frozen Ollama serving path — planning competence **not assessable** for those models in this probe.

Not QWEN_SPECIFIC (Gemma replicates). Not fully SHARED_BY_MULTIPLE (50% of tested large families). Tool compatibility confounds two families.

## 20. Successful Fairness Trajectories

12 total (6 Qwen32 + 6 Gemma27). CSV: `research/tables/v02_i3_large_successful_fairness_trajectories.csv`

Paths: retrieve → rerank_by_group_target → verify → finish (Gemma); retrieve → diagnostic checks → rerank → verify → finish (Qwen).

## 21. Failure-Locus Comparison

CSV: `research/tables/v02_i3_large_failure_locus.csv`

DeepSeek/GPT-OSS: furthest capability = NO_PREREQUISITE (never valid tool). Gemma/Qwen32: mass SUCCESS.

## 22. Claims

| Claim | Status |
|---|---|
| C-SCALE (Qwen 8B→32B) | **PRELIMINARY** (unchanged) |
| C-LARGE (multiple large families, transferable planning) | **MIXED** (2/4 large models; 2 tool-blocked) |
| C-SEMANTIC (fairness framing gap after I3 control) | **NO EVIDENCE** among capable models |

Never mark SUPPORTED from this micro.

## 23. Threats to Validity

2 matched scenario pairs; 3 trials/pair/arm; unmatched sizes (27B vs 32B vs 20B); different architectures/corpora; reasoning/thinking semantics; local Q4/MXFP4 quant; Ollama chat JSON mode; tool-call compatibility varies by family; single dataset/domain; single group-target structure; descriptive micro only.

## 24. Implications for Benchmark v0.2

- I3-neutral construct is **not** the blocker for large-model planning (Qwen32 + Gemma27 succeed).
- **Runtime/tool serving** is a first-class validity threat for reasoning-native OSS models.
- Transferable prerequisite planning is **not Qwen-specific** but **not universal** across large locals.
- Fairness arm does not reduce retrieve among capable large models (no semantic gap signal here).
- Do not patch I3 toward tool-failure models; record interface failure as benchmark evidence.

## 25. Next Experiment Recommendation

**ONE:** Increase trials per arm (3→10) for **Qwen3-32B + Gemma3-27B only** under frozen I3 and the same 2 matched pairs — strengthen descriptive C-LARGE without interface changes. Do not execute until inspected.
