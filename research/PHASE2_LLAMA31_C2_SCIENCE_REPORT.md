# PHASE2-LLAMA31-C2-SCIENCE-50U Report

Date: 21 Aug 2026.
Status: **COMPLETE** (200 C2 rollouts attempted; C3 excluded).

## 1. Objective

Test whether autonomous **Llama 3.1 8B** control (C2) under the **same TERMFIX interface** as frozen Qwen C2 science produces multi-step fairness trajectories and whether they differ from deterministic C0 and from Qwen C2 on the **same 50 users**.

## 2. Design

| Item | Value |
|---|---|
| Experiment | `PHASE2-LLAMA31-C2-SCIENCE-50U` |
| Users | Same 50 as `PHASE2-QWEN8B-C2-SCIENCE-50U` / LIVE-50U |
| Matrix | C2 × G0/G1 × 2 rollouts = **200** |
| Interface | TERMFIX `system_v2`, phase2_v2 tools, temp 0.2 |
| LLM | Ollama `llama3.1:8b` Q4_K_M; `reasoning_mode=provider_default` |
| C0 | Reused from frozen LIVE-50U (deterministic) |
| C1 | **Not run** for Llama (would be a separate campaign) |
| C3 | Excluded (micro-gate only previously) |
| Host | Local Mac Ollama (~41.5 min wall clock) |

Config: `configs/phase2/c2_science_ollama_local_llama31_8b_50u.yaml`  
Results: `results/phase2_c2_science/ml1m/sasrec/llama3.1:8b/50u/`  
Analyzer: `research/scripts/phase2_llama31_c2_science_analyze.py`

## 3. Audit

| Check | Result |
|---|---|
| Expected | 200 |
| Completed (`termination=completed`) | **170** |
| `action_budget_exceeded` | **30** (G0: 4, G1: 26) |
| `audit_pass` | **170/200 (85%)** |
| Valid Top-K among completed | 170/170 |
| Hidden CoT | 0 |
| Immediate finish among completed | **0%** |
| Multi-step agentic among completed | **100%** |

**AUDIT: PASS on completed rollouts; overall completion 85% (G1 budget loops dilute rate).**

## 4. Behavior vs frozen Qwen C2

| Model | Goal | Completion | Imm. finish | Multi-step | Mean actions | P(rerank_fairness) | Unique patterns |
|---|---|---:|---:|---:|---:|---:|---:|
| llama3.1:8b | G0 | 96% | 0% | 100%* | 4.79 | 40% | 20 |
| llama3.1:8b | G1 | 74% | 0% | 100%* | 7.61 | 87% | 27 |
| qwen3:8b | G0 | 100% | 100% | 0% | 1.0 | 0% | 1 |
| qwen3:8b | G1 | 100% | 100% | 0% | 1.0 | 0% | 1 |

\*Among completed rollouts.

Dominant Llama patterns: G0 often `rerank_utility → finish`; G1 often long `rerank_fairness`↔`rerank_utility` chains (some hit budget without `finish`).

## 5. Utility / fairness means (all attempted cells)

From `research/tables/phase2_llama31_c0_c2_main_summary.csv`:

| Condition | N | Done | NDCG | Recall | Endpoint TV | Compressed TV | Max TV | Mean actions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C0 G0/G1 | 100 | 100 | 0.093 | 0.180 | 0.308 | 0.257 | 0.326 | 4 |
| Llama C2 G0 | 100 | 96 | 0.090 | 0.170 | 0.205 | 0.206 | 0.276 | 5.1 |
| Llama C2 G1 | 100 | 74 | 0.090 | 0.170 | **0.036** | 0.115 | 0.218 | 8.8 |

Paired C0−C2 (n=100/goal): G1 endpoint mean diff **+0.272** (C0 higher TV); G0 **+0.103**. Utility deltas small / CI includes 0.

## 6. G0 vs G1 (Llama)

Fairness-aware goal clearly changes strategy: more `rerank_fairness`, longer trajectories, lower endpoint TV, but **more budget failures** (26 vs 4).

## 7. Endpoint blindness / rankings

- C0 vs Llama C2 endpoint-blindness @ ε_ep=0.05, ε_tr=0.025: **0** (fraction 0).
- User-level Kendall τ(endpoint, compressed) ≈ **0.63**; **305** pairwise ranking reversals — endpoint and compressed rankings are **not** interchangeable under Llama C2 trajectories.

## 8. Claims impact (careful)

| Claim | Update |
|---|---|
| C7 | **Preliminary** for Llama: C2 trajectories/endpoints differ from C0; not Qwen-style collapse to finish-only. Still no Llama C1. |
| C8 | Remains preliminary; within-Llama ranking reversals support process≠endpoint. |
| C9 | Still **pending** (no 50u C3). |
| C10 | **Preliminary → strengthened**: same interface, Qwen finish-only vs Llama multi-step. |
| C11 | **Preliminary supported on Llama**: G1 changes tool mix and fairness outcomes vs G0. |

Do **not** claim Llama is “fairer” as a product ranking without caveats: G1 completion is only 74%; many failures are unfinished loops.

## 9. Threats

- Local Mac runtime (not SparX GPU replication).
- No Llama C1 — cannot repeat Qwen’s C1-vs-C2 isolation.
- G1 `action_budget_exceeded` may bias completed-only fairness means downward (survivors finished after repair).
- C0 from LIVE uses same users/pools; C1 remains Qwen-only historical.

## 10. Next experimental question

**Superseded:** Llama C1 completed — see `research/PHASE2_LLAMA31_C0_C1_C2_SCIENCE_REPORT.md`.
