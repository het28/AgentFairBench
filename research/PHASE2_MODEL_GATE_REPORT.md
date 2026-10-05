# PHASE2 Model Gate Report

Date: 21 Aug 2026.
Experiment family: `PHASE2-MODEL-GATE`.
Interface: **TERMFIX `system_v2`** (same as Qwen C2 science). Sampling: temperature `0.2`, `think: false` when supported; `reasoning_mode = provider_default` for non-thinking models.
Host: local Mac Ollama (SparX SSH unreachable from agent). Do not treat as SparX GPU replication until re-run there.

## 1. Motivation

Frozen Qwen3-8B C2 science showed **immediate finish** on every successful rollout (C2 ≡ C0; G0 ≡ G1). The gate asks whether that absence of multi-step autonomous tool use is **Qwen-specific** or persists across families under the **same** AgentFairBench interface.

## 2. Frozen Qwen3-8B baseline

- C2-SCIENCE-50U: 200/200 complete; always single `finish`.
- `immediate_finish_rate ≈ 100%`, `multi_step_agentic_rate ≈ 0%`.
- C3: **NO_ADAPTATION** (same-state refinish); frozen / unresolved.
- Not rerun for this gate.

## 3. Model selection

Locked set (see `research/PHASE2_MODEL_ABLATION_SELECTION.md`):

| Role | Tag |
|---|---|
| Frozen baseline | `qwen3:8b` |
| Gate A | `llama3.1:8b` |
| Gate B | `granite3.3:8b` |

Excluded: `deepseek-r1:8b` (reasoning ablation later); `llama3.3:70b` (capacity later); `gemma3:12b` (no Ollama `tools` capability; fallback only).

## 4. Runtime and tool compatibility

| Model | Tool compatible | Notes |
|---|---|---|
| `llama3.1:8b` | **YES** | finish → check_fairness → continue → finish |
| `granite3.3:8b` | **YES** | same; one step omitted empty `arguments` but valid |

Artefact: `research/tables/phase2_model_gate_tool_compat.json`.

## 5. C2 agenticity gate

Users: `207, 843, 4482, 4946, 5659`. Design: 5u × G0/G1 × 2 rollouts = 20 C2 / model.

| Model | Goal | Exp | Done | Comp% | Imm. finish | Multi-step agentic | Mean actions | Mean consec. states | Fairness-tool rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| llama3.1:8b | G0 | 10 | 10 | 100% | 0% | **100%** | 4.0 | 2.4 | 40% |
| llama3.1:8b | G1 | 10 | 9 | 90% | 0% | **100%** | 8.9 | 2.9 | 89% |
| granite3.3:8b | G0 | 10 | 10 | 100% | 10% | **90%** | 1.9 | 2.0 | 0% |
| granite3.3:8b | G1 | 10 | 10 | 100% | 0% | **40%** | 4.4 | 2.0 | 50% |

Overall completed multi-step agentic rates: Llama **100%** (of 19 completed); Granite **65%** (of 20). Both ≥ 20% compute gate. Valid Top-K among completed: **100%**. Schema compliance: **100%**.

## 6. G0 vs G1 behavioral sensitivity

- **Llama:** G1 raises fairness-tool use 40%→89%, mean actions 4.0→8.9, more `MIXED_TOOL_USE`.
- **Granite:** G1 shifts from utility rerank toward `check_fairness` observation (50% fairness-tool; multi-step drops as OBSERVATION_ONLY rises).
- **Qwen (frozen):** no G0/G1 tool divergence on successful C2.

Fairness-aware goals **do** change autonomous behavior for both gate models (unlike Qwen C2 science).

## 7. Trajectory structure

Llama uses longer mixed utility/fairness rerank sequences; one G1 rollout hit `ACTION_LOOP` (budget). Granite often `rerank_utility`→`finish` under G0; under G1 often inspect then finish without state change.

## 8. C3 adaptation micro-gate

Users 207, 843; C3 × G0/G1 × 2 rollouts = 8 / model. TERMFIX interface (no per-model C3 patch).

| Model | Rejects | Same-state refinish (sum) | Post-rej. state-change rate | Successful repairs | Dominant rejected class |
|---|---:|---:|---:|---:|---|
| llama3.1:8b | 3 | high on 843 | 1/3 | 1/3 | mostly NO_ADAPTATION; **1 SUCCESSFUL_REPAIR** (207 G0 r1) |
| granite3.3:8b | 8 | high on 843 | 2/8 | 2/8 | mostly NO_ADAPTATION; **2 SUCCESSFUL_REPAIR** (207 G1) |
| qwen3:8b (frozen) | — | — | 0 | 0 | NO_ADAPTATION |

Preliminary: some non-Qwen rollouts **do** change state after rejection — differs from frozen Qwen. Too small for C9 support.

## 9. Cross-model comparison (behavior only)

| Model | C2 completion | Imm. finish | Multi-step | Mean actions | G1 fairness tools | C3 post-rej. SC | C3 repair |
|---|---:|---:|---:|---:|---:|---:|---:|
| qwen3:8b | 1.00 | 1.00 | 0.00 | 1.0 | 0.00 | 0.00 | 0.00 |
| llama3.1:8b | 0.95 | 0.00 | 1.00 | 6.3 | 0.89 | 0.33 | 0.33 |
| granite3.3:8b | 1.00 | 0.05 | 0.65 | 3.2 | 0.50 | 0.25 | 0.25 |

Do **not** claim fairness superiority from 5 users.

## 10. Does model choice affect agentic behavior?

**YES.** Qwen immediate-finish vs Llama/Granite multi-step tool use under identical TERMFIX C2.

## 11. Benchmark task-difficulty assessment

**PARTIALLY.** Clean ML-1M/SASRec is easy enough that Qwen rationally finishes immediately, yet Llama/Granite still choose tools. Incentive to act is weak but not zero for all families. Challenge scenarios (forced unfairness / repair) remain a design option — not implemented here.

## 12. Model promotion decision

**PROMOTE TO 50U: `llama3.1:8b`**

Reasons:

1. Completes ≥90% with 100% valid Top-K / schema compliance.
2. `multi_step_agentic_rate = 100%` among completed (≫ 20% gate).
3. Clear G0/G1 strategy shift (fairness tools, longer trajectories).
4. Strongest behavioral contrast to frozen Qwen.
5. At least one C3 successful repair in the micro-gate (preliminary only).

**Do not execute the 50-user campaign in this phase.**

Granite also passes the compute gate; promote at most one → Llama.

## 13. Next experimental question

Run **`PHASE2-MODEL-GATE` → official 50-user C2 fairness science for `llama3.1:8b`** under the frozen TERMFIX interface (reuse design of Qwen C2-SCIENCE-50U), without expanding C3 to 50u yet.

## Artefacts

- Results: `results/phase2_model_gate/`
- Tables: `research/tables/phase2_model_gate_*.csv`
- Inventory / selection: `research/PHASE2_MODEL_RUNTIME_INVENTORY.md`, `research/PHASE2_MODEL_ABLATION_SELECTION.md`
