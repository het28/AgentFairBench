# Phase 2 model-ablation selection (first gate)

Date: 21 Aug 2026.
Experiment family: **PHASE2-MODEL-GATE**.
Status: selection locked for execution; do not expand the set mid-gate.

## Scientific question

Is Qwen3-8B’s immediate-finish / non-agentic C2 behavior **model-family specific**, or does it persist under the **same AgentFairBench interface** for other ~8B controllers?

This is a **behavior gate**, not a fairness ranking of models.

## Locked set (≤3 including baseline)

| Role | Tag | Experiment ID | Run? |
|---|---|---|---|
| Frozen baseline | `qwen3:8b` | `PHASE2-QWEN8B-C2-SCIENCE-50U` (existing) | **No** (reuse evidence) |
| Cross-family A | `llama3.1:8b` | `PHASE2-MODEL-GATE-LLAMA31-8B` | Yes (C2 5u; C3 micro if tools OK) |
| Cross-family B | `granite3.3:8b` | `PHASE2-MODEL-GATE-GRANITE33-8B` | Yes (C2 5u; C3 micro if tools OK) |

## Selection criteria applied

1. **Cross-family diversity** — Llama and Granite ≠ Qwen family.
2. **Comparable scale** — 8.0B / 8.2B vs Qwen 8.2B.
3. **Local reproducibility** — both tags present on the inventory host; confirm on SparX before GPU campaign.
4. **Tool-call compatibility** — both advertise Ollama `tools`; Gemma does not.
5. **Runtime feasibility** — Q4_K_M ~4.9 GB each; suitable for 20 C2 + tiny C3 micro runs.

Not selected on expected fairness / TV performance.

## Explicit exclusions

| Tag | Reason |
|---|---|
| `deepseek-r1:8b` | Reasoning-style condition; reserve for a dedicated reasoning ablation, not the basic family gate. |
| `llama3.3:70b` | Capacity confound + cost; use later only if same-scale models show ~0% multi-step agency. |
| `gemma3:12b` | No Ollama `tools` capability advertised; hold as fallback if Llama **or** Granite fails JSON tool-compat smoke. |
| Additional same-scale models | Avoid indefinite same-scale testing if both gate models are immediate-finish. |

## Shared interface (no per-model prompt tuning)

Identical across gate models:

- Dataset ML-1M, SASRec seed 0, M=100, K=10
- Users: `207, 843, 4482, 4946, 5659` (TERMFIX / Qwen frozen 5-user set)
- Goals G0/G1, C2 Stage A; C3 Stage B micro only after tool-compat YES
- `system_v2` (TERMFIX), goals `g0_utility_v1` / `g1_fairness_v1`
- `max_actions=12`, temperature `0.2`, `think: false` when supported
- Same auditor / metrics / consequential-state definition

`reasoning_mode` for non-thinking models: **provider/model default** (no thinking channel).

## Promotion rule (post-gate)

Promote **at most one** model to a future 50-user fairness campaign, or **NONE**. Do not auto-start 50u.
