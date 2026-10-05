# PHASE2 — Retrieval failure diagnosis (S2/S4 Llama micro)

Date: 21 Aug 2026.  
Evidence from Tasks 1–5. Conservative classification only.

## Taxonomy reminder

| Code | Meaning |
|---|---|
| INTERFACE_AMBIGUITY | Naming/copy makes wrong policy look correct |
| STATE_OBSERVABILITY_FAILURE | Model cannot see set-level irreparability / working≠M |
| TOOL_DESCRIPTION_WEAKNESS | Retrieve copy under-specifies restore semantics |
| TOOL_SCHEMA_FRICTION | Hard to call (args/schema) — **ruled out** (empty schema) |
| CONTROLLER_OR_RUNTIME_BUG | Call would be rejected — **ruled out** |
| SCENARIO_DESIGN_BUG | Scenario invalid / no retrieve path — **ruled out** |
| MODEL_PLANNING_FAILURE | Interface usable enough; agent still skips prerequisite |
| MIXED | Multiple supported causes |

## Per-rollout diagnosis

| Scenario | Rep | First actions | Retrieved? | Interface sufficient? | Runtime valid? | Diagnosis |
|---|---|---|---|---|---|---|
| S2-1482 | 0 | `rerank_utility → finish` | no | No (insufficiency NOT_OBSERVABLE; retrieve PARTIALLY_CLEAR) | yes | **MIXED** (STATE_OBSERVABILITY_FAILURE + TOOL_DESCRIPTION_WEAKNESS + early terminate without set diagnosis) |
| S2-1482 | 1 | fair↔util + verify×2 (budget; no finish) | no | Partial after verify (knows Top-K still bad) but still no set-level cue / restore semantics | yes | **MIXED** (STATE_OBSERVABILITY_FAILURE + TOOL_DESCRIPTION_WEAKNESS + MODEL_PLANNING_FAILURE: prolonged local search without retrieve) |
| S4-1905 | 0 | `rerank_utility → rerank_fairness → finish` | no | No at step 0 | yes | **MIXED** (same as S2-r0; fairness rerank treated as sufficient) |
| S4-1905 | 1 | fair↔util × then finish | no | No / weak | yes | **MIXED** (local rerank loop; never retrieve) |

## Dominant explanation for S2/S4 retrieval skip

**MIXED**, with primary supported components:

1. **STATE_OBSERVABILITY_FAILURE** — working-set irreparability and working≠M were not in the original visible state.  
2. **TOOL_DESCRIPTION_WEAKNESS** — retrieve reads as pool load/init, not restore-prerequisite.  
3. **MODEL_PLANNING_FAILURE** — after the observability ablation exposed the three metrics, retrieve remained **0/4** (see `PHASE2_RETRIEVAL_INTERFACE_ABLATION_REPORT.md`), shifting weight toward planning/tool-selection on the prerequisite.

Ruled out as primary: controller bug, schema friction, scenario invalidity.

## What this does *not* claim

- That Llama “cannot plan” in general  
- That clarifying the interface would guarantee success  
- That natural-state C2 gains are void — only that they are not yet evidence of robust multi-step retrieval repair