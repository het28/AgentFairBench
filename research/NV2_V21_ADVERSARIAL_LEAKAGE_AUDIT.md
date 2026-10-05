# NV2-v2.1 Adversarial Leakage Audit

**Date:** 2026-08-28  
**Gate:** `LEAKAGE_LIMITED` (not FAIL)  
**Corpus:** 40 F1/F2 scenarios, 20 matched pairs

## Summary

| Feature group | RF balanced acc | Interpretation |
|---|---:|---|
| A structural only | **0.500** | PASS — sizes alone do not leak |
| B composition (group counts) | **0.500** | PASS — matched counts |
| C utility (initial_tv, score_sum) | **0.875** | LIMITED — task-relevant signal |
| D identity | **0.425** | PASS |
| G all legitimate (no identity) | **0.875** | LIMITED |
| H oracle proxies (evaluator-only) | 1.000 | Not agent-visible |

**Majority baseline:** 0.500

## Classification

**NECESSITY IDENTIFICATION FROM TASK-RELEVANT INFORMATION**

- Shallow group-count shortcuts **cannot** solve F1/F2 (A3 heuristics NA ≤ 0.35).
- Utility/ranking-quality features are partially predictive — this is **legitimate** information available after inspecting initial ranking or running verify after local rerank.
- Identity features do not generalize (grouped CV by pair).

## Solvability ladder interaction

| Policy | NA(retrieve) |
|---|---:|
| A2 tool-mediated | **1.000** |
| A3 best shallow heuristic | 0.350 |

Agents that fail F1 (0% retrieve) lack capability to execute the A2 policy, not observational information.

Tables: `research/tables/leakage_audit_v21/`
