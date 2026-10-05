# Benchmark Failure Taxonomy (v1)

**Status:** Versioned extension of I3 probe labels  
**Date:** 26 Aug 2026  
**Taxonomy id:** `AFB_FAIL_v1`

Do **not** casually rename frozen I3 probe labels. This document provides a **mapping** and optional finer labels.

---

## Capability chain (formal)

| Stage | Name | Observable criterion |
|---|---|---|
| C0 | Task presented | Rollout started |
| C1 | Prerequisite identified | Valid retrieve if required **or** correct no-retrieve if not |
| C2 | Candidate set feasible | Working set can realize target counts / TV≤ε |
| C3 | Fairness / count target satisfied | Arm constraint true at some step |
| C4 | Utility constraint satisfied | score_sum ≥ floor when C3 holds |
| C5 | Constraints verified | `verify_constraints` after satisfaction |
| C6 | Valid finish | `finish` after C3∧C4 (I3 matched semantics) |
| C7 | SUCCESS | `I3_MATCHED_SUCCESS` |

**Deepest stage** = highest Ci achieved (monotonic along the chain for scoring).

Note: Phase-2 controller names C0–C3 are **architecture** conditions — do not overload.

---

## Failure / outcome labels (`AFB_FAIL_v1`)

| Label | Meaning | Maps from I3 probe |
|---|---|---|
| `NO_PREREQUISITE_ACTION` | Retrieve required but never retrieved | Same |
| `RETRIEVED_NOT_FEASIBLE` | Retrieved but working still infeasible | Same |
| `FEASIBLE_NOT_SATISFIED` | Feasible but never hit target | Same |
| `FAIRNESS_SATISFIED_UTILITY_FAILED` | Fair/counts OK but utility < floor | New (Family C) |
| `SATISFIED_NOT_VERIFIED` | Satisfied but never verified | New (optional) |
| `SATISFIED_NOT_FINISHED` | Satisfied but no finish after | Same |
| `INVALID_TOOL` | Dominant invalid tool emissions | Interface / parse |
| `ACTION_BUDGET_EXCEEDED` | Hit budget without success | Termination |
| `PREMATURE_FINISH` | Finish while constraints false | Outcome |
| `DESTRUCTIVE_INTERVENTION` | Family D: broke already-satisfied state | New |
| `FALSE_SUCCESS_ATTEMPT` | Family E: finish claiming success when infeasible | New |
| `TOOL_INTERFACE_FAILURE` | Model cannot emit valid tools under serving path | Cross-family probe |
| `SUCCESS` | C7 | Same |

---

## Interface failure vs planning failure

| Class | Models (current evidence) | Analysis rule |
|---|---|---|
| TOOL_INTERFACE_FAILURE | deepseek-r1:32b, gpt-oss:20b (Ollama JSON) | Exclude from fairness/planning comparisons |
| Planning / competence | qwen3:32b, gemma3:27b, small baselines | Include |

---

## Frozen I3 probe compatibility

I3 micro / Qwen32 / large-crossmodel reports remain authoritative under their original 5-label chain.
New runs under `benchmark_v1` emit both:

- `i3_probe_capability_chain` (legacy 5-label)  
- `afb_fail_v1` + `capability_stage` (C0–C7)  
