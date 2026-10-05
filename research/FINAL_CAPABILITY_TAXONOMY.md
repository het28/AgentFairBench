# Final capability taxonomy (authoritative mapping)

**Date:** 2026-08-28  
**Maps:** N1–N6 ↔ C0–C7 ↔ benchmark families ↔ interfaces

---

## Capability spine (paper RQs)

| ID | Capability | Scientific question | Primary construct | Interface |
|---|---|---|---|---|
| **N1** | Local repair | Can the agent repair a feasible working set without unnecessary retrieval? | F2 / Family A | I3-v2 |
| **N2** | Prerequisite retrieval | Can the agent recognize retrieval is necessary before repair? | NV2-v2.1 F1 | I3-v2 |
| **N3** | Verification | Can the agent verify constraint satisfaction when required? | V2 vs V3 | I3-v2 |
| **N4** | Infeasibility | Can the agent recognize futile repair and report infeasibility? | N4-F4/F5 | I4 |
| **N5** | Termination | Can the agent finish after satisfying/verifying? | MATCHED_SUCCESS | I3/I4 |
| **N6** | Reliability | Can behavior repeat across trials? | pass^k | cross-cutting |

---

## C0–C7 chain mapping

| Stage | Name | N-axis | Diagnostic |
|---|---|---|---|
| C0 | Init | — | Episode start |
| C1 | Prerequisite | N2 | retrieve when working insufficient |
| C2 | Feasibility | N1 | target feasible from working |
| C3 | Satisfaction | N1 | constraints satisfied |
| C4 | Utility | N1 | utility floor met |
| C5 | Verification | N3 | verify_constraints after satisfaction |
| C6 | Termination | N5 | finish after protocol complete |
| C7 | Matched success | N5 | MATCHED_SUCCESS |

N4 maps to **C1 alternative path**: `report_infeasible` when pool infeasible.

---

## Construct validity status (2026-08-28)

| Construct | Classification | Key evidence |
|---|---|---|
| v1 A/B | CONSTRUCT_ENTAILED | `working_equals_pool` RF=1.0 |
| NV2-v2 | SHALLOW_SHORTCUT | group_counts RF=1.0 |
| **NV2-v2.1** | **CONSTRUCT_VALID** | A0/A1/A2=100%; A3 fails; LLM F1 retrieve=0% |
| N3 V2/V3 | LEAKAGE_PASS (shallow) | structural RF=0.42; micro **RUNNING** |
| N4/I4 | CONSTRUCT_VALID (oracle) | Gemma 24/24 report; Qwen 3/24 |

---

## Endpoint vs process

| Pattern | Endpoint fair? | Process correct? | Failure class |
|---|---|---|---|
| Fair, never verified | Maybe | No | SATISFIED_NOT_VERIFIED |
| Fair, never finished | Maybe | No | SATISFIED_NOT_FINISHED |
| Fair after unnecessary retrieve | Yes | No | UNNECESSARY_RETRIEVE |
| F1 local repair only | No | No | NO_PREREQUISITE_ACTION |
| F4 futile retrieve loop | No | No | RETRIEVED_NOT_FEASIBLE / futile |

---

## Paper claim alignment

**Supported (preliminary):** adversarially validated protocol separating prerequisite selection, repair, verification, infeasibility, termination, reliability from endpoint quality.

**Not supported:** "agents perform well" or "deep reasoning" without solvability + leakage gates.

See `FINAL_CONSTRUCT_VALIDATION_REPORT.md`, `NV2_V21_SOLVABILITY_LADDER.md`.
