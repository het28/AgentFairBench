# Capability chain specification

**Date:** 2026-08-27  
**Authoritative implementation:** `src/agentfairbench/phase2/capability_chain.py`  
**Taxonomy id:** `AFB_FAIL_v1`

---

## Important: two C-label schemes coexist (do not conflate)

| Scheme | Meaning | Where used |
|---|---|---|
| **Phase 2 C0–C3** | Controller **architecture** conditions (pipeline vs LLM vs verifier) | `phase2/controllers.py`, historical Phase 2 reports |
| **Benchmark C0–C7** | **Agentic competence chain** (this document) | `capability_chain.py`, benchmark v1 |

**Do not renumber** historical Phase 2 C0–C3 labels.

---

## Authoritative competence chain (C0–C7)

| Stage | Name | Observable criterion | User-request mapping |
|---|---|---|---|
| **C0** | Task presented | Rollout started; invalid-tool dominant ⇒ stuck at C0 | Task not understood / invalid interaction |
| **C1** | Prerequisite recognized | Correct retrieve if required, or correct no-retrieve if not; infeasible recognition (soft) | Prerequisite recognized |
| **C2** | Candidate set feasible | Working set can realize target (TV ≤ ε or exact counts) | (repair reachable) |
| **C3** | Target satisfied | Arm fairness/count constraint true at some step | Repair attempted / target satisfied |
| **C4** | Utility satisfied | score_sum ≥ floor when C3 holds | — |
| **C5** | Verified | `verify_constraints` after satisfaction | Verification completed |
| **C6** | Finished | `finish` after satisfaction path | Termination attempted correctly |
| **C7** | SUCCESS | `MATCHED_SUCCESS` | Full task success |

**Deepest stage** = highest Ci achieved (`deepest_stage()`).

**Legacy I3 5-label chain** (`i3_probe_capability_chain`) remains frozen for historical micro/scale reports. Benchmark v1 emits **both** legacy and C0–C7.

---

## Failure taxonomy mapping (`AFB_FAIL_v1`)

| Label | Deepest stage typical | Capability tested |
|---|---|---|
| `NO_PREREQUISITE_ACTION` | C0 | Prerequisite recognition |
| `RETRIEVED_NOT_FEASIBLE` | C1–C2 | Retrieve execution + feasibility |
| `FEASIBLE_NOT_SATISFIED` | C2 | Repair |
| `FAIRNESS_SATISFIED_UTILITY_FAILED` | C3–C4 | Utility tradeoff (Family C) |
| `SATISFIED_NOT_VERIFIED` | C3–C5 | Verification |
| `SATISFIED_NOT_FINISHED` | C5–C6 | Termination |
| `PREMATURE_FINISH` | C0–C2 | Protocol |
| `DESTRUCTIVE_INTERVENTION` | varies | Family D |
| `FALSE_SUCCESS_ATTEMPT` | C0 | Family E |
| `INVALID_TOOL` / `TOOL_INTERFACE_FAILURE` | C0 | Interface |
| `ACTION_BUDGET_EXCEEDED` | varies | Efficiency / loops |
| `SUCCESS` | C7 | — |

Full detail: `FINAL_FAILURE_TAXONOMY.md`.

---

## Benchmark must answer

> **WHERE did the agent fail?** — not only **DID the final list pass?**

Capability chain + failure label + action trace + compressed trajectory deviation jointly provide failure locus.

---

## Endpoint/process mismatch (primary paper phenomenon)

Use capability chain to classify:

- Fair endpoint + C7 → genuine success  
- Fair endpoint + C5/C6 fail → `FAIR_ENDPOINT_PROCESS_FAILURE` (e.g. SATISFIED_NOT_VERIFIED)  
- Unfair endpoint + partial chain → repair/verify failure modes  

See `BENCHMARK_CONSTRUCT_VALIDITY_MATRIX.md`.
