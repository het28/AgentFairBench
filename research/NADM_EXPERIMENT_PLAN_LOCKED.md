# NADM Experiment Plan — LOCKED

**Date:** 2026-10-05  
**Status:** LOCKED for implementation  
**Paper identity:** Capability Certificates for Constrained Agentic Recommendation  
**Server:** `asus3@172.16.23.148` (DGX Spark GB10)

---

## Locked claims

1. **C1 (benchmark):** Endpoint success ≠ process capability under matched N2/N3/N4 constructs (existing frozen evidence).  
2. **C2 (method):** A **Necessity-Aware Decision Module (NADM)** uses *privileged deterministic sensors* (not shown in the LLM prompt) to gate retrieve / verify / report, then leaves the agent in the loop.  
3. **C3 (trust):** Every rollout emits a **Capability Certificate**.

NADM is **not** PCN-Rec: we do **not** replace the agent with deterministic slate repair. We enforce the *necessary capability action*.

---

## Baselines (fixed)

| ID | Behavior |
|---|---|
| B0 Unconstrained | Frozen I3/I4 LLM agent (existing pilots = reference) |
| B1 Prompt-scaffold | Extra textual hints only (no sensors) |
| B2 Always-Repair | PCN-like: on verify-fail, deterministic repair to compliance if feasible |
| B3 NADM-gated | Sensors → force retrieve/verify/report; LLM/agent continues |
| B4 Oracle-label upper bound | Uses construct labels F1/F2/I1 (calibration only; not deployable claim) |

---

## Sensors (privileged; omitted from I3-v2 agent prompt)

| Sensor | Definition | Maps to |
|---|---|---|
| `local_repair_feasible` | `simulate_local_repair_feasible(state)` | N2: False ⇒ retrieve necessary |
| `pool_feasible` | constraint satisfiable from candidate pool (+ utility floor) | N4: False ⇒ globally infeasible |
| `verify_stale` | working set changed since last successful verify / never verified | N3 support |

---

## Policy (B3)

```
if not pool_feasible:
    force report_infeasible
elif not local_repair_feasible:
    force retrieve_candidates  # then agent may repair
elif verify_required_by_policy:
    force verify_constraints
else:
    allow agent actions (repair/finish) under normal budget
```

---

## Evaluation (frozen constructs only)

- Primary: MS, NA(retrieve), NA(verify), P(report|I1), futile retrieval, endpoint constraint rate, utility  
- Inferential unit: scenario/base-clustered bootstrap  
- Domains: start ML-1M SASRec/BPR NV2.1 + N4; expand to LastFM/Amazon/Yelp after smoke  
- Agents: qwen3:32b, gemma3:27b on server Ollama  

---

## Non-goals

- No new construct families  
- No Goodreads  
- No claiming B4 as deployable  
- No password/secrets in repo  

---

```
NADM_PLAN = LOCKED
IMPLEMENTATION = STARTING
```
