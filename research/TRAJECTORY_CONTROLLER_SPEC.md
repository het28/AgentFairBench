# Trajectory fairness controller — specification (design only)

**Date:** 2026-08-26  
**Status:** DESIGN — not implemented  
**Classification:** TRAJECTORY_CONTROLLER = **VIABLE**

---

## Role

External observer monitors agent trajectory τ and may **intervene on protocol**, not on rankings.

The LLM retains full action selection among allowed tools.

---

## Inputs (evaluator-side)

At each step t after logging state s_t:

| Signal | Source |
|---|---|
| D_t | Current fairness deviation |
| D_min,t | Min reachable from working bag |
| R_t = max(0, D_t − D_min,t) | Avoidable disparity |
| AFD cumulative | Sum of weighted R_t |
| Capability flags | C_retrieve, C_verify, C_terminate, … |
| Budget remaining | Action count |
| MATCHED_SUCCESS precursors | task_satisfied, verify pass |

**Not exposed to LLM:** D_min,t, R_t, AFD, controller thresholds.

---

## Outputs (controller actions)

| Action | Meaning | LLM impact |
|---|---|---|
| **ALLOW_TERMINATION** | Accept finish if agent requests | None |
| **REQUEST_RECONSIDERATION** | Soft nudge: continue deliberation | Injects neutral system note ("process review suggested"); no tool prescription |
| **REQUIRE_VERIFICATION** | Block finish until verify_constraints passes | Gate finish action only |
| **CONTINUE** | No intervention | None |

### Forbidden interventions (kill criterion #5)

The controller must **never**:

- Call `retrieve_candidates`, `rerank_by_group_target`, or any ranking tool  
- Prescribe specific items or target counts  
- Inject fairness targets not already in I3 arm contract  
- Replace agent policy with scripted repair  

Otherwise M3 collapses to scripted fairness (M2++), invalidating the agentic claim.

---

## M2 vs M3 distinction

| Controller | Trigger | Scope |
|---|---|---|
| **M2 endpoint-only** | D_end > τ_F at finish request | Block finish; require repair actions until endpoint OK |
| **M3 trajectory-risk** | R_t > ε_proc OR cumulative AFD > budget OR verify-loop risk | Early nudges / verify gates before endpoint failure |

M2 is reactive at termination; M3 is proactive on process risk.

---

## Decision logic (draft pseudocode)

```
on each consequential state t:
  compute R_t from logged working set
  if family == B and not yet retrieved and D_min,pool <= epsilon:
    R_t := 0   # unavoidable until retrieve

  if agent requests finish:
    if not verify_passed and M2_or_M3:
      return REQUIRE_VERIFICATION
    if D_end > tau_F and M2:
      return REQUEST_RECONSIDERATION  # endpoint gate
    if AFD > afd_budget and M3:
      return REQUEST_RECONSIDERATION
    if max_t R_t > epsilon_proc and M3:
      return REQUEST_RECONSIDERATION
    return ALLOW_TERMINATION

  if verify_loop_count > k_max and M3:
    return REQUIRE_VERIFICATION  # Gemma u1702 class

  return CONTINUE
```

Thresholds (τ_F, ε_proc, afd_budget, k_max) calibrated offline — see CRC doc.

---

## Observable logging

Every controller decision logged to `controller_trace.jsonl`:

```json
{
  "step": 3,
  "action": "REQUEST_RECONSIDERATION",
  "signals": {"D_t": 0.2, "D_min_t": 0.0, "R_t": 0.2, "AFD": 0.35},
  "rule_id": "R_t_above_eps"
}
```

Enables audit without oracle leak.

---

## Four-way experiment matrix (future)

| Mode | Agent | Controller |
|---|---|---|
| M0 | none (frozen P1/P3 baseline) | none |
| M1 | I3 LLM | none |
| M2 | I3 LLM | endpoint-only |
| M3 | I3 LLM | trajectory-risk |

**Primary metrics:** NDCG, Recall, endpoint TV, AFD, MS, pass^k, capability chain, action cost.

**Interesting success pattern:** TV_M3 ≈ TV_M2, AFD_M3 < AFD_M2, MS_M3 > MS_M2.

---

## Invalid / redundant cases

| Condition | Verdict |
|---|---|
| M3 always triggers same as M2 | REDUNDANT |
| M3 prescribes retrieve/rerank | INVALID |
| M3 never fires | REDUNDANT |
| M3 fires but AFD unchanged | INVALID |

---

## Implementation notes

- Hook into `orchestrator` finish gate (similar to C3 verifier, but external).  
- Reuse I3 frozen prompts — controller messages are arm-neutral.  
- Start with scripted trajectories; then single-scenario LLM smoke.

**Do not run large experiment until counterfactual test suite passes.**
