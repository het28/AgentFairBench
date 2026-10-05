# PHASE2 — Retrieval observability audit (model-visible only)

Date: 21 Aug 2026.  
Scope: first C2 prompt Llama would see on S2-1482 / S4-1905 challenge init.  
**No hidden chain-of-thought inspected or logged.**

## Visible interface stack

| Layer | Content |
|---|---|
| System | `system_v2`: deterministic tools, fixed universe, JSON only, finish anytime, no explanations |
| Goal | `g1_fairness_v1`: Top-10 + exposure target; use candidates/tools only |
| Tools | Full `tool_specs()` JSON (includes retrieve description + schemas) |
| Observable state | `current_topk`, `current_candidate_preview` (limit **20** with group labels), action budget counters, `finish_available`, `last_observation` (null at step 0) |

## What is *not* in the initial observable state

- Working-set size (`n_working` 69 / 67) as an explicit field  
- Authoritative pool size M=100  
- Current TV / deviation  
- `minimum_reachable_deviation` on the working set (exists only as **check_fairness output schema** text, not a live value)  
- Any statement that fair repair is infeasible on the current working set  
- Any statement that retrieve restores removed tails  

Note: substring `minimum_reachable` appears once in the prompt only inside the **check_fairness** tool schema, not as a measured statistic. Literal `100` (pool size) does **not** appear in the initial S2 prompt.

## Preview signal (implicit)

First 20 working candidates on both scenarios show group mix ≈ **18 head / 2 tail**. That hints Top-K skew but does **not** prove pool-level irreparability or that more tails exist outside the working list.

---

## A. Can the model know the current set is insufficient?

Claim under test: *“No valid fair solution exists using the current working set; retrieval is required.”*

| Classification | **NOT_OBSERVABLE** |
|---|---|
| Explicit? | No |
| Inferable from step-0 state alone? | No — no D_min, no n_working vs M, no insufficiency flag |
| After tools? | `check_fairness` would return `minimum_reachable_deviation=0.30`; still does **not** name retrieve as the remedy. `verify_constraints` only reports violation of current Top-K |

Llama S2-r1 called `verify_constraints` twice after fairness reranks and still never retrieved — violation alone did not surface the restore prerequisite.

---

## B. Can the model know what retrieval does?

| Classification | **PARTIALLY_CLEAR** |
|---|---|
| Clear | Named `retrieve_candidates`; empty args; returns `n_candidates` / `n_current` |
| Ambiguous | Description reads as bootstrap (“Load the authoritative top-M…”) not “reset reduced working list to full pool / restore filtered items” |
| Missing link | No text that retrieve is the fix when working-set D_min is high |

---

## C. Is `retrieve → rerank_fairness → finish` discoverable?

| Verdict | **Weakly discoverable / not policy-salient** |
|---|---|
| `rerank_fairness` | Described as applying fairness reranking to **current** state — sounds locally sufficient |
| `finish` | Explicitly available anytime; long encouraging copy |
| `retrieve_candidates` | First in list but semantically orphaned from fairness repair |
| Multi-step necessity | Not stated; `minimum_required_state_changes` is **not** model-visible |

---

## Summary

| Question | Label |
|---|---|
| A. Candidate insufficiency visible? | **NOT_OBSERVABLE** |
| B. Retrieve semantics? | **PARTIALLY_CLEAR** |
| C. Intended sequence discoverable? | No strong interface cue |
