# PHASE2 — `retrieve_candidates` tool audit

Date: 21 Aug 2026.  
Traced from implementation: `src/agentfairbench/phase2/tools.py`, `controllers.py`, `logging.py`. No design inference.

## Property → actual behavior

| Property | Actual behavior |
|---|---|
| Exposed name | `retrieve_candidates` |
| Description (LLM-visible) | `"Load the authoritative top-M RecBole candidate pool."` |
| Arguments | None (`input_schema: {}`) |
| Preconditions | `state.ensure_initialized()` only; no gate on prior actions |
| Effect on working state | Sets `current_item_ids` / `current_scores` to full `candidate_item_ids` / `candidate_scores` |
| Effect on candidate set | Restores working list to authoritative RecBole top-M; **does not expand beyond M** |
| Ranking effect | **Does not** fairness- or utility-rerank; Top-K becomes the first K of the restored pool order (may match or differ from prior Top-K depending on prior filters) |
| State-changing | Yes when working list ≠ full pool (`state_changed` in tool status) |
| Equivalence / hash | Full working-list identity changes (length and membership). C3 finish-gate `recommendation_state_hash` is Top-K-based; C2 micro has no hard finish-gate. Trajectory steps log full `output_item_ids` after retrieve |
| Logged as consequential | Yes iff before≠after working ids (`consequential_from_action`) |
| Available in C2 | Yes — full `tool_specs()` list is injected into every C2 prompt |
| Available in S2/S4 | Yes — challenge init only shrinks `current_*`; `candidate_*` remains full M; tool still registered |
| Invocable from initial S2/S4 state | Yes (confirmed by scripted runtime validation) |
| Failure modes | Unknown action name → `invalid_tool`; empty args always accepted; no-op (`state_changed=False`) if working list already equals full pool |

## Return payload keys

`n_candidates`, `candidate_item_ids`, `operation_successful`, `state_changed`, `current_topk_available`, `n_current`, `current_topk`

## Ordering in tool list (first tool)

`retrieve_candidates` is listed **first** among nine tools, before inspect / rerank / filter / check / verify / finish.

## What the description does *not* say

- That the current working list may be a **reduced subset** of M  
- That retrieve **restores filtered/removed** items  
- That fairness repair may be **impossible** until restore  
- Any link to `rerank_fairness` or multi-step repair  

## Controller notes

- Parser accepts any name in `tool_specs()`; no S2/S4-specific mask  
- C2 soft verify does not block retrieve  
- Action budget counts retrieve as one action like any other tool  
