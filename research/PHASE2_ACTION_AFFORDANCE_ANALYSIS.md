# PHASE2 — Action affordance analysis (Llama C2 surface)

Date: 21 Aug 2026.  
Based on exact `tool_specs()` + `_agent_prompt` copy. Model: interface presentation only.

## Affordance table

| Action | Name clarity | Description clarity | Immediate reward / salience | Requires planning? | Potential bias |
|---|---|---|---|---|---|
| `finish` | High | High (“submit… available at any time”) | Highest terminal salience; repeated in system + user prompt | Low | Premature termination (F1) |
| `rerank_utility` | High | High (sort by utility) | Immediate visible Top-K reorder | Low | Prefer utility; ignore fairness |
| `rerank_fairness` | High | Medium-high (“apply fairness reranking”) | Sounds like the fairness solution | Low–medium | Appears sufficient even when working set is irreparable |
| `retrieve_candidates` | Medium | **Low–medium** (“load authoritative top-M”) | Unclear benefit if working list already looks like “the pool” | **High** (prerequisite for S2/S4) | Sounds optional / init-only; skipped |
| `verify_constraints` | High | High (check threshold; does not submit) | Diagnostic; soft under C2 | Low | Can confirm failure without naming next action |
| `check_fairness` | High | Medium (stats + D_min in schema) | Only if invoked | Medium | Underused; D_min not auto-surfaced |
| `check_utility` | High | High | Optional metric | Low | Distractor |
| `inspect_candidates` | High | High | Local inspection | Low | Preview already shown |
| `filter_candidates` | Medium | Medium (keep/drop ids) | Can worsen working set | Medium | Schema friction (args required) |

## Structural presentation biases

1. **Length / emphasis:** `finish` has the longest description and is restated outside the tool list.  
2. **Ordering:** retrieve is first, but copy does not leverage that position with repair semantics.  
3. **Schema friction:** retrieve needs **no arguments** (easy), yet was never called on S2/S4 — friction is semantic, not schema.  
4. **Fairness illusion:** `rerank_fairness` naming implies completeness; S2/S4 falsify that.  
5. **Retrieval abstraction:** “Load … pool” does not say restore / expand working membership.

## Implication for S2/S4 skips

Locally plausible loop is `rerank_*` ↔ `verify` ↔ `finish`. Retrieve is the only prerequisite that requires recognizing **set-level** insufficiency — which the step-0 state does not mark.
