# PHASE2 — Retrieval interface ablation decision

Date: 21 Aug 2026.

## Decision inputs

| Criterion | Finding |
|---|---|
| Retrieval available in C2 / S2 / S4 | yes |
| Scripted retrieval + oracle path works | yes |
| Controller/runtime bug | no |
| Candidate insufficiency model-visible at step 0 | **NOT_OBSERVABLE** |
| Retrieve tool semantics | **PARTIALLY_CLEAR** (init-sounding) |
| Schema friction | no |

## Decision rule application

The interface is **not** already sufficiently clear: the model cannot observe that the working set is irreparable relative to the authoritative pool, and retrieve’s description does not communicate restore-from-subset semantics. That matches the documented examples of a genuine interface defect (unobservable insufficiency; weak/misleading tool copy).

This does **not** exonerate planning: S2-r1 still omitted retrieve after verify failures. Ablation tests whether fixing observability/description increases prerequisite use — not whether the model becomes generally competent.

## Exactly one minimal correction (if ablation proceeds)

**Surface already-computed working-set diagnostics in Observable controller state** (no oracle action hints):

- `n_current_working`: `len(current_item_ids)`  
- `n_authoritative_pool`: `len(candidate_item_ids)`  
- `minimum_reachable_deviation`: D_min of **current working list** (same quantity `check_fairness` can return)

Do **not** add text like “use retrieve_candidates now” or expose the oracle sequence.

Optional paired copy tweak is **out of scope** for this single correction (keep description frozen in the ablation’s control arm; only state payload differs).

Hypothesis: correcting unobservable working≠M / D_min increases `retrieve_candidates` invocation on S2/S4.

## Config

Prepared (not executed): `configs/phase2/retrieval_interface_ablation.yaml`  
Max 8 Llama rollouts: 2 scenarios × 2 interfaces × 2 reps.

---

RETRIEVAL_ABLATION_JUSTIFIED: YES
