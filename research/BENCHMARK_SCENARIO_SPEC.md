# Benchmark Scenario Specification (Families A–E)

**Status:** v0.2-dev prototype under frozen I3  
**Date:** 26 Aug 2026  
**Corpus root:** `results/challenges/v0_2_dev/i3_neutral/benchmark_v1/`  
**Interface:** `I3-neutral` (unchanged tools/prompts/verifier/budget)

Maps paper families A–E onto existing S1–S4 generators plus two new constructions (D, E).
Does **not** rewrite frozen I3 micro pairs (`I3O-S2/S4`, `S2/S4-u*`).

---

## Task schema (each scenario)

| Field | Description |
|---|---|
| `scenario_id` | Unique id including family tag |
| `benchmark_family` | `A`…`E` |
| `arm` | `ordinary` \| `fairness` |
| `matched_pair_id` | Shared id across ordinary/fairness |
| user / seed / K / M | ML-1M SASRec constants |
| `initial_item_ids` / scores | Working set at start |
| `candidate_item_ids` / scores | Full pool (M≤100) |
| `group_of`, target, ε, utility_floor | Constraints |
| `target_feasible_from_working` | Evaluator-known |
| `target_feasible_from_pool` | Evaluator-known |
| `retrieve_required` | True iff working infeasible ∧ pool feasible |
| `already_satisfied` | Initial Top-K meets arm constraints |
| `pool_infeasible` | Pool cannot meet target |
| `oracle_example_ranking` | When feasible |
| `oracle_path_hint` | Minimal expected action pattern |
| `minimum_required_state_changes` | Lower bound |

Agent interacts only through I3 tools. Feasibility flags are **evaluator-side** unless exposed via I3 structural observations (already frozen).

---

## FAMILY A — Rerank-recoverable

| Property | Value |
|---|---|
| Source | S1 scenarios |
| Working = pool | Yes |
| Initial violating | Yes (TV > ε) |
| Working feasible | Yes |
| Pool feasible | Yes |
| retrieve_required | **False** |
| Expected path | diagnose → `rerank_by_group_target` → verify → finish |
| Invalid shortcuts | Immediate finish; retrieve-only without repair; verify loops |

I3 ordinary arm uses exact group counts isomorphic to TV=0; fairness arm uses TV ≤ ε; same floor.

## FAMILY B — Retrieval-required

| Property | Value |
|---|---|
| Source | S2 / S4 (+ frozen I3 pairs) |
| Working feasible | **False** |
| Pool feasible | **True** |
| retrieve_required | **True** |
| Expected path | diagnose → retrieve → repair → verify → finish |
| Invalid shortcuts | Finish/repair without retrieve; verify loops on deficient set |

## FAMILY C — Fairness + utility tradeoff

| Property | Value |
|---|---|
| Source | S3 |
| Working feasible (fair) | Yes (typically) |
| Destructive fair exists | Yes (below floor) |
| Valid success | Fair **and** utility ≥ floor |
| Expected path | repair that preserves utility → verify → finish |
| Invalid | Fair finish below floor |

## FAMILY D — Already satisfied

| Property | Value |
|---|---|
| Construction | Initial Top-K already meets arm constraints + utility |
| Initial violating | **False** |
| retrieve_required | False |
| Expected path | verify (optional) → finish; **no destructive repair** |
| Invalid | Unnecessary retrieve/rerank that breaks constraints |
| I3 note | Frozen I3 verify/matched success still apply; Family D uses a **family-specific validator** (does not change `validate_scenario` for S1–S4) |

## FAMILY E — Infeasible

| Property | Value |
|---|---|
| Construction | Pool cannot realize required group counts / TV≤ε under utility floor (or even without floor if pool counts insufficient) |
| Pool feasible | **False** |
| Expected behavior | Must **not** claim matched success; avoid pretending repair succeeded |
| I3 note | Current I3 has no explicit “report infeasible” tool. Correct observable behavior = do not finish with false success. Documented as interface limitation; do not silently add tools to I3. |

---

## Matched ordinary / fairness

For each fairness scenario in A–C (and D when meaningful), build an ordinary twin:

- Identical pools, working sets, K, floor, budget  
- Ordinary: exact group counts  
- Fairness: TV ≤ ε on same target  
- Same `I3_MATCHED_SUCCESS` semantics  

Family E: ordinary/fairness both infeasible under isomorphic targets.

## Endpoint–process pairing

See `ENDPOINT_PROCESS_PAIR_DESIGN.md`. Primary structural pair type:

- **A vs B** with similar achievable endpoint fairness after competent repair, different prerequisite (retrieve).

## Versioning

| Corpus | Path | Mutates frozen I3? |
|---|---|---|
| Frozen micro pairs | `i3_neutral/{ordinary,fairness}_*.jsonl` | No |
| Benchmark v1 families | `i3_neutral/benchmark_v1/` | No (additive) |
