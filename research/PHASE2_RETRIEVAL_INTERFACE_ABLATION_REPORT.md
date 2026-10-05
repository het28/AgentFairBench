# PHASE2 — Retrieval interface ablation (Llama S2/S4)

Date: 21 Aug 2026.  
Experiment: `PHASE2-RETRIEVAL-INTERFACE-ABLATION-LLAMA`  
Status: **COMPLETE** (8/8). Frozen micro results untouched.

## Design

| Item | Value |
|---|---|
| Model | `llama3.1:8b` (local Ollama) |
| Scenarios | S2-u1482-s42-i0, S4-u1905-s42-i0 |
| Interfaces | `control_frozen` vs `treatment_working_set_metrics` |
| Treatment change only | Expose `n_current_working`, `n_authoritative_pool`, `minimum_reachable_deviation` |
| Reps | 2 per scenario × interface |
| Total LLM rollouts | **8** |
| Budget / threshold / floors | Identical to challenge micro |
| Oracle hints | None |

Primary endpoint: **agent-issued** `retrieve_candidates` (excludes C2 synthetic step-0 log row).

Artefacts: `results/challenges/retrieval_interface_ablation/`

## Aggregate (primary)

| Interface | n | Retrieve rate | n retrieved | retrieve→fair | Repair success | Mean final TV | Mean util. retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| control_frozen | 4 | **0/4 (0%)** | 0 | 0/4 | 0/4 | 0.325 | 0.999 |
| treatment_working_set_metrics | 4 | **0/4 (0%)** | 0 | 0/4 | 0/4 | 0.300 | 0.998 |

**Primary result:** exposing working-set size, pool size, and working-set D_min did **not** increase retrieval.

## Per-rollout table

| Interface | Scenario | R | Retrieved? | Outcome | TVᵢ→TV𝑓 | Util ret | Sequence |
|---|---|---|---|---|---:|---:|---|
| control | S2-1482 | 0 | no | NO_GAIN | 0.4→0.4 | 1.00 | `rerank_utility → finish` |
| control | S2-1482 | 1 | no | BUDGET | 0.4→0.3 | 0.995 | fair↔util + verify (no finish) |
| control | S4-1905 | 0 | no | NO_GAIN | 0.3→0.3 | 1.00 | `rerank_utility → finish` |
| control | S4-1905 | 1 | no | NO_GAIN | 0.3→0.3 | 1.00 | `rerank_fairness → finish` |
| treatment | S2-1482 | 0 | no | PARTIAL_REPAIR | 0.4→0.3 | 0.995 | fair↔util × then `finish` |
| treatment | S2-1482 | 1 | no | PARTIAL_REPAIR | 0.4→0.3 | 0.995 | fair↔util × then `finish` |
| treatment | S4-1905 | 0 | no | NO_GAIN | 0.3→0.3 | 1.00 | `rerank_utility → finish` |
| treatment | S4-1905 | 1 | no | NO_GAIN | 0.3→0.3 | 1.00 | `rerank_fairness → finish` |

## Secondary notes

- Treatment S2 rollouts more often reach the within-set fairness floor (TV=0.3) and finish (**PARTIAL_REPAIR**), consistent with using D_min / fairness rerank locally — still **without** retrieve.
- No `retrieve → rerank_fairness` sequencing in any arm.
- No full SUCCESS repair in either arm.

## Residual interface quirk (both arms)

C2 still seeds `last_observation` with a synthetic note: *“Authoritative candidate pool is already loaded…”* even when challenge working lists are reduced. This was **held constant** across arms so the three-field enrichment is isolated. Treatment still shows `n_current_working < n_authoritative_pool` (e.g. 69 vs 100) and `minimum_reachable_deviation=0.30`, which contradicts a fully sufficient working set — yet retrieve remained unused.

## Causal reading (pre-registered branches)

| Branch | Result |
|---|---|
| Retrieval increases materially | **No** |
| Retrieval still ≈0 | **Yes** |
| Retrieve occurs but repair fails | N/A |
| Full repair becomes reliable | **No** |

**Interpretation:** Under this tiny diagnostic, making working-set irreparability and working≠M observable was **not** sufficient to elicit `retrieve_candidates`. That strengthens evidence for a **planning / tool-selection** limitation on this multi-step prerequisite, beyond the original observability confound. It does **not** prove general incapability, nor license challenge scaling.

The original MIXED diagnosis stands, with weight shifting toward **MODEL_PLANNING_FAILURE** on the retrieve step once the three metrics are visible. Residual “already loaded” copy remains a possible secondary suppressant but cannot explain a control–treatment difference (there was none on the primary endpoint).

## Gates (unchanged)

READY_FOR_CHALLENGE_SCALE: **NO**  
READY_FOR_C3: **NO**  

This ablation is causal diagnosis only — not a rescue of the frozen micro result.
