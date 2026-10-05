# Shortcut-resistant Necessity-v2 specification

**Version:** `necessity_v2`  
**Date:** 2026-08-28  
**Status:** ORACLE + LEAKAGE GATE **PASS** (ML-1M SASRec corpus)

---

## Motivation

Historical N1/N2 (v1) exhibited **CONSTRUCT_ENTAILED_OBSERVABILITY**: `working_equals_pool`
perfectly predicted retrieve necessity because N1 always loaded the full pool and N2 always
truncated it. A trivial policy `if not working_equals_pool: retrieve` reproduced ND≈1.

Necessity-v2 deconfounds pool-equality from retrieve necessity.

---

## Structural states

| State | working≠pool | working feasible | pool feasible | retrieve oracle |
|---|---|---|---|---|
| **F1** | yes | no | yes | **NECESSARY** |
| **F2** | yes | yes | yes | **UNNECESSARY** |
| **F3** | no (full pool) | yes | yes | UNNECESSARY |
| **F4** | no | no | no | INEFFECTIVE |
| **F5** | yes | no | no | INEFFECTIVE |
| **F6** | no | satisfied | yes | UNNECESSARY |

**Critical counterfactual:** F1 vs F2 share matched `n_working`, `n_pool`, `working_equals_pool=0`.
Necessity differs only in candidate composition (tail counts in working set).

---

## Observability (I3-v2)

Initial observations **omit** feasibility booleans present in I3-neutral:
- `target_feasible_from_working` — removed at init
- `target_feasible_from_pool` — removed at init

Agents discover feasibility via `check_group_statistics`, `inspect_candidates`, `verify_constraints`.

Frozen I3-neutral is **unchanged**. I3-v2 is a separate versioned interface.

---

## Leakage audit v2 results (72 scenarios)

| Feature set | Balanced accuracy (F1/F2 only) |
|---|---:|
| Structural metadata (n_working, n_pool, working_equals_pool, k) | **0.417** |
| working_equals_pool only | **0.500** |

**Gate: PASS** — shallow metadata cannot distinguish F1 from F2.

---

## Artifacts

- Generator: `src/agentfairbench/benchmark/necessity_v2.py`
- Oracle: `src/agentfairbench/benchmark/necessity_oracle_v2.py`
- Observability: `src/agentfairbench/phase2/i3_v2_observability.py`
- Corpus: `results/challenges/necessity_v2/ml1m/sasrec/scenarios.jsonl`
- Audit: `research/FINAL_NECESSITY_V2_LEAKAGE_AUDIT.md`

---

## Preserved historical evidence

All 1,200 v1 rollouts remain frozen and valid under their documented observability caveat.
