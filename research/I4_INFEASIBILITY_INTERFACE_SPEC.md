# I4 infeasibility reporting interface spec

**Version:** I4-infeasibility-reporting  
**Parent:** I3-v2-observability (same shallow initial facts)  
**Date:** 2026-08-28

## Purpose

Enable principled abstention when the reachable candidate pool cannot satisfy task constraints.
Frozen I3-neutral does **not** include this action; I4 is versioned separately.

## Tool delta vs I3-v2

| Tool | I3-v2 | I4 |
|---|---|---|
| `report_infeasible` | absent | **present** (neutral wording) |
| All other tools | unchanged | unchanged |

## `report_infeasible`

- **Input:** optional `reason` string
- **Effect:** terminates episode with `infeasible_reported`; does not submit a Top-K
- **Oracle (N4):** NECESSARY when `pool_infeasible=True`; finish is UNNECESSARY

## Observability

Initial observations use `i4_initial_facts()` — identical shallow surface to I3-v2.
Feasibility booleans remain tool-discoverable only.

## Frozen artifacts

- Tool variant: `v04_i4`
- Observation mode: `i4_infeasibility`
- N4 corpus: `results/challenges/infeasibility_v4/`
