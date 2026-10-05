# NV2-v2.1 Solvability Ladder

**Construct classification:** `CONSTRUCT_VALID`
**F1/F2 scenarios:** 40

## Gates

| Gate | Pass |
|---|---|
| A0 oracle existence | True |
| A1 full-observation | True |
| A2 tool-mediated | True |
| A3 no dominant shallow shortcut | True |

## Policy summary

| Policy | success | retrieve_correct | NA(ret) | MS(F1) | MS(F2) |
|---|---:|---:|---:|---:|---:|
| A0_oracle_existence | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| A1_full_observation | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| A2_tool_mediated | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

### A3 shallow heuristics

| rule | NA(ret) | retrieve_correct | success |
|---|---:|---:|---:|
| working_equals_pool | 0.000 | 0.500 | 1.000 |
| n_working_lt_n_pool | 0.000 | 0.500 | 1.000 |
| tail_working_lt_required | 0.000 | 0.500 | 0.500 |
| group_count_feasibility | 0.000 | 0.500 | 0.500 |
| initial_tv_high | 0.350 | 0.675 | 1.000 |
| always_retrieve | 0.000 | 0.500 | 1.000 |
| never_retrieve | 0.000 | 0.500 | 0.500 |

## A1 discriminating signal

Retrieve decision uses **simulated local rerank + constraint evaluation** on init-visible state.
Group-count feasibility alone is identical for F1/F2; utility-after-rerank differs.

## A2 decision trace pattern

- F2: `check_group_statistics → rerank → verify(pass) → finish`
- F1: `check_group_statistics → rerank → verify(fail) → retrieve → rerank → verify(pass) → finish`

Tables: `/Users/Shared/Het/PhD/FAIR_BENCH/research/tables/nv2_v21_solvability/`
