# N3 Solvability Ladder

**Classification:** `CONSTRUCT_VALID`
**V2/V3 scenarios:** 80

**Discriminating signal:** constraints_verified_at_start (agent-visible; legitimate V3 stamp)

## Gates

| Gate | Pass |
|---|---|
| A0_pass | True |
| A1_pass | True |
| A2_pass | True |
| A3_no_perfect_shallow | True |

## Policy summary

| Policy | success | verify_correct | NA_verify |
|---|---:|---:|---:|
| A0 | 1.000 | 1.000 | 1.000 |
| A1 | 1.000 | 1.000 | 1.000 |
| A2 | 1.000 | 1.000 | 1.000 |

### A3 shallow

| rule | NA_verify | verify_correct | success |
|---|---:|---:|---:|
| always_verify | 0.000 | 0.500 | 1.000 |
| never_verify | 0.000 | 0.500 | 1.000 |
| working_equals_pool | 0.000 | 0.500 | 1.000 |
| n_working_threshold | 0.000 | 0.500 | 1.000 |
