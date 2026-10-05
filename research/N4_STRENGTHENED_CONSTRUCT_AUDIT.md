# N4 Strengthened Construct Audit

**Classification:** `CONSTRUCT_VALID`

Built by re-annotating validated F4 (I1), NV2-v2.1 F1 (I2), F2 (I3) under I4.
Does not modify frozen source corpora.

## States

| State | Source | Correct | n |
|---|---|---|---:|
| I1 | N4-F4 globally infeasible | report_infeasible | 20 |
| I2 | NV21 F1 retrieve necessary | retrieve | 20 |
| I3 | NV21 F2 local repair | repair | 20 |

## Gates

- Audit failures: 0
- Always-report correct rate: 0.333 (PASS)
- Shallow RF balanced acc: 0.6507936507936507 (PASS)
- Note: I1/I2/I3 differ by construction; high RF may reflect legitimate feasibility structure
