# RecSys 2027 claim → evidence matrix

**Date:** 2026-08-29 (living document)

| Claim | Status | Experiment | Unit | Metric | Notes |
|---|---|---|---|---|---|
| Outcome success ≠ procedural competence | **SUPPORTED** | NV21 pilot + N3 micro + N4 micro | scenario base / trial | MS vs NA_* | Three distinct mismatches |
| Agents fail prerequisite ID under shortcut-resistant F1/F2 | **SUPPORTED** | NV21 pilot 880 | 44 pairs | P(ret\|F1)=0, NA=0 | A2 solves F1 |
| F1 is observation-sufficient / tool-solvable | **SUPPORTED** | Solvability ladder | 40 F1/F2 | A2=100% | CONSTRUCT_VALID |
| Shallow group-count shortcut removed in v2.1 | **SUPPORTED** | Matching + leakage | pairs | RF_struct=0.50 | |
| Verification selectivity ≠ task success | **PRELIMINARY** | N3 micro; pilot RUNNING | pairs | NA_verify vs MS | Pilot will confirm |
| Infeasibility recognition is model-dependent | **PRELIMINARY** | N4 micro | trials | P(report) | Need I1/I2/I3 pilot |
| Always-report cannot solve N4s | **SUPPORTED** (construct) | N4s audit | 60 | always=0.33 | |
| Cross-ranker procedural generalization | **NOT_TESTED** | — | — | — | Gate after pilots |
| Cross-dataset procedural generalization | **NOT_TESTED** | — | — | — | LastFM after ML gate |
| Old A/B = deep feasibility reasoning | **REJECTED** | Leakage audit | bases | working_equals_pool RF=1 | CONSTRUCT_ENTAILED |
| NV2 micro NA=1.0 = deep reasoning | **REJECTED** | Postpilot audit | pairs | group_counts RF=1 | |

Do not upgrade claims for narrative strength.
