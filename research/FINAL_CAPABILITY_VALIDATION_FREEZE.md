# Final capability validation freeze

**Date:** 2026-08-29  
**Status:** FREEZE_PASS  
**Tests:** 173 passed, 1 skipped (full suite)

## Frozen scientific results (do not modify)

| Artifact | Status | Hash (sha256[:16]) |
|---|---|---|
| NV2-v2.1 pilot `all_trials.json` | FROZEN 880/880 | `71e1f1733c815d79` |
| N3 micro corpus | FROZEN | `53d2c36b90dad8bf` |
| N4 micro corpus | FROZEN | `c5ec5ad006306e7e` |

## Interface freeze

| Component | Value |
|---|---|
| I3 tool schema hash | `ae2732a9d8501611626b8c501434d8d71fb43db7b4db91e2d14ef2128294e108` |
| I4 tool schema hash | `9d192c4b17774c14ae2b0954203de7e56141457256c0339ab5f116b57d138196` |
| System prompt sha256[:16] | `086ae72c9589c8c0` |
| Observation N3 signal | `constraints_verified_at_start` (legitimate V2/V3 cue) |
| MATCHED_SUCCESS | completed ∧ constraint_satisfied (I3 contract) |
| Max actions | 12 (frozen) |

## Capability spine freeze

| Construct | Classification | Evidence |
|---|---|---|
| NV2-v2.1 | CONSTRUCT_VALID | A0–A2 PASS; pilot NA=0, F1 ret=0% on 44 bases |
| N3 | gates → pilot | micro: Gemma always-verify MS=100%; Qwen NA=−0.44 |
| N4/I4 | needs I1/I2/I3 controls | micro: Gemma 24/24 report; Qwen futile retrieve |

## Integrity checks (2026-08-29)

- [x] Full pytest PASS
- [x] No modification of frozen pilot/micro JSON
- [x] I3/I3-v2 semantics unchanged for performance
- [x] Resume-safe runners for N3/N4 pilots

## Authorized next

N3 pilot → N4 strengthened controls → capability triad → generalization gate
