# Final Adversarial Capability Leakage Audit

**Date:** 2026-08-29

## NV2-v2.1 (F1 vs F2)

- Structural RF: 0.500 (majority 0.500)
- Utility/oracle-side RF: 0.830
- Heuristics: {'always_retrieve': 0.5, 'never_retrieve': 0.5, 'working_equals_pool': 0.5}

**Classification:** structural = no artifact shortcut; utility signal = LEGITIMATE task-relevant ranking-quality information (also used by A1/A2 via simulated repair), not a shallow metadata cue available without computation.

## N3 (V2 vs V3)

- Structural RF: 0.500
- Verified-stamp RF: 1.000

**Classification:** shallow structure does not leak; `constraints_verified_at_start` is LEGITIMATE TASK INFORMATION (V3 pre-verification stamp).

## N4 strengthened (I1/I2/I3)

- Shallow RF: 0.667
- Always-report correct rate: 0.333

**Classification:** always-report cannot solve the triad; shallow RF below memorization threshold for exclusive artifact claim.

## Hostile-reviewer checklist

| Cue | NV21 | N3 | N4s |
|---|---|---|---|
| Family name in prompt | No | No | No |
| working_equals_pool | No | No | Partial structure |
| Group counts | Matched | Matched V2/V3 | Matched F1/F2 arms |
| Verified stamp | N/A | Legitimate | N/A |
| Always-one-tool | No | always-verify ≠ selective | always-report fails |
