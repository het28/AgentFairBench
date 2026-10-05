# Llama C1 vs C2 science compatibility

Date: 21 Aug 2026.

## Decision

- **C0:** reuse frozen LIVE-50U (deterministic).
- **C1:** new `PHASE2-LLAMA31-C1-SCIENCE-50U` with `system_v1` + single-shot ranking (same protocol as Qwen LIVE C1).
- **C2:** existing `PHASE2-LLAMA31-C2-SCIENCE-50U` with TERMFIX `system_v2`.
- Same 50 users / SASRec pools / goals / temp 0.2.

## Documented confound (same class as Qwen science)

| | C1 | C2 |
|---|---|---|
| System prompt | `system_v1` | `system_v2` |
| Controller | single-shot JSON ranking | autonomous tool loop |

Primary isolation: single-shot vs autonomous tool use on **llama3.1:8b**.
