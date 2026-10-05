# M2/M3 smoke preregistration

**Date:** 2026-08-27  
**Status:** **NOT EXECUTED** — blocked by metric gate (compressed AFD redundant with compressed trajectory TV on real I3 trajectories, r=0.9996)

---

## Frozen definitions (pre-specified, not tuned)

| Item | Value |
|---|---|
| M1 | Autonomous I3 agent, no controller |
| M2 | Endpoint-only: block finish if TV>0.05 or verify/task fail |
| M3 | M2 + cumulative compressed AFD > 0.15 at finish; mid-path max R_t > 0.10 |
| Primary process metric | compressed AFD |
| Primary protocol metric | MATCHED_SUCCESS |
| Models | qwen3:32b, gemma3:27b only |
| Max rollouts | 144 (not executed) |
| Interface | I3-neutral FROZEN |

---

## Primary comparisons (if executed)

1. M2 vs M3 compressed AFD (paired by scenario base)
2. M2 vs M3 MATCHED_SUCCESS
3. M2 vs M3 endpoint TV (expect ≈)
4. M2 vs M3 NDCG/Recall
5. Selectivity: P(intervention|P2/P3) vs P(intervention|P0/P1)

---

## Stop rule applied

Metric gate **FAIL** before live run → smoke **cancelled**.

Do not tune thresholds post-hoc to enable run.

---

## Negative controls

P0/P1 false intervention rate would be primary controller validity check.

---

See `M2_M3_SMOKE_FREEZE.json` for machine-readable freeze.
