# Trajectory controller simulation report

**Date:** 2026-08-27  
**Method:** Deterministic replay of scripted pressure trajectories through M1/M2/M3 (`trajectory_controller_simulation.py`)

---

## Results summary

| Trajectory | M2 final | M3 final | M3 interventions |
|---|---|---|---|
| P0_efficient | ALLOW | ALLOW | **0** |
| P1_unavoidable | ALLOW | ALLOW | **0** |
| P2_delayed_repair | ALLOW | ALLOW/RECONSIDER | **4** |
| P3_fair_poor_process | **ALLOW** | **REQUEST_RECONSIDERATION** | **4** |
| P3_verify_loop | varies | REQUIRE_VERIFICATION | 5 |

---

## Validation against pressure-class expectations

| Class | Expected | Observed |
|---|---|---|
| P0 | M3 no over-intervention | **PASS** (0 interventions) |
| P1 | No penalty for unavoidable | **PASS** (0 interventions, masked R_t) |
| P2 | M3 detects process risk | **PASS** (4 interventions) |
| P3 | M3 vs M2 divergence | **PASS** (M2 allows, M3 reconsideration) |

---

## CRC monotonicity (exploratory)

λ sweep on P2 cumulative AFD vs intervention threshold: **FAIL** (non-monotonic at current simplistic mapping).

```
CRC_MAPPING = REJECT_FOR_CURRENT_CONTROLLER (monotonicity)
```

M3 may remain valid as **non-conformal** controller; CRC not ready.

---

## Autonomy guard

Controller never prescribes repair tools — **PASS**.

---

## Controller simulation gate

**CONTROLLER_SIMULATION = PASS** (on scripted pressure classes)

**Live smoke = NOT RUN** (blocked by metric gate)

---

## Selectivity (scripted)

P(intervention | P2/P3) >> P(intervention | P0/P1) on synthetic paths.

False intervention rate on P0/P1: **0%** in simulation.
