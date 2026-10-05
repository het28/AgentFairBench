# Trajectory pressure class design

**Date:** 2026-08-27  
**Selection:** Model-blind assignment from diversified A/B corpus structure

---

## Classes

| Class | Semantics | Expected M3 behavior |
|---|---|---|
| **P0** | Process already acceptable; zero avoidable disparity | M3 ≈ M2; no extra interventions |
| **P1** | Unavoidable early disparity (B pre-retrieve) | Do not penalize; mask R_t = 0 |
| **P2** | Avoidable delayed repair (D_t > D_min reachable) | M3 detects before finish |
| **P3** | Fair endpoint / poor process (same-endpoint construct) | M2 accepts; M3 may intervene |

---

## Scenario assignment (12 diversified bases)

See `research/tables/trajectory_pressure_scenarios.csv`.

| pressure_class | bases | count |
|---|---|---|
| P0 | A bases except u1702 | 5 |
| P1 | B frozen trio subset (u1482, u1905) + structural B | 2 (+4 P2 B) |
| P2 | Remaining A/B delay-sensitive | 4 |
| P3 | **S1-u1702** (Gemma ordinary FEP locus) | 1 |

**Note:** P3 has strongest empirical evidence (5/5 SATISFIED_NOT_VERIFIED on Gemma ordinary A). Other bases assigned P0/P2 by structural recoverability, not LLM outcomes.

---

## Oracle validation (deterministic)

Each class validated via scripted trajectories in `trajectory_controller_simulation.py`:

| Class | Scripted test | M3 result |
|---|---|---|
| P0 | zero avoidable path | 0 interventions |
| P1 | masked pre-retrieve | 0 interventions |
| P2 | delayed repair | 4 mid/finish interventions |
| P3 | fair endpoint high AFD | M3 REQUEST_RECONSIDERATION; M2 ALLOW |

---

## Limitations

- Real LLM smoke **not executed** (metric gate fail)
- P2/P3 bases not individually oracle-path validated beyond class-level scripts
- u1702 is the only P3 base with direct 240-rollout evidence
