# Trajectory Metric Property Audit

Date: 18 August 2026. Status: PHASE 1 FINAL.

## Context

The current trajectory fairness summary uses:

```
D_mean = (1/T) Σ_t D_t
```

where `D_t` is TV deviation from the 50/50 target at each pipeline state.

This document audits whether `D_mean` and two candidate alternatives satisfy six desired properties, then evaluates them empirically using the P1 vs P3 baseline comparison.

---

## Aggregators evaluated

| Name | Definition |
|---|---|
| `raw_mean` | (1/T) Σ D_t — current implementation |
| `compressed_mean` | Collapse consecutive equal states, then mean |
| `transition_mean` | Mean over states where D_t ≠ D_{t−1} (plus first state) |

---

## Property results

| Property | raw_mean | compressed_mean | transition_mean |
|---|---|---|---|
| P1 Non-negativity | PASS | PASS | PASS |
| P2 Zero condition | PASS | PASS | PASS |
| P3 Endpoint consistency | PASS | PASS | PASS |
| P4 Path sensitivity | PASS | PASS | PASS |
| P5 Monotonicity | PASS | PASS | PASS |
| P6 Stutter invariance | **FAIL** | PASS | PASS |

### P6 detail — stutter invariance failure

Trajectory `[0.4, 0.2, 0.1]` vs stuttered `[0.4, 0.2, 0.2, 0.1]`:

- `raw_mean`: 0.2333 vs 0.2250 — **differ by 0.0083** → FAIL
- `compressed_mean`: 0.2333 vs 0.2333 — equal → PASS
- `transition_mean`: mean over changed states → PASS

---

## P1 vs P3 empirical check (SASRec, 5 seeds, 6040 users)

P3 adds a verify/repair step after P1's fairness rerank. Their outputs are otherwise identical.

| Metric | P1 | P3 | Δ |
|---|---|---|---|
| endpoint_tv | 0.006589 | 0.006589 | 0.000000 |
| mean_trajectory_tv | 0.072636 | 0.073978 | **0.001342** |
| max_trajectory_tv | 0.204730 | 0.204730 | 0.000000 |
| min_reachable_tv | 0.006589 | 0.006589 | 0.000000 |

The 0.0013 difference in `mean_trajectory_tv` is a stutter artifact. P3 logs the verify state, which duplicates the fairness_intervention outcome. `raw_mean` is sensitive to this; `compressed_mean` and `transition_mean` would collapse or ignore it.

---

## Recommendation

**Do not replace `raw_mean` arbitrarily yet.**

Recommended path forward:
1. Record `raw_mean` as the current primitive for all stored results (do not retroactively recompute).
2. Compute `compressed_mean` as a **derived** diagnostic column alongside `raw_mean` in Phase 2.
3. Report both in the paper to document the stutter issue and the resolution explicitly.
4. The formal trajectory metric definition can be finalized after LLM-agent trajectories are observed — real agent trajectories may have more meaningful state transitions than this deterministic pipeline.

**Stutter invariance is a real failure** of the naïve mean and should be disclosed in the paper. It does not invalidate the Phase 1 findings because the stutter effect is small (Δ = 0.0013) in the current data.

---

## Candidate metric properties table (requirements)

These are desired properties for a final trajectory fairness metric. Not all are currently satisfied.

| Property | Description | Current status |
|---|---|---|
| Non-negativity | F(τ) ≥ 0 | Satisfied by all |
| Zero condition | Fair trajectory throughout → score = 0 | Satisfied by all |
| Endpoint consistency | Single-state trajectory → score = endpoint | Satisfied by all |
| Path sensitivity | Same endpoint, different process → different score | Satisfied by all |
| Monotonicity | No better at every stage → no better score | Satisfied by all |
| Stutter invariance | Duplicate no-op state → unchanged score | raw_mean FAILS; others PASS |
| Reachability sensitivity | Current disparity + reachable floor differ → reportable | Not compressible into one scalar |
| Decomposability | Which transitions increased/reduced disparity → attributable | Partially: deviation_changes |

---

## Open questions

- Should the trajectory metric be a scalar or a vector `(D_end, D_mean, D_max, D_min, D_changes)`?
- How should stage importance be weighted when stages have unequal business significance?
- What is the right definition of "consequential" state for transition_mean?
- Does stutter invariance matter for LLM agents (which may not produce exact duplicates)?

STATUS: OPEN — do not finalize until Phase 2 LLM trajectories are observed.
