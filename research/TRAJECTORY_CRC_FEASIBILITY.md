# Conformal risk control — trajectory intervention feasibility

**Date:** 2026-08-26  
**Classification:** **VIABLE_WITH_LIMITATIONS** (CRC_MAPPING = **LIMITED**)

---

## Question

Can conformal risk control (CRC) legitimately calibrate a **trajectory-risk intervention threshold** for an external fairness controller (M3), without leaking oracle information to the agent or invalidating guarantees?

Reference framing: Angelopoulos & Bates (2021) conformal prediction; conformal risk control extensions (FNR, general monotone losses).

---

## Proposed mapping

| CRC element | Trajectory mapping | Defensible? |
|---|---|---|
| **Unit of prediction** | Scenario × model × arm (or user-scenario) | Partial — scenarios not i.i.d. if same base ranker |
| **Loss L** | Bounded process risk, e.g. `1[AFD > ε]` or `min(1, AFD/ε)` | Yes if AFD bounded by [0,1] on TV scale |
| **Monotone family** | Increase λ → stricter intervention → lower expected loss | **Requires proof** for our 4-action controller |
| **Calibration set** | Held-out scenarios from frozen SASRec population | Yes if disjoint from test bases |
| **Test set** | Fresh scenario bases or cross-model transfer | Exchangeability **weak** |

---

## Bounded loss candidates

| Loss | Formula | Bounded? | Monotone in λ? |
|---|---|---|---|
| L1 | `1[max_t R_t > ε]` | yes | plausible if λ raises intervention aggressiveness |
| L2 | `AFD_compressed / T` capped at 1 | yes | needs empirical monotonicity check |
| L3 | `1[¬MATCHED_SUCCESS ∧ R̄ > ε]` | yes | mixes protocol + fairness — interpret carefully |
| L4 | Joint `1[TV_end > τ_F ∨ AFD > ε]` | yes | endpoint+process — may duplicate M2 |

**Reject** losses that depend on D_min shown to the agent (oracle leak).

---

## Calibration unit analysis

| Unit | Pros | Cons |
|---|---|---|
| **User** | Classical i.i.d. if users sampled | Few users per scenario in micro design |
| **Trajectory** | Rich data | Same scenario → correlated; violates exchangeability |
| **Scenario** | Matches benchmark replication unit | Small n (12 bases today) |
| **Scenario × rollout** | More samples | Non-independent rollouts same scenario |

**Recommendation:** Calibrate at **scenario-base** level with scenario-disjoint holdout (e.g. 4 cal / 8 test bases). Report **finite-sample** coverage only — not asymptotic guarantee across datasets.

---

## Exchangeability / i.i.d. assumptions

CRC requires exchangeability of calibration and test units.

**Violations in our setting:**

1. Same SASRec checkpoint → correlated candidate pools across users.  
2. Same LLM temperature → correlated rollout errors within scenario.  
3. Scenario families A/B have different D_min structure — not homogeneous.

**Mitigation:** Stratified calibration by family (A vs B); report coverage **per stratum**; do not claim global FDR without stratification.

---

## Calibration / evaluation separation

| Leakage path | Risk | Mitigation |
|---|---|---|
| Tuning ε on test trajectories | high | Pre-register ε_end, ε_traj; hold out bases |
| Selecting scenarios by LLM performance | high | Model-blind selection (already done for diversify) |
| Controller λ tuned on test | high | λ from calibration scenarios only |
| D_min computed on test bags | **not leakage** | D_min is evaluator-side observable state |

**Verdict:** Separation is **possible** if scenario holdout is enforced. Cannot calibrate on the 240-rollout diversify test set post hoc.

---

## Monotonicity audit (critical)

For CRC, the family of predictors `{C_λ}` must satisfy: larger λ ⇒ smaller expected loss.

Our controller actions (ALLOW / RECONSIDER / VERIFY / CONTINUE) must form a nested increasing intervention set as λ increases.

**Risk:** If RECONSIDER triggers free-form LLM retries without guaranteed risk reduction, monotonicity **fails**.

**Requirement:** Map λ to **deterministic thresholds on R_t, AFD, or cumulative debt** — not LLM-dependent outcomes.

**Status:** Monotonicity **not proven** — requires simulation on scripted trajectories before claiming CRC guarantee.

---

## What guarantee is actually valid?

If all assumptions hold (scenario exchangeability within stratum, bounded monotone loss, sufficient calibration n):

> With probability ≥ 1−α, the expected bounded process-risk loss on a new scenario from the same stratum is ≤ q (calibrated quantile).

**Not valid without extra assumptions:**

- "Provable fairness improvement on test users"  
- Cross-dataset transfer (ML-1M → LastFM)  
- Cross-model transfer without recalibration  

---

## Classification

| Overall | **VIABLE_WITH_LIMITATIONS** |
|---|---|
| MATHEMATICALLY_VIABLE | Bounded losses on [0,1]; scenario-holdout calibration |
| LIMITATIONS | Small n, family heterogeneity, monotonicity unproven, rollout correlation |
| NOT_CURRENTLY_JUSTIFIED | Global CRC guarantee across datasets/models without recalibration |

**CRC_MAPPING = LIMITED**

Do not write "provable guarantee" in paper until monotonicity is demonstrated on scripted trajectories and holdout coverage is measured empirically.

---

## Next steps (design only)

1. Implement AFD on logged trajectories (scripted B0–B3 first).  
2. Simulate λ-sweeps on oracle trajectories; plot empirical loss vs λ.  
3. Hold out 4 diversify bases for calibration; measure miscoverage on remaining 8.  
4. Document failure if monotonicity reverses.
