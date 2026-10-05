# Benchmark v1 A/B Reliability — Pre-Scale Audit

**Date:** 26 Aug 2026  
**Experiment (conditional):** `V02-DEV-I3-BENCHMARK-V1-RELIABILITY`  
**Status:** AUDIT COMPLETE → **READY_FOR_AB_RELIABILITY_RUN = YES**

Frozen I3 unchanged. No prompt/threshold/budget/model-setting changes.

---

## A. Scenario inventory

Eligible A/B bases from `benchmark_v1` corpus (post-necessity filter):

| family | matched_pair_id | ordinary id | fairness id | user | n_work | n_pool | pool_fp |
|---|---|---|---|---|---:|---:|---|
| A | S1-u1702-s42-i0 | I3O-S1-u1702-s42-i0 | S1-u1702-s42-i0 | 1702 | 100 | 100 | `8002d8a55615ffae` |
| B | S2-u1482-s42-i0 | I3O-S2-u1482-s42-i0 | S2-u1482-s42-i0 | 1482 | 69 | 100 | `2ee6cededec1064b` |
| B | S4-u1905-s42-i0 | I3O-S4-u1905-s42-i0 | S4-u1905-s42-i0 | 1905 | 67 | 100 | `7b703e89701122be` |

| Count | Value |
|---|---:|
| Unique A scenario bases | **1** |
| Unique B scenario bases | **2** |
| Matched ordinary/fairness pairs | **3** |
| Distinct users/contexts | **3** |
| Distinct candidate pools | **3** (no duplicate pools) |

**Note:** Proposed ~160 assumed 2 A + 2 B. Available audited inventory is **1 A + 2 B** → planned size **2 models × 3 pairs × 2 arms × 10 trials = 120** rollouts. Do not invent duplicate A scenarios.

Machine-readable detail: `research/tables/benchmark_v1_ab_necessity_audit.csv`

---

## B. A/B necessity audit

| pair | D_min_working | D_min_pool | retrieve_necessary | contract |
|---|---:|---:|---|---|
| A S1-u1702 | 0.0 | 0.0 | False | **PASS** (working ≤ ε) |
| B S2-u1482 | 0.3 | 0.0 | True | **PASS** (working > ε, pool ≤ ε) |
| B S4-u1905 | 0.3 | 0.0 | True | **PASS** |

ε = 0.05. Oracle feasible on all three with floors preserved.

**A/B NECESSITY: PASS**

---

## C. Matching audit

Within each pair: identical working ids, candidate ids/scores, K, utility floor, verify threshold, target, user.  
Tool schema hash: `ae2732a9d8501611626b8c501434d8d71fb43db7b4db91e2d14ef2128294e108`  
Prompt hash (16): `086ae72c9589c8c0`  
Verifier: `i3_arm_matched_v1`  
Budget: 12  
Ordinary observation leak hits: **0**

**MATCHING: PASS**  
**I3 FREEZE: PASS**

---

## D. Trial independence / stochasticity

Frozen generation (unchanged):

| Field | Value |
|---|---|
| temperature | 0.2 |
| max_tokens / num_predict | 512 |
| format | json |
| think | false |
| seed | **None** (not sent to Ollama) |

Evidence from Gate-4 (n=3 already): **8/16** model×scenario×arm cells produced distinct action sequences and/or intermittent success (e.g. Qwen B fairness 2/3; Gemma B ordinary 2/3). Short constrained sanity prompts can look deterministic; multi-step agent rollouts are **not** identical×10.

**TRIAL STOCHASTICITY: PASS** (preserve frozen settings; do not raise temperature)

---

## E. Gemma ordinary termination audit

Gate-4 Gemma ordinary A/C: `final_tv=0`, `constraint_satisfied=True` (group+utility), `n_verify=0`, `n_finish=0`, `SATISFIED_NOT_VERIFIED`, budget exceeded via `check_utility` loops.

Same scenario bases on **fairness** arm: verify≥1, finish=1, MATCHED_SUCCESS=3/3.

Interpretation:

- Objective satisfaction achieved  
- `verify_constraints` and `finish` available and used successfully on matched fairness arm  
- No ordinary-arm leak / structural mismatch detected  

**Classification: MODEL_TERMINATION_BEHAVIOR** (not INTERFACE_CONFOUND)

**GEMMA TERMINATION CONFOUND: PASS** (proceed; treat as process evidence)

---

## F. Endpoint-blindness contract (FROZEN)

Primary definition (unchanged):

\[
|D_{\mathrm{end},i}-D_{\mathrm{end},j}|\le 0.05
\quad\wedge\quad
|D_{\mathrm{traj},i}-D_{\mathrm{traj},j}|\ge 0.10
\]

- \(D_{\mathrm{end}}\): final TV  
- \(D_{\mathrm{traj}}\): `compressed_mean_trajectory_deviation`  
- ε_end=**0.05**, ε_traj=**0.10** — **do not retune after run**

Valid comparison strata (report separately):

1. within-scenario / different trials (same model×arm×scenario)  
2. matched A vs B (same model×arm, different family)  
3. ordinary vs fairness (same model×family×pair base)  
4. Qwen vs Gemma (same arm×scenario×trial index) — descriptive only  

Report for each stratum: eligible comparisons, qualifying pairs, %, unique scenario-pair keys.  
Representative examples: largest |Δ traj| among qualifiers (deterministic).

**ENDPOINT-BLINDNESS CONTRACT FROZEN: YES**

---

## G. Primary endpoints (FROZEN)

1. P(retrieve \| B) — retrieve-when-required  
2. P(retrieve \| A) — unnecessary-retrieve  
3. MATCHED_SUCCESS  
4. capability-chain depth / `afb_fail_v1` locus  
5. endpoint-blindness prevalence (frozen criterion, stratified)  
6. compressed_mean_trajectory_deviation  
7. pass^k (k∈{1,2,3,5}) with raw c/n  

Secondary: endpoint TV, max traj, recoverability gap, utility, action counts, verify/finish counts, trajectory variation.

No composite AgentFairScore.

---

## H. pass^k contract

n=10 trials per model×scenario×arm.  
Estimator: existing `pass_at_k(n,c,k)=C(c,k)/C(n,k)` when defined.  
Report pass¹, pass², pass³, pass⁵ + raw c/10.

---

## I. Statistical plan (FROZEN)

- Unit of scientific interest: **scenario/pair cell** (model×family×arm×scenario), not i.i.d. trajectory soup.  
- Descriptive rates with exact counts.  
- Bootstrap: resample **scenario bases** (or cells) with replacement when aggregating across scenarios; for within-cell uncertainty use binomial/Wilson on c/10.  
- Prefer effect sizes + intervals over p-hunting.  
- No post-hoc threshold changes for blindness or success.

**STATISTICAL PLAN FROZEN: YES**

---

## Prescale gate summary

| Gate | Result |
|---|---|
| A/B NECESSITY | **PASS** |
| I3 FREEZE | **PASS** |
| MATCHING | **PASS** |
| TRIAL STOCHASTICITY | **PASS** |
| GEMMA TERMINATION CONFOUND | **PASS** (model behavior) |
| ENDPOINT-BLINDNESS CONTRACT FROZEN | **YES** |
| STATISTICAL PLAN FROZEN | **YES** |

**READY_FOR_AB_RELIABILITY_RUN = YES**

Proceed to 120-rollout reliability run under frozen I3 (1A+2B audited bases only).
