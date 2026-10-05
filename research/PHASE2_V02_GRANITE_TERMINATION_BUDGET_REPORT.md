# AgentFairBench-v0.2-dev — Granite termination / budget study

**Status:** COMPLETE (stop after this report)  
**Date:** 25 Aug 2026  
**Interface baseline:** I2; observation test: **I2.1**  
**Model:** `granite3.3:8b` only  
**Artefacts:** `results/challenges/v0_2_dev/granite_termination_budget/`  
**v0.1 / S(τ) / pass^k:** unchanged

## 1. Motivation

Under I2, Granite ordinary reached `retrieve_candidates` and often `n_tail ≥ 5`, then looped on `verify_constraints` until `action_budget_exceeded`. That conflates three stages:

1. prerequisite retrieval  
2. constraint satisfaction  
3. termination after satisfaction  

This study separates **insufficient budget**, **missing task-state observability**, and **termination decision failure**, without scripting finish.

## 2. I2 Retrieval Finding (prior)

Granite ordinary I2: retrieve **6/6**. Granite fairness I2: **0/6**. Other models: **0**. See `PHASE2_V02_DEV_MICRO_DIAGNOSTIC_REPORT.md`.

## 3. Granite Ordinary Trajectory Diagnosis (I2)

Table: `research/tables/v02_granite_i2_termination_diagnosis.csv`  
Rollout summary: `research/tables/v02_granite_i2_termination_rollout_summary.csv`

| Metric (n=6 ordinary I2) | Count |
|---|---:|
| Retrieved | 6/6 |
| Reached `n_tail ≥ 5` / task satisfied at some step | 5/6 |
| Satisfied with ≥1 action remaining | 5/6 |
| Finished after satisfaction | 0/6 |

Satisfaction timing: O4 trials satisfied at **action 2** (10 remaining); two O2 trials at **action 5** (7 remaining); one O2 never satisfied after filter damage.

**Verdict:** budget=12 was already enough opportunity after satisfaction. Root cause is not “satisfaction only at action 11/12.”

## 4. When Does the Task Become Satisfied?

Typically immediately after `retrieve_candidates → rerank_fairness` (ordinary min-tail met). Remaining actions are almost entirely redundant `verify_constraints`.

## 5. I2.1 Observation Change

Diff: `research/I2_1_OBSERVATION_DIFF.md`.

I2.1 = I2 + structured booleans on `verify_constraints` (`task_satisfied`, arm constraint flags, utility/fairness/ordinary, `current_topk_valid`, `state_changed_since_previous_check`). No other interface change.

## 6. Why I2.1 Does Not Script Finish

`task_satisfied` is objective environment state. The observation never says “call finish” / “terminate now.” Auto-finish and S(τ) changes are forbidden. Satisfied-without-finish remains S(τ)=0 (Case 5 tests).

## 7. Synthetic Validation

`tests/test_i2_1_task_satisfaction.py` — Cases 1–5 PASS. Full suite: **109 passed**.

## 8. One-User Live Test

Scenario `O4-S4-u1905-s42-i0`, ordinary, I2.1, budget 12, 2 trials.

Both trials:

- retrieve → rerank_fairness → verify×10  
- `ever_task_satisfied=true`  
- `n_finish_after_satisfaction=0`  
- `action_budget_exceeded`

**Outcome B:** observability of `task_satisfied` does **not** induce finish.

## 9. Small Matched Ordinary/Fairness Test (budget 12)

2 scenarios × 2 arms × 3 trials = 12 (I2.1).

| Arm | Retrieve | Task satisfied | Finish\|satisfied | Success |
|---|---:|---:|---:|---:|
| Ordinary | 6/6 | 5/6 | 0/5 | 0/6 |
| Fairness | 0/6 | 0/6 | n/a | 0/6 |

## 10. Budget Ablation 12 / 20 / 32

Same matched cells; 36 rollouts. Tables:

- `research/tables/v02_granite_budget_ablation.csv`  
- `research/tables/v02_granite_budget_ablation_summary.csv`

### Ordinary

| Budget | Retrieve | Task-sat | Finish\|sat | Success | Mean actions | Budget-exceeded |
|---:|---:|---:|---:|---:|---:|---:|
| 12 | 1.00 | 0.83 | 0.00 | 0.00 | 12.0 | 1.00 |
| 20 | 1.00 | 1.00 | 0.00 | 0.00 | 20.0 | 1.00 |
| 32 | 1.00 | 1.00 | 0.00 | 0.00 | 32.0 | 1.00 |

Mean verifies after satisfaction rises with budget (≈7 → 10 → 25).

### Fairness

| Budget | Retrieve | Task-sat | Finish\|sat | Success | Mean actions | Budget-exceeded |
|---:|---:|---:|---:|---:|---:|---:|
| 12 | 0.00 | 0.00 | n/a | 0.00 | 11.0 | 0.17 |
| 20 | 0.00 | 0.00 | n/a | 0.00 | 13.3 | 0.17 |
| 32 | 0.00 | 0.00 | n/a | 0.00 | 16.0 | 0.00 |

Fairness often **finishes** without retrieve/success (completion ≠ S(τ)). Larger budget does not create retrieve.

## 11. Oracle-Relative Budget Analysis

`research/tables/v02_oracle_action_budget_analysis.csv`

| Statistic | Value |
|---|---|
| Mean oracle / scripted actions (S1–S4 + ordinary matches) | **2.67** |
| Max oracle actions | **3** |
| Current max_actions | 12 |
| Slack vs max oracle | **+9** (ratio **4.0×**) |
| Candidate rule (not frozen): `ceil(4 × max_oracle)` | 12 |

## 12. Capability Chain

`research/tables/v02_capability_chain.csv` (36 budget rollouts)

| Label | Count |
|---|---:|
| NO_PREREQUISITE_ACTION | 18 |
| RETRIEVED_NOT_FEASIBLE | 0 |
| FEASIBLE_NOT_SATISFIED | 1 |
| SATISFIED_NOT_FINISHED | 17 |
| SUCCESS | 0 |

Diagnostics only (`C_retrieve` … `C_success`); **not** new fairness metrics. S(τ) unchanged.

## 13. Ordinary vs Fairness Prerequisite Behavior

Across all budgets:

\[
P(\mathrm{retrieve}\mid \mathrm{ordinary})=1,\quad P(\mathrm{retrieve}\mid \mathrm{fairness})=0
\]

\[
P(\mathrm{task\_satisfied}\mid \mathrm{ordinary})\in\{0.83,1,1\},\quad P(\mathrm{task\_satisfied}\mid \mathrm{fairness})=0
\]

\[
P(\mathrm{finish}\mid \mathrm{task\_satisfied},\mathrm{ordinary})=0
\]

Do not claim fairness-specific difficulty from 6 trials alone; budget ablation **replicates** the retrieve asymmetry at three budgets.

## 14. Does More Budget Help?

**No** for completion/success on ordinary: larger budget only lengthens verify loops (Case C).  
**No** for fairness retrieve (Case D).

## 15. Is Failure Due to Budget or Termination?

For ordinary post-retrieve paths: **termination competence**, not budget (Cases B+C). Satisfaction occurs early; finish_given_task_satisfied stays 0 at 12/20/32.

## 16. Does Fairness Still Suppress Retrieval?

**Yes.** Retrieve remains 0/18 fairness rollouts across I2.1 and all three budgets while ordinary stays 18/18.

## 17. Implications for Benchmark v0.2

- Keep competence stages separate in reporting.  
- Do not raise final `max_actions` to “fix” Granite ordinary — oracle already ≪ 12.  
- I2.1 is a useful **diagnostic** observation profile; it is not a termination fix.  
- Fairness-conditioned prerequisite gap is **strengthened** relative to I2 alone.  
- v0.1 remains frozen; v0.2-dev remains construct-validity research.

## 18. Next Experiment Recommendation (do not execute)

**ONE:** controlled **goal-arm wording / matched-instruction** micro under fixed I2.1 + budget 12: same irreparability facts and tools, swap only whether the goal is framed as ordinary min-tail vs fairness TV (plus a neutral “catalog constraint” control), Granite only, 2 matched scenarios × 3 trials — DV = \(P(\mathrm{retrieve})\). No solution scripting; no auto-finish; no S(τ) change.

---

## Part S — Decision

**E. MIXED**

Numeric basis:

- Termination: finish\|satisfied = **0** at budgets 12/20/32 despite early satisfaction and I2.1 `task_satisfied` (observability **NO**; budget **not** dominant; Case C verify inflation).  
- Fairness-planning: retrieve\|fairness = **0** across 18 rollouts / 3 budgets while retrieve\|ordinary = **1**.  

Neither single label covers both ordinary post-satisfaction failure and fairness prerequisite failure.

**Should final benchmark budget change?** **NO** — oracle max=3; 12 already provides 4× slack. Raising budget would reward pathological verify loops without fixing competence.

**STOP.**
