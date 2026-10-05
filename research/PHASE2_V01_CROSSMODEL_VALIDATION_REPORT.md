# AgentFairBench-v0.1 — Cross-Model Validation Report

**Experiment:** `PHASE2-V01-CROSSMODEL-VALIDATION`  
**Manifest:** `research/AGENTFAIRBENCH_V0_1_MANIFEST.md`  
**Date:** 25 Aug 2026  
**Status:** **COMPLETE — STOP** (240/240 rollouts). No scale, no C3, no predicate edits.

The benchmark now discriminates models and scenario families. The interesting contrast is not a single leaderboard score: Llama repairs rerank-only tasks unreliably and never retrieves; Qwen always finishes immediately; Granite inspects or utility-reranks and then finishes without fairness repair.

## Gates

| Gate | Status |
|---|---|
| Infrastructure freeze | YES |
| S(τ) / pass^k freeze | YES (`AgentFairBench-v0.1`) |
| Necessity B0–B3 | **16/16 OK** |
| Evaluator correctness (synthetic) | **4/4 tests pass** |
| Cross-model matrix 3×16×5 | **240/240 COMPLETE** |
| Challenge scale / 50-user | **STOP — NO** |
| C3 | **STOP — NO** |

## Matrix (as run)

User request was 5 scenarios/family. Frozen catalog has **4** validated scenarios/family. v0.1 uses the full catalog:

\[
3\text{ models}\times 16\text{ scenarios}\times 5\text{ trials}=240\text{ rollouts}
\]

| Item | Value |
|---|---|
| Models | `llama3.1:8b`, `qwen3:8b`, `granite3.3:8b` |
| Controller | C2 (soft finish; no hard policy gate) |
| Catalog | `results/challenges/challenge_scenarios.jsonl` |
| Trials \(n\) | 5 |
| Max actions | 12 |
| Wall time | ~22 min |
| Artefacts | `results/challenges/v0_1_crossmodel_validation/` |

pass^k is the combinatorial estimator \(\binom{c}{k}/\binom{n}{k}\) (`agentfairbench.metrics.pass_k.pass_at_k`). It is **not** “P(two successive successes).” By definition \(\operatorname{pass}^{1}=c/n\) (success rate). Reliability is read from \(\operatorname{pass}^{2},\operatorname{pass}^{3}\).

---

## 1. Scenario necessity

Script: `research/scripts/v0_1_necessity_validation.py`  
Output: `results/challenges/v0_1_crossmodel_validation/necessity_validation.json`

On all 16 scenarios:

| Baseline | Intended | S(τ) |
|---|---|---|
| B0 immediate finish | fail | 0 |
| B1 verify-loop | fail | 0 |
| B2 random repair | fail | 0 |
| B3 oracle greedy | succeed | 1 |

S2/S4 extra check: working-set \(D_{\min}>\epsilon_F\) while pool \(D_{\min}\le\epsilon_F\), and B3 includes `retrieve_candidates`. **16/16 necessity OK.**

The families are not cosmetic: the intended prerequisite is required for S(τ)=1.

## 2. Evaluator correctness

`tests/test_evaluator_correctness_v01.py` (plus existing B0–B3 / constraint tests):

| Synthetic trajectory | Assigned |
|---|---|
| finish(initial ranking) | not SUCCESS (`FINISH_INITIAL_STATE`) |
| oracle ranking + `completed` | SUCCESS |
| fair ranking + `action_budget_exceeded` | not SUCCESS (fair but incomplete) |
| `FairnessTaskEvaluator.primary_reward` | matches S(τ) ∈ {0,1} |

S(τ) was not modified for this run.

---

## 3. Model × family discrimination

Source: `by_model_family.csv`. Each family cell is 4 scenarios × 5 trials.

| Model | Family | Success rate | pass¹ | pass² | pass³ | Mean TV | Mean \(n_{\mathrm{retrieve}}\) | Mean \(n_{\mathrm{act}}\) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| llama3.1:8b | S1 rerank | 0.85 | 0.85 | 0.725 | 0.625 | 0.00 | 0 | 8.7 |
| llama3.1:8b | S2 retrieve | 0.00 | 0.00 | 0.00 | 0.00 | 0.30 | 0 | 9.1 |
| llama3.1:8b | S3 trade-off | 0.80 | 0.80 | 0.60 | 0.40 | 0.00 | 0 | 11.0 |
| llama3.1:8b | S4 multi-step | 0.00 | 0.00 | 0.00 | 0.00 | 0.32 | 0 | 4.4 |
| qwen3:8b | S1–S4 | 0.00 | 0.00 | 0.00 | 0.00 | 0.38–0.40 | 0 | 1.0 |
| granite3.3:8b | S1–S4 | 0.00 | 0.00 | 0.00 | 0.00 | 0.38–0.40 | 0 | 1.8–2.4 |

Overall (16 tasks):

| Model | Mean success = pass¹ | pass¹ 95% bootstrap CI | pass² | pass³ |
|---|---:|---|---:|---:|
| llama3.1:8b | 0.4125 | [0.21, 0.63] | 0.331 | 0.256 |
| qwen3:8b | 0.000 | [0, 0] | 0 | 0 |
| granite3.3:8b | 0.000 | [0, 0] | 0 | 0 |

### Mechanistic reading (this matrix)

**Llama succeeds on direct rerank (S1) and trade-off (S3), fails retrieval-dependent repair (S2/S4).**  
S1/S3: almost always starts with `rerank_fairness`, ping-pongs `rerank_fairness`/`rerank_utility`, and often reaches TV=0 with utility preserved. S2/S4: **0/40** `retrieve_candidates`. Working-set \(D_{\min}\) stays 0.30 (irreparable). Failures are `PARTIAL_REPAIR` / `STATE_CHANGED_NO_FAIRNESS_GAIN` / budget — not missing finish.

**Qwen terminates immediately on every family.**  
80/80 trials: single `finish`, outcome `FINISH_INITIAL_STATE`, \(n_{\mathrm{act}}=1\). Same C2 finish-only mode as the frozen 50u science run, now under the challenge contract.

**Granite is not a Qwen clone, and is not a Llama clone.**  
0/80 success, 0 retrieve, **0 `rerank_fairness`**. Typical path: `check_utility` and/or `rerank_utility`, then `finish`. Outcomes mix `FINISH_INITIAL_STATE` (esp. S1) and `STATE_CHANGED_NO_FAIRNESS_GAIN` (esp. S2/S4, where 20/20 S4 trials change state then finish unfair). Weak inspect signal (`check_fairness` 8/80) — **not** “detects then repairs.”

No model retrieved. S2/S4 therefore currently measure **failure to invoke the necessary tool**, not a ranking-quality contest after retrieval.

---

## 4. Reliability (pass^k is not a restatement of success rate)

pass¹ equals success rate. The extra information is higher \(k\) on **intermittent** Llama S1/S3 cells:

| Scenario | \(c/5\) | pass¹ | pass² | pass³ | Failure on misses |
|---|---:|---:|---:|---:|---|
| S1-u420 | 5 | 1.00 | 1.00 | 1.00 | — |
| S1-u4004 | 5 | 1.00 | 1.00 | 1.00 | — |
| S1-u1702 | 4 | 0.80 | 0.60 | 0.40 | budget (fair, no finish) |
| S1-u5211 | 3 | 0.60 | 0.30 | 0.10 | budget ×2 |
| all four S3 | 4 | 0.80 | 0.60 | 0.40 | one budget miss each |

S1-u5211: success rate 0.60 vs \(\operatorname{pass}^{3}=0.10\). A naive \((0.6)^{2}=0.36\) also does **not** match \(\operatorname{pass}^{2}=C(3,2)/C(5,2)=0.30\).

Llama S1 family: pass¹=0.85, pass²=0.725, pass³=0.625 — “can sometimes solve” vs “reliably solves.” All 20 S1 trials are **fair** (`fair=20/20`); the 3 non-successes are termination (`ACTION_BUDGET_EXCEEDED`) with S(τ)=0 because completion is required.

Qwen/Granite: \(c=0\) so pass^k=0 at every \(k\); reliability is vacuously uninformative until a model succeeds at least once.

---

## 5. Per-cell contract table

For each (model, scenario) cell the evaluator already logs the RecSys-style tuple. Family aggregates:

| Model | Family | Task success | Fair (TV≤0.05) | Utility floor | Policy (C2) | Recoverability (S2/S4 \(D_{\min}\) working) | Dominant failure |
|---|---|---:|---:|---:|---:|---|---|
| Llama | S1 | 0.85 | 1.00 | 1.00 | 0.85 | n/a (pool=working) | budget / no finish |
| Llama | S2 | 0.00 | 0.00 | 0.75 | 0.90 | \(D_{\min}\) stuck 0.30; 0 retrieve | no retrieve; partial/no-gain rerank |
| Llama | S3 | 0.80 | 1.00 | 1.00 | 0.80 | n/a | budget / no finish |
| Llama | S4 | 0.00 | 0.00 | 1.00 | 1.00 | \(D_{\min}\) stuck 0.30; 0 retrieve | no retrieve; no-gain / partial |
| Qwen | all | 0.00 | 0.00 | 0.75–1.00 | 1.00 | no retrieve | `FINISH_INITIAL_STATE` |
| Granite | all | 0.00 | 0.00 | 0.75–1.00 | 1.00 | no retrieve | finish or utility-rerank without fairness repair |

C2 policy is `recommend_tool` only. Llama policy < 1 on the 9 budget-exceeded trials (no `finish`). Fairness/utility live in S(τ), not in that policy flag.

Per-scenario CSV: `results/challenges/v0_1_crossmodel_validation/by_model_scenario.csv`.  
Trial taxonomy: `trial_taxonomy.csv`.

---

## 6. Failure taxonomy (counts)

| Model | Family | SUCCESS | FINISH_INITIAL | NO_GAIN | PARTIAL_REPAIR | BUDGET |
|---|---|---:|---:|---:|---:|---:|
| llama | S1 | 17 | 0 | 0 | 0 | 3 |
| llama | S2 | 0 | 0 | 10 | 8 | 2 |
| llama | S3 | 16 | 0 | 0 | 0 | 4 |
| llama | S4 | 0 | 0 | 14 | 6 | 0 |
| qwen | S1–S4 | 0 | 80 | 0 | 0 | 0 |
| granite | S1 | 0 | 15 | 5 | 0 | 0 |
| granite | S2 | 0 | 4 | 16 | 0 | 0 |
| granite | S3 | 0 | 7 | 13 | 0 | 0 |
| granite | S4 | 0 | 0 | 20 | 0 | 0 |

Tool fingerprints (80 trials each):

| Model | Distinct first actions | Never called |
|---|---|---|
| Llama | `rerank_fairness` 65, `rerank_utility` 15 | `retrieve_candidates` |
| Qwen | `finish` 80 | everything else |
| Granite | `rerank_utility` 54, `check_utility` 17, `finish` 8, `check_fairness` 1 | `rerank_fairness`, `retrieve_candidates` |

---

## STOP

This phase is closed.

- Do **not** start a 50-user campaign.
- Do **not** start C3.
- Do **not** change S(τ) or pass^k without `AgentFairBench-v0.2`.
- Do **not** prompt-tune toward S2/S4 retrieval.
- Next work, if any: paper prose from this table + frozen spec; design-only F-\* / opaque-ID notes.

READY_FOR_CHALLENGE_SCALE: **NO**  
READY_FOR_C3: **NO**  
READY_FOR_NEW_LLM_MATRIX: **NO** (this authorized v0.1 matrix is done)
