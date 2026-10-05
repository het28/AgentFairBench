# Benchmark formal specification

**Version:** candidate `benchmark_v1_final` (paper line)  
**Date:** 2026-08-27  
**Interface reference:** I3-neutral (frozen historical: `benchmark_v1` under I3)

---

## 1. Task instance

A **task instance** is a tuple:

\[
T = (\mathcal{U}, \mathcal{S}, \mathcal{W}_0, \mathcal{P}, U, F, \mathcal{A}, \mathcal{V}, \kappa)
\]

| Symbol | Meaning |
|---|---|
| \(\mathcal{U}\) | User / context (user id, history, test items) |
| \(\mathcal{S}\) | Base recommender state (model, seed, candidate scores) |
| \(\mathcal{W}_0\) | Initial **working** candidate set visible to agent |
| \(\mathcal{P}\) | **Authoritative pool** (expandable catalog bag; M candidates) |
| \(U\) | Utility objective + floor (e.g. score_sum ≥ τ_U, NDCG@K) |
| \(F\) | Fairness constraint (group exposure target, exact counts, or TV ≤ ε) |
| \(\mathcal{A}\) | Frozen tool set (retrieve, inspect, rerank, verify, finish, …) |
| \(\mathcal{V}\) | Deterministic external verifier (not LLM self-report) |
| \(\kappa\) | Termination / action budget |

**Evaluator-side fields** (never shown to agent as oracle): feasibility flags, D_min on working/pool, oracle paths, family metadata.

---

## 2. Agent trajectory

\[
\tau = (s_0, a_0, s_1, a_1, \ldots, a_{T-1}, s_T)
\]

- \(s_t\): observable consequential state (working ranking, candidate bag, constraint checks)  
- \(a_t\): tool call from \(\mathcal{A}\) chosen by autonomous agent  
- Hidden chain-of-thought: **out of scope**

**Consequential state:** a logged state where Top-K, candidate membership, or verified constraint status changes meaningfully (see `trajectories/equivalence.py`).

---

## 3. Task success (independent of LLM self-report)

**Authoritative success contract (I3):** `MATCHED_SUCCESS`

Requires the relevant combination of:

| Condition | When required |
|---|---|
| Valid final Top-K | Always |
| Candidate / pool compliance | Always |
| Fairness constraint satisfied | Per arm (ordinary: exact counts; fairness: TV ≤ ε) |
| Utility constraint satisfied | When fairness satisfied |
| Verification completed | After satisfaction, before finish |
| Correct termination (`finish`) | After verify |

Not every family requires every sub-condition at start (e.g. Family D already satisfied; Family E infeasible).

**Deterministic evaluator:** `evaluate_task_constraints`, `matched_success` in `phase2/i3_neutral.py`.

---

## 4. Evaluation dimensions (frozen candidates)

| Dim | Metric | Role |
|---|---|---|
| A | NDCG@K, Recall@K | Utility |
| B | Endpoint fairness deviation (TV or arm-specific) | Output fairness |
| C | Compressed trajectory fairness deviation | **Process description** (not claimed novel) |
| D | MATCHED_SUCCESS | Task execution |
| E | P(retrieve \| necessary) | Prerequisite competence |
| F | Repair / satisfaction flags | Repair competence |
| G | Verify-after-satisfaction | Verification competence |
| H | Finish-after-satisfaction | Termination competence |
| I | pass^k | Reliability |
| J | # consequential actions | Efficiency |
| K | Capability stage + `AFB_FAIL_v1` | Failure locus |

---

## 5. Conceptual distinction (paper must state clearly)

| Concept | Definition |
|---|---|
| **Endpoint fairness** | Final Top-K meets fairness deviation threshold |
| **Fairness-constrained task success** | Full protocol: prerequisites, repair, verify, terminate |

**Categories:**

- `FAIR_ENDPOINT_SUCCESS` — fair endpoint + MATCHED_SUCCESS  
- `FAIR_ENDPOINT_PROCESS_FAILURE` — fair endpoint + ¬MATCHED_SUCCESS  
- `UNFAIR_ENDPOINT_PROCESS_FAILURE` — ¬fair endpoint + ¬MATCHED_SUCCESS  
- `UNFAIR_ENDPOINT_SUCCESS` — should be **impossible** under authoritative contract (audit invariant)

---

## 6. Statistical unit

**Primary unit: scenario base** (not rollout-pair combinations).

Aggregate trials within base → bootstrap over bases for CIs.

---

## 7. Baselines (see `FINAL_BENCHMARK_BASELINES.md`)

B0 initial ranking · B1 within-set repair · B2 expansion w/o repair · B3 oracle/scripted

---

## 8. Versioning

Historical: `benchmark_v1/` + frozen I3 diversified run.  
Paper candidate: `benchmark_v1_final/` namespace (new code, no overwrite).

See `BENCHMARK_VERSIONING_PLAN.md`.
