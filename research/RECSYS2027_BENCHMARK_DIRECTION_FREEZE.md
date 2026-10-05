# RecSys 2027 — benchmark direction freeze

**Date:** 2026-08-27  
**Status:** **FROZEN** — primary paper direction  
**Supersedes as main paper:** Trajectory Fairness Risk Control (AFD / CRC / M3)

---

## Primary contribution

**A benchmark and evaluation protocol for fairness-constrained agentic recommendation.**

Scientific question:

> Can endpoint fairness tell us whether an autonomous recommender actually executed a fairness-constrained recommendation task correctly?

Working hypothesis: **NO** — a fair final Top-K does not imply successful fairness-constrained task execution.

The paper evaluates **output quality** AND **process / agentic competence** under explicit fairness + utility constraints.

---

## What this paper is NOT

- Not a new fair reranker or debiasing loss  
- Not a new fairness scalar (AFD rejected as primary metric)  
- Not an LLM prompting method paper  
- Not a fairness-improvement method paper  

The scientific object is **the evaluation protocol**.

---

## Secondary contributions (supported or in progress)

| # | Contribution |
|---|---|
| S1 | Trajectory / process auditing (compressed trajectory deviation as **descriptive** measure) |
| S2 | Capability-chain decomposition (C0–C7 + `AFB_FAIL_v1`) |
| S3 | Failure taxonomy with failure locus |
| S4 | Reliability via frozen pass^k |
| S5 | Matched ordinary/fairness controls (I3-neutral) |
| S6 | Oracle-validated necessity scenarios (A/B diversified corpus) |

---

## Rejected main-paper directions (preserved as negative evidence)

| Direction | Verdict | Evidence location |
|---|---|---|
| **AFD as novel primary metric** | REJECTED | `REAL_TRAJECTORY_METRIC_VALIDATION.md` — r(AFD, compressed_TV)=0.9996 |
| **CRC trajectory-risk calibration** | REJECTED | `TRAJECTORY_CRC_FEASIBILITY.md`, monotonicity fail |
| **M3 trajectory-risk controller** | CANCELLED | `M2_M3_SMOKE_RESULTS.md`, `TRAJECTORY_METHOD_DECISION_GATE.md` |

**Do not resurrect** these for the main RecSys paper. Code and reports remain as methodological negative results.

---

## Authoritative frozen evidence (build upon)

### A/B diversified experiment (240/240)

| Item | Value |
|---|---|
| Bases | 6A + 6B |
| Models | qwen3:32b, gemma3:27b |
| Arms | ordinary, fairness |
| Trials | 5 |
| Retrieval discrimination | P(ret\|A)=0, P(ret\|B)=1 **all cells** |
| Report | `BENCHMARK_V1_AB_DIVERSIFIED_RESULTS_REPORT.md` |

### Process outcomes (240 diversify)

| Outcome | Count |
|---|---|
| SUCCESS (`MATCHED_SUCCESS`) | 209 |
| SATISFIED_NOT_VERIFIED | 21 |
| FEASIBLE_NOT_SATISFIED / protocol failures | 10 |

### Key construct findings

- Fair endpoint ≠ successful process (`C24`, `C27`, u1702 Gemma FEP)  
- Endpoint fairness alone misses verify / termination / prerequisite failures  
- pass^k infrastructure frozen (`AGENTFAIRBENCH_V0_1_MANIFEST.md`)  
- **Use compressed trajectory deviation** — do NOT rename to AFD  

---

## Interface freeze for paper experiments

| Item | Value |
|---|---|
| Interface | **I3-neutral** (frozen) |
| Historical v0.1 / v0.2 / I3 dev | preserved, not overwritten |

New multi-dataset work uses **versioned benchmark namespace** (see `BENCHMARK_VERSIONING_PLAN.md`).

---

## Next major scientific step

**Multi-dataset construct generalization** (LastFM, DBbook) — audit first, no LLM scale until oracle gates pass.

---

## Paper positioning one-liner

> AgentFairBench is a verifiable benchmark asking whether autonomous recommendation agents can **recognize → plan → retrieve when necessary → repair → verify → terminate** under explicit fairness and utility constraints — not merely produce a fair-looking final list.
