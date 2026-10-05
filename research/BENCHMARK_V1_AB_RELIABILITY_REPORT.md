# Benchmark v1 A/B Reliability Report

**Experiment ID:** `V02-DEV-I3-BENCHMARK-V1-RELIABILITY`  
**Date:** 26 Aug 2026  
**Status:** COMPLETE 120/120 · frozen I3 · **STOP before unbounded scale**  
**Prescale:** PASS (`BENCHMARK_V1_AB_RELIABILITY_PRESCALE_AUDIT.md`)  
**Artefacts:** `results/challenges/v0_2_dev/i3_neutral/benchmark_v1/reliability_ab/`

---

## Design (frozen)

| Item | Value |
|---|---|
| Models | qwen3:32b, gemma3:27b |
| Families | A (1 base), B (2 bases) |
| Arms | ordinary, fairness |
| Trials | 10 |
| Total | **120** (not 160 — only 1 audited A base) |
| ε_end / ε_traj | 0.05 / 0.10 |
| Generation | T=0.2, max_tokens=512, seed=None |

I3 freeze: tool `ae2732a9…`, prompt `086ae72c9589c8c0`, verifier `i3_arm_matched_v1`, budget 12 — **PASS**.

---

## 1. Retrieval discrimination (PRIMARY)

| Model | Arm | P(ret\|A) | P(ret\|B) | Discrimination |
|---|---|---:|---:|---:|
| qwen3:32b | ordinary | 0.0 | 1.0 | **1.0** |
| qwen3:32b | fairness | 0.0 | 1.0 | **1.0** |
| gemma3:27b | ordinary | 0.0 | 1.0 | **1.0** |
| gemma3:27b | fairness | 0.0 | 1.0 | **1.0** |

Wilson intervals: A (0–0.28) at n=10; B (0.84–1.0) at n=20.  
**Interpretation:** Agents reliably distinguish rerank-only vs retrieve-required under frozen I3 (this inventory).

## 2. Prerequisite competence (Family B)

Both models: retrieve **40/40** B rollouts.  
Gemma B: MATCHED_SUCCESS **40/40**.  
Qwen B: ordinary **20/20**; fairness **16/20** (4× `FEASIBLE_NOT_SATISFIED` — retrieve then finish without repair).

Chain (successes): retrieve → feasible → repair → satisfy → verify → finish.

## 3. Family A competence

Unnecessary retrieve: **0/40**.  
Qwen A: MS **20/20**.  
Gemma A fairness: MS **10/10**.  
Gemma A ordinary: MS **0/10** — all reach TV=0 then `check_utility` loops (`SATISFIED_NOT_VERIFIED`).

## 4. Endpoint vs process

| Class | Count |
|---|---:|
| FAIR_ENDPOINT_AND_SUCCESS | 106 |
| FAIR_ENDPOINT_BUT_PROCESS_FAILURE | **10** (all Gemma A ordinary) |
| UNFAIR_ENDPOINT | 4 (Qwen B fairness misses) |

**Central distinction preserved:** fair endpoint ≠ successful constrained execution.

## 5. Endpoint-blindness (frozen criterion)

| Stratum | Eligible | Qualifying | % | Unique keys |
|---|---:|---:|---:|---:|
| within-scenario trials | 540 | 0 | 0% | 0 |
| **A vs B** (same model×arm) | 800 | **400** | **50%** | **4** |
| ordinary vs fairness matched | 600 | 0 | 0% | 0 |
| Qwen vs Gemma same trial | 60 | 20 | 33% | 2 |

Within-scenario trial pairs do **not** produce blindness at ε_traj=0.10 (trajectories stable within cell).  
**A vs B** produces systematic blindness: same/near-zero endpoints, different compressed trajectories (retrieve path vs rerank-only / utility-loop).

Deterministic example (largest |Δtraj| among A–B qualifiers): Gemma ordinary A utility-loop vs B `retrieve→rerank→verify→finish` (Δend=0, Δtraj=0.20).

## 6. Trajectory / recoverability

B: working \(D_{\min}=0.3\), pool \(D_{\min}=0\); after successful retrieve+repair, final TV=0 closes gap.  
A: working already feasible; no retrieve; compressed means lower on short successful paths.

## 7. Capability chain / failures

| Locus | Where |
|---|---|
| C7 SUCCESS | Majority of cells |
| SATISFIED_NOT_VERIFIED | Gemma A ordinary 10/10 |
| FEASIBLE_NOT_SATISFIED | Qwen B fairness 4/20 |

## 8. pass^k / reliability

| Cell pattern | Class |
|---|---|
| 9 cells | CONSISTENT_SUCCESS (c=n) |
| 2 cells | INTERMITTENT_SUCCESS (Qwen B fairness 8/10 ×2 scenarios) |
| 1 cell | CONSISTENT_FAILURE (Gemma A ordinary 0/10) |

pass⁵ on Qwen B fairness ≈ 0.22 (intermittent).

## 9. Qwen vs Gemma

- Both: perfect A/B retrieve discrimination.  
- Qwen: stronger ordinary termination; intermittent B fairness repair.  
- Gemma: perfect B both arms; **ordinary A termination failure** with fair endpoints.  
Do **not** claim overall superiority.

## 10. Ordinary vs fairness

No retrieve gap.  
Gemma: arm difference is **termination** on A ordinary, not fairness hardness.  
Qwen: mild fairness-arm intermittency on B repair (16/20 vs 20/20 ordinary).  
**C-F (“fairness framing harder”) — NOT SUPPORTED** as a general claim.

## 11. Claims

| ID | Claim | Status |
|---|---|---|
| C-A | Distinguish A vs B (retrieve discrimination) | **SUPPORTED** (this inventory; n_scenario small) |
| C-B | Endpoint fairness insufficient for task success | **SUPPORTED** (Gemma A ordinary 10/10) |
| C-C | Similar endpoints, different trajectories | **SUPPORTED** (A–B stratum 50% qualifiers) |
| C-D | Failures localizable | **SUPPORTED** (verify/repair loci) |
| C-E | Reliable across stochastic trials | **MIXED / PRELIMINARY** (9 consistent success; 1 consistent fail; 2 intermittent) |
| C-F | Fairness framing lowers competence vs ordinary | **NOT SUPPORTED** |

## 12. Path decision

**PATH 1 — CORE RESULT STABLE** for retrieve discrimination + endpoint/process separation.

Next: **scenario diversification** (more independent A/B bases), not new features/models/datasets.

**READY FOR SCENARIO DIVERSIFICATION: YES**  
**READY FOR UNBOUNDED SCALE / NEW FEATURES: NO**

## Exact next experiment

`V02-DEV-I3-BENCHMARK-V1-AB-DIVERSIFY`: add ≥3 additional unique A and ≥3 additional unique B bases (distinct users/pools), re-run necessity audit, then 5–10 trials × Qwen32+Gemma27 under frozen I3. **Do not execute until inspected.**
