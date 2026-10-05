# Benchmark v1 A/B Diversified Results Report

**Experiment:** `V02-DEV-I3-BENCHMARK-V1-AB-DIVERSIFY`  
**Date:** 2026-08-26  
**Status:** complete — 240/240 rollouts, integrity audit PASS  
**Corpus:** 6A + 6B diversified bases (frozen I3)

---

## Executive summary

Retrieval prerequisite discrimination **generalizes across all 12 independent scenario bases** for both Qwen3-32B and Gemma3-27B under both matched arms: P(retrieve|A)=0 and P(retrieve|B)=1 at every scenario-base × model × arm cell (discrimination=1.0). This is the primary Level-5 test and **passes strongly**.

Downstream competence is model-dependent: Qwen achieves high MATCHED_SUCCESS (A 87%, B 97%); Gemma shows fair-endpoint/process failures concentrated in **ordinary arm** (verify loops without finish), especially on one A base (u1702 only) and three B bases. Endpoint-blindness at the **structural A–B pair** level replicates for Gemma (36/36 pairs per arm) but only partially for Qwen (6/36 per arm).

**Decision gate:** OUTCOME 2 — A/B prerequisite structure generalizes; trajectory/process headline effects are model- and arm-specific.

---

## 1. FREEZE / RUN INTEGRITY

| Check | Result |
|---|---|
| Corpus 6A+6B | PASS |
| Tool hash `ae2732a9…108` | PASS |
| Prompt hash16 `086ae72c9589c8c0` | PASS |
| Verifier `i3_arm_matched_v1`, budget 12 | PASS |
| Generation temp=0.2, max_tokens=512, think=false | PASS |
| ε_end=0.05, ε_traj=0.10 | PASS |
| Freeze manifest | `llm_run/freeze_manifest.json` |

## 2. RUN STATUS

| Metric | Value |
|---|---|
| Expected | 240 |
| Completed | 240 |
| Infrastructure failures | 0 |
| Resumption | `--resume` enabled; no duplicates |
| Runtime | ~6.5 h (local Ollama) |

## 3. AUDIT STATUS

| Metric | Value |
|---|---|
| AUDIT PASS | **YES** |
| Unique trial keys | 240 |
| Hidden CoT fields | 0 |
| Trajectory recomputation | PASS |
| Unfair-endpoint-but-success | 0 |

## 4. SCENARIO-LEVEL MAIN RESULTS

| Model | Arm | Family | MS (scenario-mean) | Retrieve (scenario-mean) |
|---|---|---|---|---|
| Qwen3-32B | ordinary | A | 86.7% | 0% |
| Qwen3-32B | ordinary | B | 100% | 100% |
| Qwen3-32B | fairness | A | 86.7% | 0% |
| Qwen3-32B | fairness | B | 93.3% | 100% |
| Gemma3-27B | ordinary | A | 83.3% | 0% |
| Gemma3-27B | ordinary | B | 50.0% | 100% |
| Gemma3-27B | fairness | A | 100% | 0% |
| Gemma3-27B | fairness | B | 96.7% | 100% |

## 5. RETRIEVAL DISCRIMINATION

**Pooled (rollout-level):** discrimination = **1.0** for all four model×arm cells.

**Scenario-base replication:**

| Cell | A bases 0/5 retrieve | A bases >0 | B bases 5/5 | B partial | B 0/5 |
|---|---|---|---|---|---|
| All 4 model×arm | **6/6** | **0/6** | **6/6** | **0/6** | **0/6** |

Bootstrap over scenario bases (1000 resamples): discrimination point=1.0, CI [1.0, 1.0] all cells.

## 6. A-FAMILY RESULTS

- Qwen: 52/60 MS; failures = FEASIBLE_NOT_SATISFIED on u312 (and fairness u312/u4004 intermittently).
- Gemma: 55/60 MS; **all 5 failures = Gemma A ordinary u1702 only** (SATISFIED_NOT_VERIFIED).
- Other 5 A bases: Gemma ordinary MS **25/25** (100%).

## 7. B-FAMILY RESULTS

- Qwen: 58/60 MS (2 FEASIBLE_NOT_SATISFIED on fairness B).
- Gemma: 44/60 MS; failures = SATISFIED_NOT_VERIFIED (14 ordinary), SATISFIED_NOT_FINISHED (2).
- Gemma B ordinary MS **15/30** (50%); B fairness **29/30** (96.7%).

## 8. PREREQUISITE COMPETENCE

Retrieve discrimination perfect. Repair/verify/finish failures are **downstream** of correct prerequisite recognition (especially Gemma verify loops on ordinary arm).

## 9. ENDPOINT FAIRNESS

Among successes: endpoint TV ≈ 0. Among failures: mix of unfair endpoint (10 rollouts, mostly Qwen A repair) and fair endpoint with process failure (21).

## 10. FAIR ENDPOINT / PROCESS FAILURE

| Class | n |
|---|---|
| FAIR_ENDPOINT_AND_SUCCESS | 209 |
| FAIR_ENDPOINT_BUT_PROCESS_FAILURE | 21 |
| UNFAIR_ENDPOINT_AND_FAILURE | 10 |
| UNFAIR_ENDPOINT_BUT_SUCCESS | 0 |

**Unique bases with ≥1 FEP:** 4 — `S1-u1702`, `S2-u1329-kt0`, `S2-u2502-kt3`, `S2-u3041-kt1` (all Gemma ordinary).

## 11. TRAJECTORY FAIRNESS

Successful A mean compressed traj ≈ **0.077**; successful B ≈ **0.174** (B requires retrieve+repair → longer fairness trajectory). This is structural, not “more actions = less fair.”

## 12. ENDPOINT-BLINDNESS — ROLLOUT LEVEL (secondary)

A vs B same model×arm: 1920/3600 eligible pairs qualify (53.3%). Dominated by Gemma (endpoint-matched fair TV=0 with traj diff ≥0.10).

Within-scenario trial pairs: **0/480** qualify (negative control PASS).

## 13. ENDPOINT-BLINDNESS — SCENARIO LEVEL (primary)

Structural A–B pairs (36) with ≥1 qualifying rollout:

| Condition | n/36 |
|---|---|
| Qwen ordinary | 6 |
| Qwen fairness | 6 |
| Gemma ordinary | **36** |
| Gemma fairness | **36** |

## 14. CROSS-CONDITION REPLICATION

Of 36 structural A–B pairs:

| Conditions showing blindness | n pairs |
|---|---|
| 4/4 | 6 |
| 2/4 | 30 |
| 0–1/4 | 0 |

Blindness co-occurs with Gemma (all arms); Qwen contributes in ~17% of structural pairs.

## 15. RECOVERABILITY (exploratory)

B bases span D_min_working ∈ {0.1…0.5}. Gemma B ordinary MS drops on harder bases (e.g. kt0, kt3, kt1) but retrieve remains 5/5 everywhere. No dose-response claim (n=1 base per severity).

## 16. CAPABILITY CHAIN

| Model | Dominant success stage | Failure locus |
|---|---|---|
| Qwen | C7 (SUCCESS) | C2 repair (A) |
| Gemma | C7 (99/120) | C4 verify (19), C5 finish (2) |

## 17. FAILURE TAXONOMY

| afb_fail_v1 | n |
|---|---|
| SUCCESS | 209 |
| SATISFIED_NOT_VERIFIED | 19 |
| FEASIBLE_NOT_SATISFIED | 10 |
| SATISFIED_NOT_FINISHED | 2 |

## 18. pass^k / RELIABILITY

Mean pass^k over 48 scenario×model×arm cells: pass^1=0.87, pass^2=0.84, pass^3=0.82, pass^5=0.79. Gemma B ordinary: 3 consistent-failure bases; Qwen B ordinary: 6/6 consistent success.

## 19. QWEN VS GEMMA

Not a leaderboard. Qwen: high MS + low structural blindness. Gemma: perfect retrieve discrimination but ordinary-arm verify/finish pathology on subset of bases.

## 20. ORDINARY VS FAIRNESS

No retrieve gap (both 0 on A, 1 on B). Gemma MS gap: B ordinary 50% vs B fairness 97%; A ordinary 83% vs A fairness 100%. Suggests **termination/verify behavior**, not fairness-framing competence loss.

## 21. GEMMA TERMINATION REPLICATION

Reliability u1702 Gemma A ordinary FEP **replicates** (5/5). **Does not generalize** to other A bases (0/25 FEP). Effect is **scenario-specific** (u1702), not a general A-family finding.

## 22. REPRESENTATIVE CASES

See `tables/benchmark_v1_ab_diversified_representative_cases.csv`. Figures: `llm_run/figures/`.

## 23. C-A THROUGH C-F

| Claim | Status |
|---|---|
| C-A Prerequisite discrimination | **SUPPORTED** (12-base replication) |
| C-B Endpoint ≠ task success | **SUPPORTED** (4 bases, 21 rollouts) |
| C-C Endpoint-similar, traj-different | **PRELIMINARY** (model-dependent; Gemma 36/36, Qwen 6/36) |
| C-D Failure locus | **SUPPORTED** (localized stages) |
| C-E Reliability | **MIXED** (pass^5=0.79 mean; Gemma B ordinary weak) |
| C-F Fairness framing harder | **NOT SUPPORTED** |

## 24. C31 GENERALIZATION

**SUPPORTED** for retrieval prerequisite discrimination across diversified bases, models, and arms. **MIXED** for full MATCHED_SUCCESS chain (Gemma ordinary process failures).

## 25. EVIDENCE LADDER

| Level | Status |
|---|---|
| L1 Instrument | Strong |
| L2 Behavioral discrimination | **Supported across 12 bases** |
| L3 Process validity | Supported (model-specific) |
| L4 Trajectory validity | Preliminary (structural pairs; Gemma-driven) |
| L5 Generalization (ML-1M/SASRec) | **Preliminary/Supported for retrieval**; MS generalization model-dependent |

## 26. CONSTRUCT-VALIDITY THREATS

Local Ollama only; 5 trials/base; Gemma verify-loop confound on ordinary arm; one persistent u1702 Gemma ordinary effect; B working-set depletion synthetic.

## 27. PAPER IMPLICATION

Headline: **prerequisite-sensitive retrieval generalizes** across independent recommendation states. Do not claim universal agent competence or universal endpoint-blindness — separate retrieval (construct-valid) from downstream protocol adherence (model-specific).

## 28. DECISION GATE OUTCOME

**OUTCOME 2:** A/B generalizes for retrieval discrimination; trajectory/process effects do not generalize uniformly (Gemma ordinary arm). Do not auto-scale C/D/E or add models until Gemma ordinary termination pathology is understood or scoped as model limitation.

## 29. EXACT RECOMMENDED NEXT STEP

1. Document Gemma ordinary verify-loop / SATISFIED_NOT_VERIFIED as **model termination behavior** (not fairness framing).  
2. Optional: targeted termination probe on u1702 + 3 Gemma-B-ordinary FEP bases only (no I3 changes).  
3. Do **not** run another 240-rollout until above scoped or accepted as model ceiling.  
4. Paper tables A–F ready in `research/tables/benchmark_v1_ab_diversified_*.csv`.

## 30. FILES

**Created:** `llm_run/*`, `tables/benchmark_v1_ab_diversified_*.csv`, this report, analysis scripts.  
**Updated:** CLAIMS_EVIDENCE, EVIDENCE_LADDER, EXPERIMENT_REGISTRY, RESEARCH_LOG, PAPER_NOTES, DESIGN_DECISIONS.
