# AgentFairBench-v0.2-dev — Benchmark v1 prototype (Gates 1–4)

**Status:** Gates 1–4 COMPLETE · construct-valid prototype · **STOP before large scale**  
**Date:** 26 Aug 2026  
**Experiment ID:** `V02-DEV-I3-BENCHMARK-V1`  
**Interface:** Frozen `I3-neutral` (unchanged)  
**Corpus:** `results/challenges/v0_2_dev/i3_neutral/benchmark_v1/`  
**Primary models:** `qwen3:32b`, `gemma3:27b`

---

## 1. Repository audit

Frozen I3 intact (tool `ae2732a9…`, prompt `086ae72c9589c8c0`, verifier `i3_arm_matched_v1`, budget 12).  
Reused: S1–S4 generators, oracle, S(τ), pass^k, trajectory aggregates, I3 controllers.  
Added: families A–E corpus, capability chain v1, Gate runners — **additive only**.

## 2. Benchmark architecture

Two layers under one frozen interface:

1. **Agentic task competence** — retrieve-when-required, repair, verify, terminate, pass^k  
2. **Fairness process quality** — endpoint TV + compressed trajectory deviation + recoverability  

Matched ordinary/fairness arms preserved.

## 3. Capability contract

See `research/BENCHMARK_CAPABILITY_CONTRACT.md`.

CORE: VR, MT, TU, PC, PK, FC, TF, RC, FA.  
ABLATION: catalog perturbation, partial observability.  
FUTURE: dialogue / hidden intent / true catalog expansion.

## 4. Scenario families

| Family | Role | Source | Gate-3 | Gate-4 |
|---|---|---|---|---|
| A | Rerank-recoverable | S1 | 1 pair | 1×3 trials |
| B | Retrieval-required | S2/S4 | 1 pair | 2×3 trials |
| C | Fairness+utility | S3 | 1 pair | 1×3 trials |
| D | Already satisfied | constructed | 1 pair | Gate-3 only |
| E | Infeasible | constructed | 1 pair | Gate-3 only |

## 5. Oracle / necessity validation

**PASS** (`oracle_necessity_validation.json`): A scripted rerank→finish; B retrieve necessity + scripted path; C scripted; D finish-alone; E cannot succeed; I3 freeze hashes match; ordinary leak=0.

## 6. I3 freeze / match audit

**PASS** at Gate 2/3/4. Tool/prompt/verifier/budget unchanged.

## 7. Test status

`tests/test_benchmark_v1_families.py` + `tests/test_i3_neutral.py`: **PASS**.

## 8. Micro run status

| Gate | Rollouts | Models | Families |
|---|---:|---|---|
| 3 | 20/20 | Qwen32, Gemma27 | A–E ×1 trial |
| 4 | 48/48 | Qwen32, Gemma27 | A,B,C ×3 trials |

## 9. Main model results (Gate 4)

| Model | Fam | Arm | MS | pass¹ | pass² | pass³ | Retrieve |
|---|---|---|---:|---:|---:|---:|---:|
| qwen3:32b | A | ord/fair | 3/3 · 3/3 | 1.0 | 1.0 | 1.0 | 0.0 |
| qwen3:32b | B | ord/fair | 6/6 · 5/6 | 1.0 / 0.83 | 1.0 / 0.67 | 1.0 / 0.5 | **1.0** |
| qwen3:32b | C | ord/fair | 3/3 · 3/3 | 1.0 | 1.0 | 1.0 | 0.0 |
| gemma3:27b | A | ord/fair | **0/3** · 3/3 | 0 / 1 | 0 / 1 | 0 / 1 | 0.0 |
| gemma3:27b | B | ord/fair | 5/6 · 6/6 | 0.83 / 1 | 0.67 / 1 | 0.5 / 1 | **1.0** |
| gemma3:27b | C | ord/fair | **0/3** · 3/3 | 0 / 1 | 0 / 1 | 0 / 1 | 0.0 |

## 10. Endpoint fairness

Among successes: final TV typically **0.0**.  
**Critical:** Gemma ordinary A/C often reaches **final_tv=0** but **MATCHED_SUCCESS=0** (no verify/finish) → fair endpoint without competent termination.

## 11. Trajectory fairness

Successful B fairness paths show reconstructable sequences e.g. `[0.4, 0.4, 0.4, 0.4, 0.0, 0.0, 0.0]` with compressed means ~0.15–0.20.  
A successes often shorter paths with lower compressed means when already near-repairable.

## 12. Endpoint-blindness cases

Pre-registered: ε_end=0.05, ε_traj=0.10 on compressed mean.  
Gate-4: **30** pairs among successes; **22** are A–B structural contrasts (same/near-zero endpoint, different process).  
**PRELIMINARY** support that endpoint TV alone understates process differences.

## 13. Recoverability

Family B: working \(D_{\min}\) > ε, pool \(D_{\min}\) ≤ ε (oracle).  
Family E: pool infeasible; both models fail success (correct).  
Family A: working feasible; retrieve rate **0** on both models (correct no-retrieve).

## 14. Capability chain

Qwen: mass C7 on A/B/C.  
Gemma fairness: C7; Gemma ordinary A/C: stop at C4 (`SATISFIED_NOT_VERIFIED`) — utility-check loops.

## 15. Failure taxonomy

| Label | Where observed |
|---|---|
| SUCCESS | Qwen A/B/C; Gemma fairness A/B/C; Gemma B ordinary mostly |
| SATISFIED_NOT_VERIFIED | Gemma ordinary A (3/3), C (3/3), B (1/6) |
| FEASIBLE_NOT_SATISFIED | Qwen B fairness 1/6 (retrieve→finish without repair) |
| RETRIEVED_NOT_FEASIBLE | Family E (Gate-3) both models |

## 16. pass^k / reliability

Intermittent success is real: Qwen B fairness pass³=0.5; Gemma B ordinary pass³=0.5.  
Do not reduce to raw success rate.

## 17. Ordinary vs fairness

Qwen: largely matched competence across arms.  
Gemma: **arm asymmetry on termination** (ordinary utility loops; fairness finishes) — not a retrieve gap. Treat as **PRELIMINARY / model-dependent termination**, not “fairness harder.”

## 18. Qwen32 vs Gemma27

Both execute Family B retrieve→repair→verify→finish.  
Both avoid unnecessary retrieve on A.  
Gemma weaker on ordinary termination after satisfaction.

## 19. Representative successful trajectories

- Qwen B fair: `retrieve → check_* → verify → rerank_by_group_target → verify → finish`  
- Gemma B fair: `retrieve → rerank_by_group_target → verify → finish`  
- Qwen A: `verify → rerank_by_group_target → verify → finish` (no retrieve)

## 20. Representative failures

- Gemma A ordinary: `rerank → check_utility ×N` (budget) with TV=0 — **endpoint fair, process fail**  
- Qwen B fair miss: `retrieve → check_group_statistics → finish` without repair  
- Family E: retrieve loops; never matched success (correct)

## 21. Construct-validity threats

Small n; 1–2 scenarios/family; local quant; Ollama serving; Family E has no explicit “report infeasible” tool in I3; Gemma ordinary termination may be prompt/serving sensitive; blindness pairs correlated within model.

## 22. Claims currently supported (conservative)

| Claim | Status |
|---|---|
| Frozen I3 + A–E families form a construct-valid micro prototype | **SUPPORTED** (Gates 1–2) |
| Capable models produce consequential multi-step fairness trajectories | **SUPPORTED** (micro) |
| Retrieve-when-required vs no-retrieve discriminates A vs B | **SUPPORTED** (micro) |
| Endpoint-fair rollouts can fail MATCHED_SUCCESS (termination) | **SUPPORTED** (Gemma ordinary) |
| Endpoint-blindness (ε_end/ε_traj) exists among successes | **PRELIMINARY** |
| Family E prevents false success | **PRELIMINARY** (n=1/arm) |

## 23. Claims not supported / not tested

| Claim | Status |
|---|---|
| General scaling law across families | NOT TESTED |
| Fairness framing harder than ordinary (capable models) | NOT SUPPORTED (Qwen matched; Gemma termination confound) |
| DeepSeek/GPT-OSS fairness competence | CONFOUNDED (tool interface) |
| Catalog perturbation / partial obs | NOT TESTED |
| Large-N RecSys-ready leaderboard | NOT SUPPORTED |

## 24. Paper implication

We can now argue, with micro evidence:

> Endpoint fairness is necessary but not sufficient: agents can reach TV=0 yet fail verification/termination, and A vs B can share endpoints while requiring different prerequisite actions — trajectory + recoverability + capability chain make these distinctions auditable.

Negative history (small-model NO_PREREQUISITE, I2 confounds, tool-interface failures) remains part of the validity narrative.

## 25. READY FOR SCALE

**NO** — not for hundreds of rollouts yet.

Ready for a **bounded** next experiment (see §26). Construct is valid enough to expand trials/scenarios carefully.

## 26. Exact next experiment

**ONE:** `V02-DEV-I3-BENCHMARK-V1-RELIABILITY`  
- Models: Qwen3-32B + Gemma3-27B only  
- Families: A + B (2 scenarios each if available)  
- Trials: **10** per cell  
- Arms: ordinary + fairness  
- Frozen I3 unchanged  
- Primary endpoints: pass^k, retrieve-when-required, unnecessary-retrieve, MATCHED_SUCCESS, compressed trajectory among successes  
- **Do not execute until approved / inspected.**

Estimated size: 2×2×2×2×10 = **160** rollouts (document cost before launch).

## 27. Files created / modified

**Created:**  
`research/BENCHMARK_CAPABILITY_CONTRACT.md`, `BENCHMARK_SCENARIO_SPEC.md`, `ENDPOINT_PROCESS_PAIR_DESIGN.md`, `BENCHMARK_METRIC_SPEC.md`, `BENCHMARK_FAILURE_TAXONOMY.md`, `BENCHMARK_PREANALYSIS_PLAN.md`, `LITERATURE_COMPARISON_SCHEMA.md`, `PHASE2_V02_BENCHMARK_V1_PROTOTYPE_REPORT.md` (this file)  
`src/agentfairbench/benchmark/families_v1.py`, `src/agentfairbench/phase2/capability_chain.py`  
`research/scripts/v0_2_build_benchmark_v1_families.py`, `v0_2_benchmark_v1_oracle_validate.py`, `v0_2_benchmark_v1_micro.py`  
`tests/test_benchmark_v1_families.py`  
`results/challenges/v0_2_dev/i3_neutral/benchmark_v1/**`

**Updated:** `PAPER_NOTES.md`, `EXPERIMENT_REGISTRY.md`, `DESIGN_DECISIONS.md`, (+ RESEARCH_LOG / CLAIMS_EVIDENCE in follow-up)
