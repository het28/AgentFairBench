# Benchmark Pre-Analysis Plan (Gate 1–4)

**Status:** PRE-REGISTERED before Gate-4 analysis  
**Date:** 26 Aug 2026  
**Experiment family:** `V02-DEV-I3-BENCHMARK-V1-MICRO`

---

## Scope

Gates 1–4 only. No large run until Gate-4 construct validity holds.

Primary models: `qwen3:32b`, `gemma3:27b`.  
Interface: frozen I3.  
Exclude DeepSeek/GPT-OSS from competence tables (interface failure).

---

## Scenario plan

| Family | Scenarios (target) | Arms | Trials (Gate 3) | Trials (Gate 4) |
|---|---|---|---|---|
| A | 1 I3-matched pair | ord+fair | 1 | 3 |
| B | 2 frozen pairs (S2, S4) | ord+fair | 1 | 3 |
| C | 1 I3-matched pair | ord+fair | 1 | 3 |
| D | 1 I3-matched pair | ord+fair | 1 | 3 |
| E | 1 I3-matched pair | ord+fair | 1 | 3 |

Gate-3: 1 trial × families × models (smoke).  
Gate-4 micro: 3 trials on A+B (+C if oracle-ready); D/E at 1–3 trials if constructed.

Hard cap: do not exceed ~120 scientific rollouts without explicit scale decision.

---

## Primary endpoints

1. `I3_MATCHED_SUCCESS` rate by family × arm × model  
2. `retrieve_when_required` (Family B)  
3. `unnecessary_retrieve` (Family A/D)  
4. `compressed_mean_trajectory_deviation` among successes  
5. pass^1 / pass^2 / pass^3 where n≥3 trials  

## Secondary endpoints

- max_trajectory_deviation  
- capability stage depth  
- finish|satisfied  
- NDCG/Recall (descriptive)  
- endpoint-blindness pair counts (ε_end=0.05, ε_traj=0.10)  

## Ordinary vs fairness

Compare retrieve / success / trajectory **descriptively**.  
No significance tests at Gate-4 micro (n small). Exact counts only.

## Qwen32 vs Gemma27

Descriptive comparison under identical I3.  
Not a leaderboard; report agreement on family-level competence patterns.

## Exclusions

- TOOL_INTERFACE_FAILURE models from competence claims  
- Harness crashes (count separately)  
- Sanity probes (non-scientific)  

## Bootstrap

Optional Wilson or percentile bootstrap CIs for success rates if easy; do not overinterpret.

## Success of this phase (construct)

Gate-4 PASSES if:

- Oracle/necessity validation PASS for constructed families  
- I3 freeze hashes unchanged  
- ≥1 primary model produces multi-step consequential trajectories on A and B  
- Endpoint and trajectory metrics both exported  
- Failure locus identifiable  

LLM performance quality is **not** a gate criterion.

## Scale readiness

Ready for scale only if Gate-4 PASS **and** no construct invalidity (mismatched arms, broken oracle, metric regression).
