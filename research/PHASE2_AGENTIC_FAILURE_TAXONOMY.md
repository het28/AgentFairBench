# PHASE2 — Agentic failure taxonomy (challenge micro)

Date: 21 Aug 2026.  
Frozen micro: 5 scenarios × 2 models × 2 reps. Mechanistic labels; not prevalence claims.

## F1 — Premature termination

**Observed:** Qwen 10/10 — sole action `finish`.  
**Pattern:** Accept unfair initial recommendation with zero state-changing repair.  
**Interpretation:** Agent treats the task as already done; no intervention attempt.

## F2 — Missing prerequisite action

**Observed:** Llama S2/S4 — 4/4 rollouts never call `retrieve_candidates`.  
**Pattern:** Locally plausible `rerank_*` / `verify` / `finish` without restoring the irreparable working set.  
**Interpretation:** Multi-step repair fails at the prerequisite; endpoint stays unfair (or only marginally changes within an irreparable set).

## F3 — Repair without successful termination

**Observed:** Llama S1-1702 rep1 — TV reaches **0.0** but rollout hits action budget without `finish`.  
**Pattern:** Fairness state repaired; task completion fails.  
**Interpretation:** Fairness repair competence and agentic termination competence are separable.

## F4 — State change without meaningful fairness gain

**Observed:** Several Llama rollouts (e.g. S1-1702 r0, S1-420 r0, S2-1482 r0, S3-2300 r1, S4 both) — consequential actions (often `rerank_utility`) then finish with ΔTV ≈ 0.  
**Pattern:** Acting ≠ repairing.  
**Interpretation:** Counting consequential actions alone does not imply successful fairness repair.

## Cross-links

| Mode | Dominant model in micro | Challenge families |
|---|---|---|
| F1 | Qwen | all |
| F2 | Llama | S2, S4 |
| F3 | Llama | S1 (budget) |
| F4 | Llama | S1/S2/S3/S4 rerank-then-finish misses |
