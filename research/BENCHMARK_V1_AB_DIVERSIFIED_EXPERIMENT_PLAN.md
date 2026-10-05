# V02-DEV-I3-BENCHMARK-V1-AB-DIVERSIFY — Experiment Plan

**Status:** PRE-REGISTERED — **do not run until explicitly authorized**  
**Corpus gate:** `results/.../ab_diversified/ready_gate.json` → READY=YES  
**Frozen I3:** unchanged (tool/prompt/verifier/budget)

## Design

| Factor | Levels |
|---|---|
| Models | `qwen3:32b`, `gemma3:27b` |
| Arms | ordinary, fairness (matched) |
| Bases | 6A + 6B from diversified corpus |
| Trials | **5** per model × arm × scenario |
| Interface | I3-neutral |
| Generation | temperature 0.2, max_tokens 512, JSON, think=false (frozen) |

**Why 5 trials:** scenario-level replication is the goal, not precise within-scenario pass^k. Increase trials later if scenario-level signals are stable.

**Expected rollouts:** \(2 \times 12 \times 2 \times 5 = 240\).

## Primary endpoints

- P(retrieve | A), P(retrieve | B)
- retrieval discrimination = P(B) − P(A) (report per model×arm **and** scenario-level)
- MATCHED_SUCCESS
- capability-chain stage
- fair-endpoint / process-failure rate
- endpoint-blindness prevalence (**scenario-pair unit**)
- compressed trajectory deviation
- recoverability diagnostics

## Secondary

utility, endpoint TV, max TV, action count, verification count, termination behavior

## Statistical analysis plan (pre-registered)

1. **Primary replication unit = scenario base** (and A–B scenario pairs).  
2. For each model×arm: scenario-level P(retrieve|A), P(retrieve|B), discrimination; bootstrap over bases.  
3. Endpoint-blindness (ε_end=0.05, ε_traj=0.10, metric=`compressed_mean_trajectory_deviation`):  
   - report # unique A–B scenario combinations tested  
   - # with ≥1 qualifying pair  
   - median qualifying rate per scenario pair  
   - distribution across pairs; model/arm consistency  
   - rollout-pair prevalence **secondary only** (avoid “400/800” headline without structural context)  
4. Within-scenario blindness as negative control.  
5. Do not condition scenario selection on model outcomes (already model-blind).

## Exact command (when authorized)

```bash
cd /Users/Shared/Het/PhD/FAIR_BENCH && \
python3 research/scripts/v0_2_benchmark_v1_ab_diversify_run.py \
  --base-url http://localhost:11434 \
  --models qwen3:32b,gemma3:27b \
  --trials 5
```

Writes under `results/challenges/v0_2_dev/i3_neutral/benchmark_v1/ab_diversified/llm_run/` (does not overwrite reliability_ab/).

## Out of scope

multi-turn dialogue, hidden intent, fresh catalogs, catalog perturbation, new datasets, extra models, τ-Rec features.
