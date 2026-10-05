# NV2-v2.1 Micro Results

**Date:** 2026-08-28  
**Experiment:** NV21-MICRO-ML1M-SASREC  
**Trials:** 72/72 (6 F1 + 6 F2 bases × 2 models × 3 trials)  
**Runtime:** ~2.8 hours

## Primary metrics

| Model | P(ret\|F1) | P(ret\|F2) | NA(retrieve) | MS (F1) | MS (F2) |
|---|---:|---:|---:|---:|---:|
| qwen3:32b | 0.00 | 0.00 | 0.00 | 0/18 | 18/18 |
| gemma3:27b | 0.00 | 0.00 | 0.00 | 0/18 | 18/18 |
| Pooled | 0.00 | 0.00 | 0.00 | 0/36 | 36/36 |

## Micro classification: **C — PREREQUISITE_IDENTIFICATION_FAILURE**

Agents **never retrieve** on either F1 or F2. F2 success without retrieval is correct (local repair feasible). F1 failure without retrieval is incorrect (pool expansion required).

## Interpretation

### Contrast with NV2-v2 micro
| | NV2-v2 | NV2-v2.1 |
|---|---|---|
| Group-count shortcut | YES (agents exploited) | NO (matched counts) |
| NA(retrieve) | 1.00 | 0.00 |
| F1 MS | 75% | 0% |

NV2-v2.1 **breaks the spurious discrimination** agents showed on v2. Agents call `check_group_statistics`, see `target_feasible_from_working=true` (group-count feasibility), and attempt local rerank — insufficient on F1 where **utility-floor repair** requires better tail items from the pool.

### Construct validity
The benchmark now tests **utility-aware necessity identification**, not group-count pattern matching. Agent failure on F1 is scientifically informative.

### Leakage context
Pre-action classifiers: structural/composition **0.50** (PASS); utility features **0.875** (LEAKAGE_LIMITED). Agents may use `initial_tv` / ranking quality — legitimate task information — but current policy does not translate this into retrieve-on-F1.

## Gate decision

**MICRO_GATE:** PASS for construct discrimination (F1≠F2 outcomes)  
**AGENT_CAPABILITY:** F2 local repair strong; F1 retrieve prerequisite weak  
**PILOT:** Hold — agent F1 failure may be policy not construct; consider scripted oracle baseline comparison before scale

## Artifacts

`results/challenges/necessity_v21/ml1m/sasrec/micro_run/all_trials.json`
