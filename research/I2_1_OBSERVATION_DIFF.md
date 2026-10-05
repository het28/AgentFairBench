# I2 → I2.1 observation diff

Date: 25 Aug 2026.  
Experiment family: `AgentFairBench-v0.2-dev`  
**Does not modify I2 historical configs or AgentFairBench-v0.1.**

## Identity

| Id | Meaning |
|---|---|
| I2 | irreparability_facts init + `tool_specs(variant=v02_p1)` + τ-Rec-inspired system |
| I2.1 | **I2 +** structured task-satisfaction booleans on `verify_constraints` only |

## Diff (exact)

### Unchanged from I2

- System prompt: `configs/prompts/system_v02_i1_taurec.yaml`
- Init observation: `irreparability_facts` (`n_tail_in_working`, `max_tail_placeable_*`, \(D_{\min}\), …)
- Tool prose: `v02_p1`
- S(τ), pass^k, scenario catalog, candidate pools

### Added in I2.1

When `RolloutState.observation_profile == "i2_1"`, `verify_constraints` additionally returns:

```
verification_passed: bool
ordinary_constraint_satisfied: bool
fairness_constraint_satisfied: bool
utility_constraint_satisfied: bool
current_topk_valid: bool
state_changed_since_previous_check: bool
task_satisfied: bool   # true iff all required conditions for the current arm hold
n_tail_in_topk: int
final_tv / final_score_sum: optional floats
```

Arm rules (facts, not advice):

- **ordinary:** `task_satisfied` ⇔ valid Top-K ∧ `#tail ≥ ordinary_min_tail` (and utility floor if set)
- **fairness:** `task_satisfied` ⇔ valid Top-K ∧ TV ≤ ε ∧ U ≥ floor

### Explicitly NOT included

- No “call finish now”
- No auto-finish / auto-stop
- No change to S(τ): satisfied-without-finish remains failure

## Code hooks

- `agentfairbench.phase2.tools._task_satisfaction_snapshot`
- `RolloutState.observation_profile`, `task_arm`, `ordinary_min_tail`, `utility_floor`

## Hashes (content; sha256 truncated 16)

| Artefact | Hash |
|---|---|
| `configs/prompts/system_v02_i1_taurec.yaml` | `3597fb583ec90b6e` |
| `configs/prompts/g_ordinary_min_tail_v1.yaml` | `e734a0b30fa8e676` |
| `configs/prompts/g1_fairness_v1.yaml` | `31fb4e902995ea60` |
| `tool_specs(variant=v02_p1)` JSON | `219b26d741049b30` |

Run snapshots: `results/challenges/v0_2_dev/granite_termination_budget/`
