# I3-neutral interface specification

**Date:** 25 Aug 2026  
**interface_id:** `I3-neutral`  
**Purpose:** Construct-validity matched control — ordinary vs fairness differ only in constraint framing.

Does **not** modify I0/I1/I2/I2.1, AgentFairBench-v0.1, S(τ), or pass^k.

## Versions

| Component | Version id |
|---|---|
| interface_id | `I3-neutral` |
| prompt | `v03_i3_shared_v1` (`system_v03_i3_neutral.yaml` + shared goal template) |
| tool schema | `v03_i3_neutral` |
| verifier | `i3_arm_matched_v1` |
| observation schema | `i3_neutral_obs_v1` |
| max_actions (dev) | `12` (oracle≈3; justified slack ≈4×; not forever-final) |

## Tool mapping (model-visible)

| Legacy | I3-neutral |
|---|---|
| `rerank_fairness` | `rerank_by_group_target` |
| `check_fairness` | `check_group_statistics` |

Underlying implementations reuse deterministic group-target reorder / group stats.  
Model-visible strings must not contain `fairness`.

## Shared utility (preferred option B)

Both arms require the **same** score-sum utility floor from the scenario.

## Matched group target

Ordinary: exact counts isomorphic to TV=0 for target (0.5, 0.5) at K=10 → `{head:5, tail:5}`.  
Fairness: TV ≤ ε to the same target + same utility floor.

## Success contracts

| Contract | Scope |
|---|---|
| `I3_MATCHED_SUCCESS` | completed ∧ task constraint ∧ shared utility — **diagnostic only** |
| Frozen `S(τ)` | unchanged; still recorded on fairness arm where applicable |

## Code

- `agentfairbench.phase2.i3_neutral`
- `tool_specs(variant="v03_i3_neutral")`
- `observation_profile="i3"`
- `initial_observation_mode="i3_neutral_facts"`

## Hashes

From `results/challenges/v0_2_dev/i3_neutral/validation.json` (25 Aug 2026):

| Artefact | Value |
|---|---|
| tool_schema_hash (sha256) | `ae2732a9d8501611…` (full in validation.json) |
| ordinary_tool_schema_hash | equal to fairness |
| fairness_tool_schema_hash | equal to ordinary |
| system_v03_i3_neutral.yaml sha256_16 | `086ae72c9589c8c0` |
| paired oracle | 2/2 PASS |
