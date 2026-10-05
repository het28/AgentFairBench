# Current active research view

This folder is an **index**, not a relocation of evidence. Authoritative files remain at their original paths.

## Start here

| Document | Purpose |
|---|---|
| [CURRENT_PROJECT_STATE.md](../CURRENT_PROJECT_STATE.md) | Single source of truth |
| [EXPERIMENT_INDEX.md](../EXPERIMENT_INDEX.md) | All major experiments |
| [CLAIM_EVIDENCE_INDEX.md](../CLAIM_EVIDENCE_INDEX.md) | Claim → evidence map |
| [CLAIMS_EVIDENCE.md](../CLAIMS_EVIDENCE.md) | Full claim table |
| [BENCHMARK_EVIDENCE_LADDER.md](../BENCHMARK_EVIDENCE_LADDER.md) | Evidence levels |

## Active benchmark (frozen I3)

| Artefact | Path |
|---|---|
| Diversified corpus | `results/challenges/v0_2_dev/i3_neutral/benchmark_v1/ab_diversified/` |
| 240-rollout results | `.../ab_diversified/llm_run/all_trials.json` |
| Latest report | [BENCHMARK_V1_AB_DIVERSIFIED_RESULTS_REPORT.md](../BENCHMARK_V1_AB_DIVERSIFIED_RESULTS_REPORT.md) |
| Tables | `research/tables/benchmark_v1_ab_diversified_*.csv` |

## Reproduction commands

```bash
# Validate scenarios
python -m agentfairbench validate --scenarios results/challenges/v0_2_dev/i3_neutral/benchmark_v1/ab_diversified/fairness_scenarios.jsonl

# Freeze check (no LLM)
python3 research/scripts/v0_2_benchmark_v1_ab_diversify_freeze_check.py

# Integrity audit (post-run)
python3 research/scripts/v0_2_benchmark_v1_ab_diversify_integrity_audit.py

# Analysis only
python3 research/scripts/v0_2_benchmark_v1_ab_diversify_analyze.py
```
