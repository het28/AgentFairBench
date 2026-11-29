# When Should an Agent Intervene? Necessity-Aware Evaluation of Constrained Agentic Recommenders

Code and frozen results for the paper of the same title. The project studies when a constrained agentic recommender should retrieve, repair, or abstain: necessity-aware diagnosis rather than endpoint success alone. The main package lives under `src/agentfairbench`; experiment configs, pipeline scripts, and the tables that back the manuscript sit beside it.

Manuscript necessity labels map to older identifiers still used in code and filenames (those IDs were not renamed):

| Manuscript | Role | Legacy code / table IDs |
|---|---|---|
| N1 | Prerequisite retrieval | N2 / `necessity_v21` / `nv21` |
| N2 | Verification selectivity | N3 / `verification_necessity_v3` / `n3` |
| N3 | Infeasibility recognition | N4 / `infeasibility_v4_strengthened` / `n4s` |

Ablation “action-sensitive pass” (B0–B3: retrieve on F1, avoid retrieve on F2, and emit a valid ranking when required) is not the same as benchmark Matched Success \(E_3\) (`completed ∧ constraint_satisfied`). Endpoint success and necessity-aware diagnosis can disagree.

## Layout

```
src/agentfairbench/   package (constraints, NADM, phase-2 agents, necessity families)
configs/              datasets, models, experiments, prompts
scripts/              offline regenerators and paper pipeline
results/
  final_submission/   master_rollouts.csv (3666 runs) and regenerated paper tables
  paper/              cleaned paper-facing summaries (incl. B0–B3)
  nadm/llm/           METHOD ablation aggregates
  constraint_generalization/   A0–A4 gate JSONs
tests/                unit and smoke tests
```

## Setup

Python 3.9+. Offline table regeneration uses the standard library only. To work with the package and run tests:

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

Training/export paths need PyTorch and RecBole. Live LLM rollouts need a local Ollama (or OpenAI-compatible) endpoint, RecBole candidate exports, and dataset files under `data/` that are not shipped here. Re-rolling the full 3666-run corpus is therefore a local research setup, not something this checkout alone can replay.

## Regenerating paper tables

From the repo root:

```bash
python3 scripts/paper_final_statistics.py
python3 scripts/verify_artifact_offline.py
```

Both read frozen outputs under `results/`. The first rewrites `results/final_submission/paper_statistics.{json,csv}`, `paper_primary_results.csv`, `paper_na_contrasts.csv`, and `paper_experiment_matrix.csv` from `master_rollouts.csv`. The second re-runs that regenerator and checks headline counts and CIs (plus cleaned B0–B3 summaries). Inferential unit is `scenario_base`-clustered bootstrap (`n_boot=2000`, fixed seeds in the regenerator).

Headline figures from the frozen corpus: 3666 valid runs; \(P(E_3\mathrm{\ fail}\mid E_0\mathrm{\ success})\) = 91/2332 = 3.90% (95% CI [2.19%, 5.41%]); \(P(E_3\mathrm{\ fail}\mid E_1\mathrm{\ success})\) = 43/2002 = 2.15% (95% CI [0.51%, 3.56%]). Related files include `paper_na_contrasts.csv`, `paper_primary_results.csv`, endpoint–capability disagreement CSVs under `results/final_submission/` and `results/paper/`, and B0–B3 rows in `results/nadm/llm/METHOD_PRIMARY_RESULTS.csv`.

Other `scripts/` entries build corpora, run constraint gates, and aggregate NADM cells; they need local data and an LLM endpoint for live use. Raw per-trial JSONL dumps are not included.

## Diversity A4

The manuscript cites diversity construct admission with BARF / RF = 0.40. Frozen gate files disagree: `n2_diversity_gates.json` (n=20, RF=0.40, PASS), `n2_diversity_gates_nadm.json` (n=40, RF=0.575, PASS), and `n2_diversity_gates_smoke_repro.json` (n=20, RF=1.0, FAIL / `LEAKAGE_CONCERN`). That discrepancy is unresolved; A4 validation is not treated as reproduced from these records alone.
