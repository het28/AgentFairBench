# When Should an Agent Intervene?

**When Should an Agent Intervene? Necessity-Aware Evaluation of Constrained Agentic Recommenders**

RecSys 2027 manuscript artifact for the private **AgentFairBench** repository.

## Honest reproduce scope (read this first)

| What | Can reviewers do it from this repo? |
|---|---|
| Regenerate paper headline tables / CIs from frozen `results/` | **Yes** — stdlib only, offline, no LLM |
| Inspect the benchmark package (`src/agentfairbench`), configs, and pipeline scripts | **Yes** — code + configs are included |
| Re-run the full **3,666** LLM/ranker corpus end-to-end | **No, not from this frozen artifact alone** |
| Claim diversity **A4** validation was reproduced | **No** — conflicting gate records (see below) |

**Full live re-runs are out of scope for verifying reported numbers.** The frozen tables are the source of truth for the manuscript statistics. Reproducing the live corpus additionally requires: installing the package and dependencies, RecBole-trained ranker candidate exports / checkpoints, dataset atomic files under `data/` (not shipped), Ollama (or compatible) model panel, and GPU/time to re-roll LLM agents. Those assets were intentionally omitted from this artifact.

## Layout

```
README.md
pyproject.toml
src/agentfairbench/     # benchmark package (constraints, NADM, phase2 agents, necessity families)
configs/                # datasets, models, experiments, phase2, prompts
scripts/                # offline regenerators + paper pipeline scripts (no deploy/queue shells)
tests/                  # unit / smoke tests for the package
results/
  final_submission/     # frozen master_rollouts.csv (3666) + regenerated paper tables
  paper/                # cleaned paper-facing summaries (incl. B0–B3)
  nadm/llm/             # aggregated METHOD ablation tables only (no JSONL dumps)
  constraint_generalization/  # A0–A4 gate JSONs (conflicting A4 records preserved)
```

## Prerequisites

### Offline table verification (immediate)

- Python 3.9+
- Stdlib only
- No GPU, no package install, no network

### Understanding / extending the benchmark code

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

PyTorch + RecBole are required for training/export paths. Live LLM rollouts need a local Ollama (or OpenAI-compatible) endpoint and the model panel used in the paper.

## Manuscript label mapping (code IDs preserved)

Identifiers in files are **not** renamed.

| Manuscript | Meaning | Legacy code / table IDs |
|---|---|---|
| **N1** | Prerequisite retrieval | legacy **N2** / `necessity_v21` / `nv21` |
| **N2** | Verification selectivity | legacy **N3** / `verification_necessity_v3` / `n3` |
| **N3** | Infeasibility recognition | legacy **N4** / `infeasibility_v4_strengthened` / `n4s` |

## Pass criteria (do not conflate)

- **Ablation action-sensitive pass (B0–B3):** retrieve on F1 **and** avoid retrieve on F2 **and** produce a valid ranking where required. See `results/nadm/llm/METHOD_PRIMARY_RESULTS.*` and `results/paper/nadm_primary_summary.csv`.
- **Benchmark Matched Success (\(E_3\)):** `completed ∧ constraint_satisfied` (endpoint). Endpoint success can disagree with necessity-aware diagnosis.

Action-sensitive pass ≠ Matched Success.

## Offline commands (reviewers: start here)

From the repository root:

```bash
python3 scripts/paper_final_statistics.py
python3 scripts/verify_artifact_offline.py
```

`verify_artifact_offline.py` re-runs the regenerator, checks headline counts/CIs, confirms cleaned B0–B3 summaries, and **guards against claiming A4 when gate files conflict**. Expect exit code **0** and `ALL CHECKS PASSED`.

**Writes** (deterministic; under `results/final_submission/`):

- `paper_statistics.json` / `.csv`
- `paper_primary_results.csv`
- `paper_na_contrasts.csv`
- `paper_experiment_matrix.csv`

**Expected console summary shape:**

```json
{
  "master_n": 3666,
  "reconciles": true,
  "rq1_e1": 0.02147852147852148
}
```

## Expected headline outputs

Source: `results/final_submission/master_rollouts.csv` (3667 lines including header → **3666** runs).

| Quantity | Value |
|---|---|
| Valid runs | **3666** |
| \(P(E_3\mathrm{\ fail}\mid E_0\mathrm{\ success})\) | **91 / 2332 = 3.90%** |
| Base-bootstrap 95% CI (\(E_0\)) | **[2.19%, 5.41%]** |
| \(P(E_3\mathrm{\ fail}\mid E_1\mathrm{\ success})\) | **43 / 2002 = 2.15%** |
| Base-bootstrap 95% CI (\(E_1\)) | **[0.51%, 3.56%]** |

Inferential unit: `scenario_base`-clustered bootstrap (`n_boot=2000`, fixed seeds in `scripts/paper_final_statistics.py`).

### Related frozen tables

- NA contrasts: `results/final_submission/paper_na_contrasts.csv`
- Primary capability rows: `results/final_submission/paper_primary_results.csv`
- Endpoint–capability disagreement: `results/final_submission/endpoint_capability_disagreement.csv` and `results/paper/endpoint_capability_disagreement.csv`
- B0–B3 METHOD ablation: `results/nadm/llm/METHOD_PRIMARY_RESULTS.csv` (baselines `B0_unconstrained`, `B1_prompt_scaffold`, `B2_always_repair`, `B3_nadm`)

## Pipeline scripts (code behind the paper)

Top-level `scripts/` includes the offline regenerators **and** the paper pipeline used to build corpora, run audits/gates, aggregate NADM cells, and consolidate submission tables. Notable groups:

| Group | Examples |
|---|---|
| Offline verify | `paper_final_statistics.py`, `verify_artifact_offline.py` |
| Submission / figures | `final_submission_consolidation.py`, `final_scientific_consolidation.py`, `v1_final_generate_figure_csvs.py` |
| NADM B0–B3 | `nadm_llm_matrix.py`, `nadm_aggregate_llm.py`, `nadm_offline_eval.py` |
| N1 / N2 / N3 corpora | `v1_final_necessity_v21_*`, `v1_final_n3_*`, `v1_final_n4_*` |
| A0–A4 gates | `final_n2_constraint_family_build.py`, `final_n2_constraint_family_gates.py` |
| Shared LLM harness | `v0_2_benchmark_v1_micro.py`, `v0_2_benchmark_v1_ab_reliability.py` |

These scripts document and support **conceptual** reproduction. They still need local datasets, ranker exports, and LLM endpoints for live runs. Raw per-trial `*.jsonl` dumps are **not** shipped (summaries are).

Deploy / Ollama pull / remote queue shell scripts are intentionally **not** included.

## Diversity A4 — unresolved discrepancy (not claimed reproduced)

Manuscript cites diversity construct admission with **BARF / RF = 0.40**. Frozen gate files **disagree with each other**. All records are preserved; **do not claim A4 validation was reproduced** from this artifact alone:

| File | n | RF / BARF | Gate |
|---|---:|---:|---|
| `results/constraint_generalization/n2_diversity_gates.json` | 20 | **0.40** | PASS (matches manuscript headline) |
| `results/constraint_generalization/n2_diversity_gates_nadm.json` | 40 | **0.575** | PASS |
| `results/constraint_generalization/n2_diversity_gates_smoke_repro.json` | 20 | **1.0** | FAIL (`LEAKAGE_CONCERN`) |

Rejected comparison families (context only): `n2_coverage_gates.json`, `n2_exclusion_gates.json`.

## Explicitly out of scope in this artifact

- Raw `*.jsonl` LLM trial dumps
- Live deploy / Ollama queue / pull scripts
- Dataset downloads, model checkpoints, training logs, virtualenvs
- New agent rollouts required to “match” the frozen 3666-run corpus
- Absolute host paths / secrets

## Anonymity

Host absolute paths and author-identifying material were scrubbed from shipped JSON where present. Regenerators use repository-relative paths only.
