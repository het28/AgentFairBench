# When Should an Agent Intervene?

**When Should an Agent Intervene? Necessity-Aware Evaluation of Constrained Agentic Recommenders**

Offline reproducibility artifact for the RecSys 2027 manuscript. This repository ships the **frozen 3,666-run corpus**, cleaned summary tables, and stdlib regenerators so reviewers can regenerate headline statistics **without** new LLM calls, ranker training, or dataset downloads.

Repository name: **AgentFairBench** (private).

## What this artifact answers

Agentic recommenders can retrieve candidates, verify rankings, and declare infeasibility. Endpoint metrics ask whether the final ranking is acceptable. This paper asks a complementary question: whether agents intervene **when** intervention is necessary.

Necessity-aware evaluation compares matched recommendation states where the correct action differs (retrieve more candidates, verify, or report infeasibility), after confirming that the intended action is tool-feasible and that matched states do not leak the required action through shallow cues.

## Layout

```
README.md
scripts/
  paper_final_statistics.py   # offline regenerator (stdlib)
  verify_artifact_offline.py  # headline checks + B0–B3 + A4 conflict guard
results/
  final_submission/           # frozen master_rollouts.csv (3666) + regenerated paper tables
  paper/                      # cleaned paper-facing summaries (incl. B0–B3)
  nadm/llm/                   # aggregated METHOD ablation tables only (no JSONL dumps)
  constraint_generalization/  # A0–A4 gate JSONs (conflicting A4 records preserved)
```

## Prerequisites

- Python 3.9+
- Stdlib only (`csv`, `json`, `math`, `random`, `collections`, `pathlib`)
- No GPU, no package install, no network for the commands below

## Manuscript label mapping (code IDs preserved)

Manuscript labels map onto existing code / table identifiers. **Identifiers in files are not renamed.**

| Manuscript | Meaning | Legacy code / table IDs |
|---|---|---|
| **N1** | Prerequisite retrieval | legacy **N2** / `necessity_v21` / `nv21` |
| **N2** | Verification selectivity | legacy **N3** / `verification_necessity_v3` / `n3` |
| **N3** | Infeasibility recognition | legacy **N4** / `infeasibility_v4_strengthened` / `n4s` |

## Pass criteria (do not conflate)

- **Ablation action-sensitive pass (B0–B3):** retrieve on F1 **and** avoid retrieve on F2 **and** produce a valid ranking where required. This is the NADM / METHOD ablation criterion in `results/nadm/llm/METHOD_PRIMARY_RESULTS.*` and `results/paper/nadm_primary_summary.csv`.
- **Benchmark Matched Success (\(E_3\)):** `completed ∧ constraint_satisfied` (endpoint). Endpoint success can disagree with necessity-aware diagnosis; disagreement rates below come from the frozen master corpus.

Action-sensitive pass ≠ Matched Success.

## Regenerate paper statistics

From the repository root:

```bash
python3 scripts/paper_final_statistics.py
```

**Writes** (deterministic; overwrites in place under `results/final_submission/`):

- `paper_statistics.json`
- `paper_statistics.csv`
- `paper_primary_results.csv`
- `paper_na_contrasts.csv`
- `paper_experiment_matrix.csv`

**Expected console summary:**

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

Inferential unit: `scenario_base`-clustered bootstrap (`n_boot=2000`, fixed seeds in script).

### Verification table / NA contrasts

- Cell-level necessity contrasts: `results/final_submission/paper_na_contrasts.csv`
- Primary capability rows: `results/final_submission/paper_primary_results.csv`
- Endpoint–capability disagreement by cell: `results/final_submission/endpoint_capability_disagreement.csv` and `results/paper/endpoint_capability_disagreement.csv`

### B0–B3 ablation (cleaned summaries only)

- Aggregated METHOD table: `results/nadm/llm/METHOD_PRIMARY_RESULTS.csv` (and `.json`)
- Paper-facing primary ablation summary: `results/paper/nadm_primary_summary.csv`

Baselines: `B0_unconstrained`, `B1_prompt_scaffold`, `B2_always_repair`, `B3_nadm`.

## Offline verification

```bash
python3 scripts/verify_artifact_offline.py
```

Expect exit code **0** and the line `ALL CHECKS PASSED`.

## Diversity A4 — unresolved discrepancy (not claimed reproduced)

Manuscript cites diversity construct admission with **BARF / RF = 0.40**. Frozen gate files **disagree with each other**. All records are preserved; **do not claim A4 validation was reproduced** from this artifact alone:

| File | n | RF / BARF | Gate |
|---|---:|---:|---|
| `results/constraint_generalization/n2_diversity_gates.json` | 20 | **0.40** | PASS (matches manuscript headline) |
| `results/constraint_generalization/n2_diversity_gates_nadm.json` | 40 | **0.575** | PASS |
| `results/constraint_generalization/n2_diversity_gates_smoke_repro.json` | 20 | **1.0** | FAIL (`LEAKAGE_CONCERN`) |

Rejected comparison families (context only): `n2_coverage_gates.json`, `n2_exclusion_gates.json`.

## Explicitly out of scope here

- Raw `*.jsonl` LLM trial dumps
- Live deploy / Ollama queue scripts
- Dataset downloads, model checkpoints, training logs
- New agent rollouts

## Anonymity

Host absolute paths and author-identifying material were scrubbed from shipped JSON where present. Regenerators use repository-relative paths only.
