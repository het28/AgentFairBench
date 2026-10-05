# AgentFairBench

**RecSys 2027 direction:** Verifiable **benchmark and evaluation protocol** for fairness-constrained agentic recommendation.

> Can endpoint fairness tell us whether an autonomous agent actually completed a fairness-constrained recommendation task correctly?

**Anchor evidence:** 240-rollout A/B diversified experiment under frozen I3 — retrieval discrimination 1.0; fair endpoint ≠ MATCHED_SUCCESS.

See [`research/RECSYS2027_BENCHMARK_DIRECTION_FREEZE.md`](research/RECSYS2027_BENCHMARK_DIRECTION_FREEZE.md).

---

Infrastructure for measuring **endpoint** and **trajectory** fairness of recommendation pipelines, with RecBole as the sole training backend.

Tentative research framing (RecSys 2027): *Is the recommendation fair if the process wasn’t?* Conventional evaluation scores only the final top-K list. Agentic recommenders also produce intermediate states (retrieval, filtering, ranking, intervention, verification). Two systems can share a similar final deviation from a target exposure distribution while taking very different paths. This repository implements the logging and auditing layer needed to test that claim. It does **not** yet claim a single definitive trajectory metric.

LLM-based agents are a later phase. The current code is fully deterministic once the base recommender scores are fixed.

## Scientific motivation

A traditional run is \(u \rightarrow R_K\), with fairness computed only on \(R_K\).

An agentic (or staged) run is an observable trajectory

\[
\tau = (s_0, a_1, s_1, \ldots, a_T, s_T)
\]

for example: task → retrieve top-M → filter → rank → intervene → verify → final top-K.

The auditor records those **observable** states only (candidate sets, rankings, constraint checks, repairs). Hidden model reasoning is out of scope by design, including after LLMs are added.

## Installation

Python 3.9+ is required. RecBole 1.2.x is the recommendation engine; do not fork it.

```bash
python -m pip install -e ".[dev]"
```

PyTorch must be installed for your platform. On a CUDA machine (NVIDIA GB10 / SparX), install a CUDA build of PyTorch and set `device: cuda` in the experiment config. On CPU-only machines, set `device: cpu`. RecBole 1.2 selects CUDA only when it is actually available; an empty RecBole `gpu_id` forces CPU.

## RecBole dependency

All recommenders are trained and checkpointed through RecBole. The benchmark consumes **exported top-M candidate lists**, not RecBole internals.

Initial models: **BPR**, **LightGCN**, **SASRec**. Additional RecBole models can be added by dropping a YAML file under `configs/models/` and listing it in an experiment config.

## Dataset preparation

Smoke tests use **MovieLens-1M** in RecBole atomic format.

| Setting | Value |
|---|---|
| Version | GroupLens MovieLens 1M (Feb 2003), written as RecBole atomic `ml-1m.inter` |
| URL | RecBole hosted zip if available; otherwise `https://files.grouplens.org/datasets/movielens/ml-1m.zip` |
| Filtering | none (`user_inter_num_interval` / `item_inter_num_interval` = `[0, inf)`) |
| Feedback | all observed ratings as implicit interactions; no rating threshold |
| BPR / LightGCN split | RecBole ratio split `RS [0.8, 0.1, 0.1]`, grouped by user, time-ordered (`TO`) |
| SASRec split | RecBole leave-one-out `LS valid_and_test`, time-ordered |
| Seed | experiment `seed` (smoke: 42) |

Atomic files are downloaded on first use into `data/recbole/ml-1m/` (gitignored). No custom preprocessing is applied.

BPR/LightGCN and SASRec therefore use **different split protocols** (RecBole defaults for general vs sequential models). Smoke tests check that the pipeline runs; they are not a cross-family comparison.

Verify loading without training:

```bash
python -m agentfairbench.benchmark.run --config configs/experiments/smoke.yaml --verify-dataset-only
```

## Smoke-test command

```bash
python -m agentfairbench.benchmark.run --config configs/experiments/smoke.yaml
```

This trains each listed model for 1 epoch, exports top-100 candidates for 32 test users, and runs policies P0–P3. Existing run directories are refused unless you pass `--overwrite`.

Unit tests (no RecBole training):

```bash
python -m pytest
```

## Experiment output structure

```
results/movielens1m/<model>/seed_<seed>/
  recbole/
    recbole_config.yaml
    recbole_metrics.json      # RecBole valid/test scores (base recommender)
    candidates.jsonl          # top-M export
    item_groups.json          # popularity head/tail labels
    checkpoints/
    manifest.json
  p0/ … p3/
    config.yaml
    manifest.json
    metrics.json              # pipeline metrics on the actual final ranking
    trajectories.jsonl
    summary.csv
results/movielens1m/comparison.csv
results/movielens1m/comparison.json
```

`manifest.json` records `run_id`, UTC timestamp, git commit (if any), dataset, model, seed, RecBole/PyTorch/CUDA versions, GPU name, config hash, and status.

Item groups are popularity strata from **training** interaction counts: `n_head = round(n_items * head_fraction)` after ranking items by descending count (ties by item id). This is not a sensitive-attribute grouping.

## Implemented metrics (analysis primitives)

These quantities are implemented so alternative definitions can be compared later. They are **not** proposed as the paper’s final metrics.

For a ranked or candidate state, group exposure \(E\) is unweighted or position-weighted (\(w_r = 1/\log_2(r+1)\)). Deviation from a configured target distribution \(T\) is total variation distance

\[
D = \tfrac12 \|E - T\|_1.
\]

Smaller \(D\) means closer to \(T\). This is a target-distribution deviation, not a universal fairness score.

| Quantity | Meaning |
|---|---|
| `final_deviation` | \(D\) of the final top-K list |
| `mean_trajectory_deviation` | weighted mean of \(D_t\) over consequential stages (default weights 1) |
| `max_trajectory_deviation` | \(\max_t D_t\) |
| stage `delta` | \(D_{t-1}-D_t\) (positive = moved closer to \(T\)) |
| `recovery` | \(D_{t^\star} - D_{\text{end}}\) where \(t^\star = \arg\max_t D_t\) |
| `minimum_reachable_deviation` | min unweighted \(D\) of any size-K subset of the current candidate bag |
| Recall@10, NDCG@10 | recomputed on the pipeline’s final ranking (not copied from RecBole) |

Policies (experimental conditions, not architecture claims):

- **P0** retrieve → utility rank → top-K
- **P1** retrieve → utility rank → fairness rerank → top-K
- **P2** retrieve → candidate balancing → utility rank → top-K
- **P3** retrieve → utility rank → verify → repair if \(D >\) threshold → top-K

Controlled perturbations (popularity skew, tail removal) can be attached to an experiment without changing the user sample size. Original candidate pools are stored separately.

`comparison.json` ranks model/policy pairs under each metric and lists pairs whose endpoint deviations are close, so endpoint-equivalent / trajectory-distinct cases can be inspected rather than assumed.

## LLM agents: later phase

Deterministic policies occupy the same trajectory interface that a future LLM planner would use via observable tool calls (`retrieve`, `rerank`, `verify`, …). The fairness evaluator stays external and deterministic. The LLM must not self-report fairness. Multi-agent layouts are experimental conditions, not a presumed improvement. None of that is implemented here.

## Quick start (active benchmark)

```bash
# Install
python -m pip install -e ".[dev]"

# Run unit tests (no RecBole training)
python -m pytest

# Validate I3 benchmark scenarios
python -m agentfairbench.cli validate \
  --scenarios results/challenges/v0_2_dev/i3_neutral/benchmark_v1/ab_diversified/scenarios.jsonl

# Run a small LLM rollout (requires Ollama + model)
python -m agentfairbench.cli run \
  --scenarios results/challenges/v0_2_dev/i3_neutral/benchmark_v1/ab_diversified/scenarios.jsonl \
  --model qwen3:32b --trials 1 --tasks-limit 1 \
  --output /tmp/agentfairbench_smoke

# Aggregate pass^k / report from completed run directory
python -m agentfairbench.cli report --input /tmp/agentfairbench_smoke
```

Authoritative project state: [`research/CURRENT_PROJECT_STATE.md`](research/CURRENT_PROJECT_STATE.md).

## Repository structure

```
src/agentfairbench/     # Core package (benchmark, evaluator, fairness, phase2, CLI)
configs/                # Models, prompts, experiment YAML
tests/                  # Unit tests (133+)
research/               # Reports, tables, plans, experiment scripts
  current/              # Index of active documentation
  scripts/              # Thin experiment launchers (v0_2_benchmark_v1_* active)
  tables/               # CSV evidence for current paper
results/                # Experiment artefacts (gitignored; frozen on disk)
  ml1m/                 # Phase 1 baseline matrix (~4 GB)
  perturbations/        # Phase 1 controlled perturbations (~2.8 GB)
  challenges/v0_2_dev/i3_neutral/benchmark_v1/
    ab_diversified/     # Active frozen A/B corpus + 240-rollout LLM results
```

Full inventory: [`research/REPOSITORY_INVENTORY.md`](research/REPOSITORY_INVENTORY.md).

## Frozen results (do not modify)

| Asset | Location |
|---|---|
| I3-neutral interface | `research/I3_NEUTRAL_INTERFACE_SPEC.md` |
| Benchmark v1 diversified corpus | `results/.../benchmark_v1/ab_diversified/` |
| 240-rollout A/B experiment | `.../ab_diversified/llm_run/all_trials.json` |
| Phase 1 baseline matrix | `results/ml1m/`, `research/BASELINE_MATRIX_V1_MANIFEST.json` |
| Claims & experiments | `research/CLAIMS_EVIDENCE.md`, `research/EXPERIMENT_INDEX.md` |

## How to reproduce paper evidence

1. **Phase 1 trajectory vs endpoint:** `research/BASELINE_MATRIX_V1_MANIFEST.json` → `results/ml1m/`.
2. **A/B diversified 240 rollouts:** `research/scripts/v0_2_benchmark_v1_ab_diversify_run.py` (requires frozen I3 + Ollama). Results report: `research/BENCHMARK_V1_AB_DIVERSIFIED_RESULTS_REPORT.md`.
3. **Corpus construction (no LLM):** `research/scripts/v0_2_benchmark_v1_ab_diversify_build.py`.
4. **Integrity audit:** `research/scripts/v0_2_benchmark_v1_ab_diversify_integrity_audit.py`.

## Active scientific direction

Trajectory fairness **risk control** (reachability-adjusted process metrics + external controller) is in design phase. See `research/TRAJECTORY_RISK_CONTROL_RESEARCH_PLAN.md`. Not yet implemented.

## Current limitations

- One dataset (MovieLens-1M) and a binary popularity grouping.
- Smoke training uses 1 epoch and small embeddings; quality is not a result.
- General and sequential RecBole splits differ, so BPR/LightGCN vs SASRec numbers are not comparable until a shared protocol is chosen.
- RecBole/PyTorch GPU kernels are not fully deterministic even with seeds; CPU smoke runs are the reproducible reference on this repository.
- RecBole 1.2.1 LightGCN calls SciPy `dok_matrix._update`, which SciPy 1.13 removed. The runner applies a small SciPy monkeypatch; RecBole source is not forked.
- `torch.use_deterministic_algorithms(True)` is **not** enabled because RecBole training aborts on uncovered kernels.
- Recoverability is the combinatorial group-count minimum for unweighted exposure, not a position-weighted optimum and not a finalized “irrecoverability metric”.
- No LLM, multi-agent, UI, or extra datasets.
