# AgentFairBench — Phase 1 implementation status

Written after the first local smoke runs. Numbers below are from those runs, not from a full experimental campaign. No LLM agents were added.

## Environment

Recorded on 17 Aug 2026, host `Het-MacBook-Pro.local` (Apple M4 Max, 36 GB, Metal GPU). This is **not** the NVIDIA GB10 SparX cluster; CUDA is unavailable here. SparX training should set `device: cuda`.

| Item | Value |
|---|---|
| Directory | `/Users/Shared/Het/PhD/FAIR_BENCH` |
| Python | 3.9.6 (Command Line Tools) |
| PyTorch | 2.4.1 (no CUDA build) |
| CUDA available | False |
| CUDA version | None |
| GPU name (manifest) | `mps` (Apple M4 Max present; RecBole used CPU) |
| RecBole | 1.2.1 |
| NumPy | 1.26.4 |
| pandas | 2.3.1 |
| SciPy | 1.13.1 |
| pytest | 8.3.5 |
| Git | repository initialized; no commits yet (`git_commit` in manifests is `null`) |

RecBole smoke runs used `device: cpu`.

## Repository tree

Source and configs only (data, checkpoints, and result artefacts are gitignored):

```
.gitignore
README.md
pyproject.toml
configs/datasets/ml-1m.yaml
configs/experiments/smoke.yaml
configs/models/bpr.yaml
configs/models/lightgcn.yaml
configs/models/sasrec.yaml
src/agentfairbench/__init__.py
src/agentfairbench/benchmark/__main__.py
src/agentfairbench/benchmark/run.py
src/agentfairbench/benchmark/summarize.py
src/agentfairbench/fairness/endpoint.py
src/agentfairbench/fairness/exposure.py
src/agentfairbench/fairness/recovery.py
src/agentfairbench/fairness/trajectory.py
src/agentfairbench/perturbations/candidate_bias.py
src/agentfairbench/pipeline/policies.py
src/agentfairbench/pipeline/stages.py
src/agentfairbench/recbole/predictions.py
src/agentfairbench/recbole/runner.py
src/agentfairbench/trajectories/logger.py
src/agentfairbench/trajectories/schema.py
src/agentfairbench/utils/io.py
src/agentfairbench/utils/seed.py
tests/test_exposure.py
tests/test_manifest.py
tests/test_perturbations.py
tests/test_recovery.py
tests/test_synthetic_e2e.py
tests/test_trajectory_metrics.py
tests/test_trajectory_schema.py
```

Canonical command: `python -m agentfairbench.benchmark.run --config configs/experiments/smoke.yaml`

## Implemented components

- RecBole wrapper: train, evaluate, checkpoint, top-M export (`M=100`) for BPR, LightGCN, SASRec.
- MovieLens-1M atomic files: RecBole S3 zip returned HTTP 403; official GroupLens `ratings.dat` was converted to RecBole `ml-1m.inter` with no filtering (1,000,209 rows; 6040 users; 3706 items).
- Trajectory JSONL schema with `consequential` flag.
- Unweighted and position-weighted group exposure; TV deviation from a configured target distribution.
- Endpoint deviation; mean/max trajectory deviation; stage deltas; recovery.
- `minimum_reachable_deviation` via group-count allocation (not brute-force subsets).
- Policies P0–P3.
- Popularity-skew and tail-removal perturbations (deterministic; original pool retained).
- Per-run `config.yaml`, `manifest.json`, `metrics.json`, `trajectories.jsonl`, `summary.csv`; overwrite refused without `--overwrite`.
- Comparison table and multi-metric ranking in `results/ml1m/comparison.csv` / `comparison.json`.
- Pipeline Recall@10 / NDCG@10 recomputed on the **final** ranking. RecBole test scores stored separately as `base_recbole_test_metrics`.

Item groups: popularity quantile on **training** counts, `n_head = round(n_items * 0.2)` → 741 head / 2965 tail. Target distribution for smoke: 50% head / 50% tail. This is a target-distribution deviation, not a sensitive-attribute fairness claim.

## Tests

```
python -m pytest tests
29 passed, 0 failed
```

Coverage includes exposure, TV distance, position weights, stage deltas, trajectory aggregation, recoverability, perturbation reproducibility, trajectory JSONL round-trip, manifest keys, and the synthetic H/T end-to-end policy example.

## Smoke-run status

Config: MovieLens-1M, seed 42, 1 epoch, 32 test users, `M=100`, `K=10`, policies P0–P3. No users were dropped (`n_failed_users = 0` for all twelve runs).

| Model | Train/eval/checkpoint/top-M | P0–P3 | Notes |
|---|---|---|---|
| BPR | yes | yes | RecBole test Recall@10=0.0398, NDCG@10=0.0632. After 1 epoch the exported top-100 was all head for the sampled users, so P0–P3 were identical. |
| LightGCN | yes | yes | Same all-head retrieve pattern after 1 epoch. SciPy 1.13 shim required (see known issues). RecBole test Recall@10=0.0385, NDCG@10=0.0628. |
| SASRec | yes | yes | Mixed head/tail pools for 25/32 users. Policies **differ**. RecBole test Recall@10=0.1131, NDCG@10=0.0550 (leave-one-out split; not comparable to BPR/LightGCN). |

SASRec pipeline aggregates (32 users):

| Policy | Recall@10 | NDCG@10 | endpoint D | mean traj D | max D | recovery | min reachable D (at retrieve) |
|---|---|---|---|---|---|---|---|
| P0 | 0.1875 | 0.1081 | 0.4938 | 0.4452 | 0.4938 | 0.0000 | 0.1813 |
| P1 | 0.1875 | 0.1101 | 0.1813 | 0.2530 | 0.3966 | 0.2153 | 0.1813 |
| P2 | 0.1875 | 0.1081 | 0.4000 | 0.3259 | 0.4800 | 0.0800 | 0.1813 |
| P3 | 0.1875 | 0.1101 | 0.1813 | 0.2530 | 0.3966 | 0.2153 | 0.1813 |

P1 vs P0: endpoint and trajectory both change; NDCG@10 is slightly higher for P1 on this 1-epoch sample (0.110 vs 0.108). That is **not** a finding that fairness interventions improve utility.

## Example trajectory

SASRec, seed 42, user `1273`, target \(T=(0.5,0.5)\), unweighted exposure.

Retrieved pool: 88 head / 12 tail. `minimum_reachable_deviation = 0` (a 5/5 top-10 is feasible).

**P0** (utility only):

| step | stage | consequential | group counts | D |
|---|---|---|---|---|
| 0 | task | no | — | — |
| 1 | retrieve | yes | 88 / 12 | 0.38 |
| 2 | rank | no | 88 / 12 | 0.38 |
| 3 | final | yes | 10 / 0 | 0.50 |

**P1** (late rerank): retrieve D=0.38 → fairness_rerank 5/5 D=0.00 → final D=0.00.

**P2** (early balance): retrieve D=0.38 → candidate_balance 12/12 D=0.00 → utility rank of that pool still returns 10 head items → final D=0.50.

P0 and P2 therefore share endpoint deviation 0.50 on this user while the intermediate states differ. That is the endpoint-equivalent / trajectory-distinct pattern the auditor is meant to expose. It is one user in a 1-epoch smoke run, not a paper result.

## Example fairness calculation

Unweighted exposure of a size-K list is group count / K. For P0 final `[10 head, 0 tail]`:

\[
E=(1.0,\ 0.0),\quad
D=\tfrac12(|1-0.5|+|0-0.5|)=0.5.
\]

For P1 final `[5 head, 5 tail]`: \(E=(0.5,0.5)\), \(D=0\).

Stage delta on P1 from retrieve to rerank: \(\Delta = 0.38 - 0 = 0.38\) (moved closer to \(T\)).

## Recoverability example

Synthetic (unit test): \(K=10\), \(T=(0.5,0.5)\), bag = 100 head + 2 tail → best allocation 8/2, `minimum_reachable_deviation = 0.3`. Perfect 5/5 is impossible.

Real BPR user `1143`: retrieve bag = 100 head + 0 tail → `minimum_reachable_deviation = 0.5`. No policy can reach \(T\) from that bag. That is why BPR/LightGCN P0–P3 collapsed after 1 epoch.

Real SASRec user `1273`: 88 head + 12 tail → `minimum_reachable_deviation = 0`. Late intervention can hit \(T\); utility-only final ranking does not.

## Known issues

1. RecBole hosted `ml-1m.zip` (S3) returned **HTTP 403**. Fallback: GroupLens MovieLens-1M converted to RecBole atomic format with no extra filtering.
2. RecBole 1.2.1 LightGCN calls SciPy `dok_matrix._update`, removed in SciPy 1.13. The runner patches SciPy; RecBole source is unmodified.
3. RecBole `Dataset._download` uses `torch.distributed.barrier()` even in single process; we avoid that path by pre-materializing atomic files.
4. BPR and LightGCN 1-epoch top-100 lists were all-head for the 32-user sample, so those policies are not distinguished. SASRec is. Longer training, a larger M, or an explicit perturbation is needed before using BPR/LightGCN for trajectory comparisons.
5. BPR/LightGCN use RecBole ratio split `RS [0.8,0.1,0.1]` (time-ordered). SASRec uses leave-one-out `LS`. Cross-family numbers are not comparable.
6. `gpu_name` in manifests is `mps` on this Mac because CUDA is absent. RecBole still ran on CPU (`gpu_id` emptied). On SparX, set `device: cuda`.
7. `torch.use_deterministic_algorithms(True)` is not enabled; RecBole training aborts on uncovered kernels. Seeds are set for Python, NumPy, PyTorch, and RecBole.
8. RecBole writes `log/` and `log_tensorboard/` in the working directory (gitignored).
9. Unweighted exposure of 100 identical-group items previously summed to `1.0000000000000007` via repeated `1/100`. Count/`n` is now used; existing BPR JSONL still has the old floats.
10. No git commit yet, so manifests record `git_commit: null`.

## Next recommended step

Do **not** launch the full seed matrix or LLM agents yet.

Recommended next step, when you ask for it: either (a) push this repository to the SparX cluster and repeat the same smoke command with `device: cuda`, or (b) keep local CPU and add a **controlled perturbation** smoke (popularity skew / tail removal) on the existing SASRec candidates so recoverability can be varied without retraining. After that, decide whether 1-epoch BPR/LightGCN is enough infrastructure evidence or whether a slightly longer base-model train is needed before multi-seed runs.
