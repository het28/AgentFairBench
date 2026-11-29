"""Paper-ready aggregates. Authoritative numbers live in these CSVs, not in Markdown."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

import pandas as pd

from agentfairbench.utils.io import git_commit, repo_root, utc_now_iso, write_json

FULL_SEEDS = (0, 1, 2, 3, 4)
SMOKE_SEED = 42
FULL_N_USERS = 6040
SMOKE_N_USERS = 32

SEED_LEVEL_COLUMNS = [
    "experiment_id",
    "dataset",
    "model",
    "policy",
    "perturbation",
    "perturbation_level",
    "seed",
    "n_users",
    "n_failed_users",
    "ndcg10",
    "recall10",
    "endpoint_tv",
    "mean_trajectory_tv",
    "compressed_mean_trajectory_tv",
    "max_trajectory_tv",
    "trajectory_variation",
    "recovery",
    "min_reachable_tv",
    "recoverability_gap",
    "candidate_head_fraction",
    "candidate_tail_fraction",
    "final_head_fraction",
    "final_tail_fraction",
    "requested_head_fraction",
    "actual_head_fraction",
    "status",
    "path",
]


def split_comparison_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    seeds = frame["seed"].astype(int)
    users = frame["n_users"].astype(int)
    full = frame[(seeds.isin(FULL_SEEDS)) & (users == FULL_N_USERS)].copy()
    smoke = frame[(seeds == SMOKE_SEED) | (users == SMOKE_N_USERS)].copy()
    return full, smoke


def freeze_baseline_matrix_v1(
    comparison_csv: Path,
    output_dir: Path,
    *,
    source_root: Path,
) -> dict[str, Any]:
    frame = pd.read_csv(comparison_csv)
    full, smoke = split_comparison_frame(frame)
    if len(full) != 60:
        raise RuntimeError(f"expected 60 full-matrix rows, found {len(full)}")
    if int(full["n_failed_users"].fillna(0).sum()) != 0:
        raise RuntimeError("baseline freeze found failed users in the 60-run matrix")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    agg_dir = output_dir / "aggregates"
    agg_dir.mkdir(parents=True, exist_ok=True)

    seed_level = _baseline_seed_level(full)
    seed_level.to_csv(agg_dir / "baseline_v1_seed_level.csv", index=False)
    aggregated = aggregate_over_seeds(seed_level)
    aggregated.to_csv(agg_dir / "baseline_v1_seed_aggregated.csv", index=False)

    source_paths = sorted(
        str(Path(p).as_posix())
        for p in full["path"].tolist()
    )
    recbole_paths = sorted(
        {
            str((Path(p).parent.parent / "recbole").as_posix())
            for p in full["path"].tolist()
        }
    )
    manifest = {
        "name": "Baseline Matrix v1",
        "dataset": "ml-1m",
        "models": ["BPR", "LightGCN", "SASRec"],
        "policies": ["P0", "P1", "P2", "P3"],
        "seeds": list(FULL_SEEDS),
        "users_per_run": FULL_N_USERS,
        "M": 100,
        "K": 10,
        "number_of_runs": int(len(full)),
        "number_of_failures": 0,
        "perturbation": None,
        "creation_date": utc_now_iso(),
        "git_commit": git_commit(),
        "source_result_paths": source_paths,
        "source_recbole_paths": recbole_paths,
        "source_comparison_csv": str(Path(comparison_csv).as_posix()),
        "source_root": str(Path(source_root).as_posix()),
        "aggregates": {
            "seed_level": str((agg_dir / "baseline_v1_seed_level.csv").as_posix()),
            "seed_aggregated": str((agg_dir / "baseline_v1_seed_aggregated.csv").as_posix()),
        },
        "smoke_rows_excluded": {
            "n_rows": int(len(smoke)),
            "seed": SMOKE_SEED,
            "n_users": SMOKE_N_USERS,
            "note": "12 older 32-user smoke rows must remain identifiable and must not be mixed into full-matrix scientific summaries.",
        },
        "notes": [
            "Unperturbed RecBole baseline. Models were not retrained for this freeze.",
            "Large artefacts (trajectories.jsonl, candidates.jsonl, checkpoints) stay in place under results/ml1m/; they are not duplicated.",
            "Authoritative numeric summaries are the CSVs under aggregates/, not Markdown tables.",
        ],
    }
    write_json(output_dir / "BASELINE_MATRIX_V1_MANIFEST.json", manifest)
    return manifest


def _baseline_seed_level(full: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in full.iterrows():
        endpoint = float(row["endpoint_deviation"])
        dmin = float(row["minimum_reachable_deviation"])
        rows.append(
            {
                "experiment_id": "BASE-v1",
                "dataset": row["dataset"],
                "model": row["model"],
                "policy": row["policy"],
                "perturbation": "none",
                "perturbation_level": 0.0,
                "seed": int(row["seed"]),
                "n_users": int(row["n_users"]),
                "n_failed_users": int(row["n_failed_users"]),
                "ndcg10": float(row["ndcg_at_10"]),
                "recall10": float(row["recall_at_10"]),
                "endpoint_tv": endpoint,
                "mean_trajectory_tv": float(row["mean_trajectory_deviation"]),
                "compressed_mean_trajectory_tv": float(row["compressed_mean_trajectory_deviation"])
                if "compressed_mean_trajectory_deviation" in full.columns
                else None,
                "max_trajectory_tv": float(row["max_trajectory_deviation"]),
                "trajectory_variation": float(row["trajectory_variation"])
                if "trajectory_variation" in full.columns
                else None,
                "recovery": float(row["recovery"]),
                "min_reachable_tv": dmin,
                "recoverability_gap": endpoint - dmin,
                "candidate_head_fraction": None,
                "candidate_tail_fraction": None,
                "final_head_fraction": None,
                "final_tail_fraction": None,
                "requested_head_fraction": None,
                "actual_head_fraction": None,
                "status": row["status"],
                "path": row["path"],
            }
        )
    return pd.DataFrame(rows, columns=SEED_LEVEL_COLUMNS)


def aggregate_over_seeds(seed_level: pd.DataFrame) -> pd.DataFrame:
    keys = ["experiment_id", "dataset", "model", "policy", "perturbation", "perturbation_level"]
    metrics = [
        "ndcg10",
        "recall10",
        "endpoint_tv",
        "mean_trajectory_tv",
        "compressed_mean_trajectory_tv",
        "max_trajectory_tv",
        "trajectory_variation",
        "recovery",
        "min_reachable_tv",
        "recoverability_gap",
        "candidate_head_fraction",
        "candidate_tail_fraction",
        "final_head_fraction",
        "final_tail_fraction",
        "actual_head_fraction",
    ]
    present_keys = [k for k in keys if k in seed_level.columns]
    grouped = seed_level.groupby(present_keys, dropna=False)
    out_rows = []
    for key, part in grouped:
        record = dict(zip(present_keys, key if isinstance(key, tuple) else (key,)))
        record["n_seeds"] = int(part["seed"].nunique())
        record["n_users"] = int(part["n_users"].iloc[0]) if len(part) else None
        record["n_failed_users_sum"] = int(part["n_failed_users"].fillna(0).sum())
        for metric in metrics:
            if metric not in part.columns:
                continue
            series = pd.to_numeric(part[metric], errors="coerce")
            record[f"{metric}_mean"] = float(series.mean()) if series.notna().any() else None
            record[f"{metric}_std"] = float(series.std(ddof=1)) if series.notna().sum() > 1 else 0.0
        out_rows.append(record)
    return pd.DataFrame(out_rows)


def write_experiment_aggregates(seed_level: pd.DataFrame, output_dir: Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ordered = seed_level[[c for c in SEED_LEVEL_COLUMNS if c in seed_level.columns]]
    ordered.to_csv(output_dir / "seed_level.csv", index=False)
    aggregate_over_seeds(seed_level).to_csv(output_dir / "seed_aggregated.csv", index=False)


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Freeze Baseline Matrix v1 aggregates.")
    parser.add_argument(
        "--comparison",
        default="results/ml1m/comparison.csv",
        help="comparison.csv that may still contain seed-42 smoke rows.",
    )
    parser.add_argument(
        "--output",
        default="research",
        help="Directory for the baseline manifest and aggregate CSVs.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    root = repo_root()
    manifest = freeze_baseline_matrix_v1(
        Path(args.comparison) if Path(args.comparison).is_absolute() else root / args.comparison,
        Path(args.output) if Path(args.output).is_absolute() else root / args.output,
        source_root=root / "results" / "ml1m",
    )
    print(f"froze {manifest['number_of_runs']} full runs; excluded {manifest['smoke_rows_excluded']['n_rows']} smoke rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
