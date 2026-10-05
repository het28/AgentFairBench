from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Optional, Sequence

import pandas as pd

from agentfairbench.utils.io import read_json, write_json


RANK_METRICS = [
    "recall_at_10",
    "ndcg_at_10",
    "endpoint_deviation",
    "mean_trajectory_deviation",
    "compressed_mean_trajectory_deviation",
    "max_trajectory_deviation",
    "trajectory_variation",
    "recovery",
    "minimum_reachable_deviation",
]


def summarize_run_dir(run_dir: Path) -> dict[str, Any]:
    metrics = read_json(run_dir / "metrics.json")
    manifest = read_json(run_dir / "manifest.json")
    return {
        "path": str(run_dir),
        "dataset": manifest.get("dataset"),
        "model": manifest.get("model"),
        "seed": manifest.get("seed"),
        "policy": manifest.get("policy") or run_dir.name.upper(),
        "status": manifest.get("status"),
        **{key: metrics.get(key) for key in RANK_METRICS},
        "n_users": metrics.get("n_users"),
        "n_users_missing_ground_truth": metrics.get("n_users_missing_ground_truth"),
        "n_failed_users": metrics.get("n_failed_users"),
        "base_recbole_test_metrics": metrics.get("base_recbole_test_metrics"),
    }


def collect_policy_runs(results_root: Path) -> list[dict[str, Any]]:
    rows = []
    for manifest in sorted(Path(results_root).rglob("manifest.json")):
        run_dir = manifest.parent
        if not (run_dir / "metrics.json").exists():
            continue
        payload = read_json(manifest)
        if payload.get("kind") not in {None, "policy"} and payload.get("policy") is None:
            continue
        if "policy" not in payload and run_dir.name.upper() not in {"P0", "P1", "P2", "P3"}:
            continue
        rows.append(summarize_run_dir(run_dir))
    return rows


def rank_systems(rows: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Rank model/policy systems under each metric. No conclusions are attached."""
    higher_is_better = {"recall_at_10", "ndcg_at_10", "recovery"}
    rankings: dict[str, list[dict[str, Any]]] = {}
    for metric in RANK_METRICS:
        sortable = [row for row in rows if row.get(metric) is not None]
        reverse = metric in higher_is_better
        ordered = sorted(
            sortable,
            key=lambda r: (r[metric], str(r.get("model")), str(r.get("policy"))),
            reverse=reverse,
        )
        labelled = []
        for idx, row in enumerate(ordered, start=1):
            labelled.append(
                {
                    "rank": idx,
                    "system": f"{row.get('model')}::{row.get('policy')}",
                    "model": row.get("model"),
                    "policy": row.get("policy"),
                    "seed": row.get("seed"),
                    metric: row.get(metric),
                }
            )
        rankings[metric] = labelled
    return rankings


def endpoint_similar_pairs(
    rows: Sequence[dict[str, Any]],
    *,
    abs_tolerance: float = 0.02,
) -> list[dict[str, Any]]:
    """Pairs whose endpoint deviation is close while trajectory stats may differ."""
    usable = [r for r in rows if r.get("endpoint_deviation") is not None]
    pairs = []
    for i, left in enumerate(usable):
        for right in usable[i + 1 :]:
            gap = abs(float(left["endpoint_deviation"]) - float(right["endpoint_deviation"]))
            if gap > abs_tolerance:
                continue
            pairs.append(
                {
                    "system_a": f"{left.get('model')}::{left.get('policy')}",
                    "system_b": f"{right.get('model')}::{right.get('policy')}",
                    "endpoint_deviation_a": left["endpoint_deviation"],
                    "endpoint_deviation_b": right["endpoint_deviation"],
                    "endpoint_abs_gap": gap,
                    "mean_trajectory_deviation_a": left.get("mean_trajectory_deviation"),
                    "mean_trajectory_deviation_b": right.get("mean_trajectory_deviation"),
                    "max_trajectory_deviation_a": left.get("max_trajectory_deviation"),
                    "max_trajectory_deviation_b": right.get("max_trajectory_deviation"),
                    "recovery_a": left.get("recovery"),
                    "recovery_b": right.get("recovery"),
                    "ndcg_at_10_a": left.get("ndcg_at_10"),
                    "ndcg_at_10_b": right.get("ndcg_at_10"),
                }
            )
    pairs.sort(key=lambda p: p["endpoint_abs_gap"])
    return pairs


def write_summary(results_root: Path, output_dir: Optional[Path] = None) -> dict[str, Any]:
    rows = collect_policy_runs(results_root)
    output_dir = Path(output_dir or results_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    csv_path = output_dir / "comparison.csv"
    if len(frame):
        columns = [
            "dataset",
            "model",
            "policy",
            "seed",
            "n_users",
            "n_failed_users",
            "n_users_missing_ground_truth",
            *RANK_METRICS,
            "status",
            "path",
        ]
        present = [c for c in columns if c in frame.columns]
        frame[present].to_csv(csv_path, index=False)
    else:
        frame.to_csv(csv_path, index=False)

    payload = {
        "n_runs": len(rows),
        "runs": rows,
        "rankings": rank_systems(rows),
        "endpoint_similar_pairs": endpoint_similar_pairs(rows),
    }
    write_json(output_dir / "comparison.json", payload)
    return payload


def mean_ignore_none(values: Sequence[Optional[float]]) -> Optional[float]:
    present = [float(v) for v in values if v is not None]
    if not present:
        return None
    return float(sum(present) / len(present))


def aggregate_user_rows(user_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        "recall_at_k",
        "ndcg_at_k",
        "final_deviation",
        "mean_trajectory_deviation",
        "compressed_mean_trajectory_deviation",
        "max_trajectory_deviation",
        "recovery",
        "minimum_reachable_deviation",
        "trajectory_variation",
    ]
    summary: dict[str, Any] = {"n_users": len(user_rows)}
    by_key: dict[str, list[Optional[float]]] = defaultdict(list)
    n_missing_gt = 0
    n_failed = 0
    for row in user_rows:
        if row.get("failed"):
            n_failed += 1
        if row.get("recall_at_k") is None:
            n_missing_gt += 1
        for key in keys:
            by_key[key].append(row.get(key))
    summary["n_failed_users"] = n_failed
    summary["n_users_missing_ground_truth"] = n_missing_gt
    summary["recall_at_10"] = mean_ignore_none(by_key["recall_at_k"])
    summary["ndcg_at_10"] = mean_ignore_none(by_key["ndcg_at_k"])
    summary["endpoint_deviation"] = mean_ignore_none(by_key["final_deviation"])
    summary["mean_trajectory_deviation"] = mean_ignore_none(by_key["mean_trajectory_deviation"])
    summary["compressed_mean_trajectory_deviation"] = mean_ignore_none(by_key["compressed_mean_trajectory_deviation"])
    summary["max_trajectory_deviation"] = mean_ignore_none(by_key["max_trajectory_deviation"])
    summary["recovery"] = mean_ignore_none(by_key["recovery"])
    summary["minimum_reachable_deviation"] = mean_ignore_none(by_key["minimum_reachable_deviation"])
    summary["trajectory_variation"] = mean_ignore_none(by_key["trajectory_variation"])
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Summarize AgentFairBench policy runs.")
    parser.add_argument("--results", required=True, help="Results root to scan.")
    parser.add_argument("--output", default=None, help="Directory for comparison.csv/json.")
    args = parser.parse_args(argv)
    payload = write_summary(Path(args.results), Path(args.output) if args.output else None)
    print(f"summarized {payload['n_runs']} policy runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
