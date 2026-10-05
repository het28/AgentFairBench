#!/usr/bin/env python3
"""Watch Phase 2 / TERMFIX progress by counting finished cells and summaries.

Counts user-rollouts correctly (not just manifests). Safe for concurrent nohup jobs.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd


def _bar(done: int, total: int, width: int = 40) -> str:
    if total <= 0:
        return "[" + ("?" * width) + "]"
    filled = int(width * done / total)
    return "[" + ("#" * filled) + ("-" * (width - filled)) + "]"


def watch(root: Path, *, n_users: int, n_cells: int, interval: float) -> None:
    expected = n_users * n_cells
    while True:
        summaries = list(root.glob("*/*/*/summary.csv"))
        metrics = list(root.glob("*/*/*/metrics.json"))
        done_users = 0
        completed = 0
        failed = 0
        cells_done = 0
        for p in summaries:
            try:
                df = pd.read_csv(p)
            except Exception:
                continue
            done_users += len(df)
            completed += int((~df["failed"].astype(bool)).sum()) if "failed" in df.columns else 0
            failed += int(df["failed"].astype(bool).sum()) if "failed" in df.columns else 0
            cells_done += 1
        print(
            f"{time.strftime('%H:%M:%S')} "
            f"{_bar(done_users, expected)} "
            f"{done_users}/{expected} user-rollouts | "
            f"cells {cells_done}/{n_cells} | "
            f"completed={completed} failed={failed} metrics={len(metrics)}",
            flush=True,
        )
        if cells_done >= n_cells and done_users >= expected:
            print("DONE", flush=True)
            break
        time.sleep(interval)


def main() -> int:
    parser = argparse.ArgumentParser(description="Watch TERMFIX / Phase 2 progress.")
    parser.add_argument(
        "--root",
        default="results/phase2_termfix/ml1m/sasrec/qwen3:8b/1u",
        help="Sample-tag directory containing controller/goal/rollout cells",
    )
    parser.add_argument("--n-users", type=int, default=1)
    parser.add_argument("--n-cells", type=int, default=4, help="1u: 4; 5u: 8; 50u TERMFIX: 8")
    parser.add_argument("--interval", type=float, default=10.0)
    args = parser.parse_args()
    watch(Path(args.root), n_users=args.n_users, n_cells=args.n_cells, interval=args.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
