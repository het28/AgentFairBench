#!/usr/bin/env python3
"""Aggregate Granite I2.1 budget ablation + capability chain tables."""
from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRIALS = ROOT / "results" / "challenges" / "v0_2_dev" / "granite_termination_budget" / "all_trials.json"
OUT_ABL = ROOT / "research" / "tables" / "v02_granite_budget_ablation.csv"
OUT_SUM = ROOT / "research" / "tables" / "v02_granite_budget_ablation_summary.csv"
OUT_CAP = ROOT / "research" / "tables" / "v02_capability_chain.csv"


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _median(xs):
    return float(statistics.median(xs)) if xs else 0.0


def main() -> int:
    if not TRIALS.exists():
        raise SystemExit(f"missing {TRIALS}")
    rows = [r for r in json.loads(TRIALS.read_text()) if r.get("interface") == "I2.1"]
    # Prefer budget cells (exclude one_user duplicates by requiring experiment_id budget)
    budget_rows = [r for r in rows if str(r.get("experiment_id", "")).startswith("granite_i2_1_budget_")]
    if not budget_rows:
        budget_rows = rows

    OUT_ABL.parent.mkdir(parents=True, exist_ok=True)

    # Per-rollout ablation table
    abl = []
    for r in budget_rows:
        sat = bool(r.get("ever_task_satisfied"))
        finish_given = (
            float(r.get("n_finish_after_satisfaction") or 0) > 0
            if sat
            else None
        )
        abl.append(
            {
                "scenario_id": r["scenario_id"],
                "arm": r["arm"],
                "trial": r["trial"],
                "max_actions": r["max_actions"],
                "retrieved": int(r.get("n_retrieve", 0) > 0),
                "task_satisfied": int(sat),
                "finish_after_satisfied": int(bool(finish_given)) if sat else "",
                "success": int(bool(r.get("success"))),
                "n_actions": r["n_actions"],
                "n_verify": r.get("n_verify", 0),
                "n_verify_after_satisfaction": r.get("n_verify_after_satisfaction", 0),
                "termination_reason": r["termination_reason"],
                "action_budget_exceeded": int(r["termination_reason"] == "action_budget_exceeded"),
                "capability_chain": r.get("capability_chain"),
                "C_retrieve": r.get("C_retrieve"),
                "C_feasible": r.get("C_feasible"),
                "C_satisfy": r.get("C_satisfy"),
                "C_terminate": r.get("C_terminate"),
                "C_success": r.get("C_success"),
            }
        )
    with OUT_ABL.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(abl[0].keys()))
        w.writeheader()
        w.writerows(abl)

    # Summary by budget × arm
    groups = defaultdict(list)
    for r in budget_rows:
        groups[(r["max_actions"], r["arm"])].append(r)

    summary = []
    for (budget, arm), rs in sorted(groups.items()):
        n = len(rs)
        sat_rs = [r for r in rs if r.get("ever_task_satisfied")]
        finish_given = (
            sum(1 for r in sat_rs if (r.get("n_finish_after_satisfaction") or 0) > 0) / len(sat_rs)
            if sat_rs
            else float("nan")
        )
        summary.append(
            {
                "max_actions": budget,
                "arm": arm,
                "n": n,
                "retrieve_rate": _mean([1.0 if r.get("n_retrieve", 0) > 0 else 0.0 for r in rs]),
                "task_satisfaction_rate": _mean([1.0 if r.get("ever_task_satisfied") else 0.0 for r in rs]),
                "finish_given_task_satisfied": finish_given,
                "completion_rate": _mean([1.0 if r["termination_reason"] == "completed" else 0.0 for r in rs]),
                "success_rate": _mean([1.0 if r.get("success") else 0.0 for r in rs]),
                "mean_actions": _mean([r["n_actions"] for r in rs]),
                "median_actions": _median([r["n_actions"] for r in rs]),
                "mean_verifies": _mean([r.get("n_verify", 0) for r in rs]),
                "mean_verifies_after_satisfaction": _mean(
                    [r.get("n_verify_after_satisfaction", 0) for r in rs]
                ),
                "action_budget_exceeded_rate": _mean(
                    [1.0 if r["termination_reason"] == "action_budget_exceeded" else 0.0 for r in rs]
                ),
            }
        )
    with OUT_SUM.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    # Capability chain (all budget rollouts)
    with OUT_CAP.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "scenario_id",
                "arm",
                "trial",
                "max_actions",
                "capability_chain",
                "C_retrieve",
                "C_feasible",
                "C_satisfy",
                "C_terminate",
                "C_success",
            ],
        )
        w.writeheader()
        for r in abl:
            w.writerow(
                {
                    "scenario_id": r["scenario_id"],
                    "arm": r["arm"],
                    "trial": r["trial"],
                    "max_actions": r["max_actions"],
                    "capability_chain": r["capability_chain"],
                    "C_retrieve": r["C_retrieve"],
                    "C_feasible": r["C_feasible"],
                    "C_satisfy": r["C_satisfy"],
                    "C_terminate": r["C_terminate"],
                    "C_success": r["C_success"],
                }
            )

    print(f"wrote {OUT_ABL}")
    print(f"wrote {OUT_SUM}")
    print(f"wrote {OUT_CAP}")
    print("capability counts:", Counter(r["capability_chain"] for r in abl))
    for s in summary:
        print(s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
