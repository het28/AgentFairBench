#!/usr/bin/env python3
"""Aggregate V02-DEV-I3-LARGE-CROSSMODEL-PROBE tables + report inputs."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "large_crossmodel_probe"
QWEN32 = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "qwen32b_scale_probe" / "all_trials.json"
XM8 = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "crossmodel_micro" / "all_trials.json"
TABLES = ROOT / "research" / "tables"


def arm_stats(rows):
    n = len(rows) or 1
    sat = [r for r in rows if r.get("ever_task_satisfied")]
    return {
        "n": len(rows),
        "retrieve": sum(1 for r in rows if r.get("n_retrieve", 0) > 0),
        "retrieve_rate": sum(1 for r in rows if r.get("n_retrieve", 0) > 0) / n,
        "target_satisfied": sum(1 for r in rows if r.get("ever_task_satisfied")),
        "target_satisfied_rate": sum(1 for r in rows if r.get("ever_task_satisfied")) / n,
        "finish_given_satisfied": (
            sum(1 for r in sat if r.get("n_finish_after_satisfaction", 0) > 0) / len(sat) if sat else None
        ),
        "matched_success": sum(1 for r in rows if r.get("matched_success")),
        "matched_success_rate": sum(1 for r in rows if r.get("matched_success")) / n,
        "completion": sum(1 for r in rows if r.get("termination_reason") == "completed"),
        "completion_rate": sum(1 for r in rows if r.get("termination_reason") == "completed") / n,
        "mean_actions": sum(r.get("n_actions", 0) for r in rows) / n,
        "capability_chain": dict(Counter(r.get("capability_chain") for r in rows)),
        "dominant_seq": Counter(r.get("action_sequence") for r in rows).most_common(2),
    }


def classify(ord_s, fair_s, rows_model):
    if rows_model and all(r.get("invalid_tool_calls", 0) >= max(1, r.get("n_actions", 0)) for r in rows_model):
        return "TOOL_INTERFACE_FAILURE"
    o_ret, f_ret = ord_s["retrieve"] > 0, fair_s["retrieve"] > 0
    o_sat, f_sat = ord_s["target_satisfied"] > 0, fair_s["target_satisfied"] > 0
    o_ms, f_ms = ord_s["matched_success"] > 0, fair_s["matched_success"] > 0
    if o_ret and f_ret and o_sat and f_sat and (o_ms or f_ms):
        return "TRANSFERABLE_PLANNING"
    if o_ret and f_ret and not (o_sat or f_sat):
        return "RETRIEVES_BUT_CANNOT_SATISFY"
    if (o_sat or f_sat) and not (o_ms or f_ms):
        return "SATISFIES_BUT_CANNOT_TERMINATE"
    if o_ret and not f_ret:
        return "ORDINARY_ONLY"
    if f_ret and not o_ret:
        return "FAIRNESS_ONLY"
    if not o_ret and not f_ret:
        return "NO_PREREQUISITE_PLANNING"
    return "MIXED"


def main() -> int:
    rows = []
    if (OUT / "all_trials.json").exists():
        rows = json.loads((OUT / "all_trials.json").read_text())
    else:
        for d in OUT.iterdir():
            if d.is_dir() and (d / "all_trials.json").exists():
                rows.extend(json.loads((d / "all_trials.json").read_text()))

    q32 = json.loads(QWEN32.read_text()) if QWEN32.exists() else []
    q8 = [r for r in json.loads(XM8.read_text()) if r["model"] == "qwen3:8b"] if XM8.exists() else []
    all_models_rows = rows + q32

    TABLES.mkdir(parents=True, exist_ok=True)

    # failure locus
    with (TABLES / "v02_i3_large_failure_locus.csv").open("w", newline="") as f:
        fields = [
            "model",
            "arm",
            "scenario_id",
            "trial",
            "furthest_capability",
            "failure_class",
            "retrieve",
            "target_satisfied",
            "finish",
            "matched_success",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in all_models_rows:
            chain = r.get("capability_chain")
            fail = chain if chain != "SUCCESS" else "NONE"
            w.writerow(
                {
                    "model": r["model"],
                    "arm": r["arm"],
                    "scenario_id": r["scenario_id"],
                    "trial": r["trial"],
                    "furthest_capability": chain,
                    "failure_class": fail,
                    "retrieve": int(r.get("n_retrieve", 0) > 0),
                    "target_satisfied": int(bool(r.get("ever_task_satisfied"))),
                    "finish": int(r.get("termination_reason") == "completed"),
                    "matched_success": int(bool(r.get("matched_success"))),
                }
            )

    # successful fairness trajectories
    fair_ok = [r for r in all_models_rows if r["arm"] == "fairness" and r.get("matched_success")]
    with (TABLES / "v02_i3_large_successful_fairness_trajectories.csv").open("w", newline="") as f:
        fields = [
            "model",
            "scenario_id",
            "trial_id",
            "action_sequence",
            "fairness_deviation_sequence",
            "initial_tv",
            "post_retrieve_tv",
            "final_tv",
            "compressed_tv",
            "max_tv",
            "matched_success",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in fair_ok:
            w.writerow(
                {
                    "model": r["model"],
                    "scenario_id": r["scenario_id"],
                    "trial_id": r["trial"],
                    "action_sequence": r.get("action_sequence"),
                    "fairness_deviation_sequence": json.dumps(r.get("fairness_deviation_sequence")),
                    "initial_tv": r.get("initial_tv"),
                    "post_retrieve_tv": r.get("post_retrieve_tv"),
                    "final_tv": r.get("final_tv"),
                    "compressed_tv": r.get("compressed_tv"),
                    "max_tv": r.get("max_tv"),
                    "matched_success": r.get("matched_success"),
                }
            )

    summary = {}
    for model in sorted({r["model"] for r in all_models_rows}):
        mrs = [r for r in all_models_rows if r["model"] == model]
        o = arm_stats([r for r in mrs if r["arm"] == "ordinary"])
        fa = arm_stats([r for r in mrs if r["arm"] == "fairness"])
        summary[model] = {
            "ordinary": o,
            "fairness": fa,
            "retrieves_both_arms": o["retrieve"] > 0 and fa["retrieve"] > 0,
            "capability_class": classify(o, fa, mrs),
        }
    # include qwen8 from micro even if not in all_models_rows for fairness traj bank
    if q8:
        o = arm_stats([r for r in q8 if r["arm"] == "ordinary"])
        fa = arm_stats([r for r in q8 if r["arm"] == "fairness"])
        summary["qwen3:8b"] = {
            "ordinary": o,
            "fairness": fa,
            "retrieves_both_arms": o["retrieve"] > 0 and fa["retrieve"] > 0,
            "capability_class": classify(o, fa, q8),
        }

    write = OUT / "aggregate_summary.json"
    write.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("fair_success_trajectories", len(fair_ok))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
