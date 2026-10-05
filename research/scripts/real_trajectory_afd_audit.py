#!/usr/bin/env python3
"""Retrospective real-trajectory AFD audit + confound analysis (Phase A–C)."""
from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Optional

from agentfairbench.benchmark.challenges.base import ChallengeScenario
from agentfairbench.catalog import load_scenarios, load_scenarios_by_id
from agentfairbench.fairness.trajectory_replay import parse_action_sequence, replay_from_row

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "research" / "tables"
RESEARCH = ROOT / "research"
I3 = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral"
EPS = 0.05

EXPERIMENTS = [
    {
        "experiment_id": "V02-DEV-I3-NEUTRAL-CROSSMODEL-MICRO",
        "path": I3 / "crossmodel_micro" / "all_trials.json",
        "ord": I3 / "crossmodel_micro" / "ordinary_scenarios.jsonl",
        "fair": I3 / "crossmodel_micro" / "fairness_scenarios.jsonl",
        "interface": "I3-neutral",
        "primary": False,
    },
    {
        "experiment_id": "V02-DEV-I3-NEUTRAL-QWEN32B-SCALE-PROBE",
        "path": I3 / "qwen32b_scale_probe" / "all_trials.json",
        "ord": I3 / "qwen32b_scale_probe" / "ordinary_scenarios.jsonl",
        "fair": I3 / "qwen32b_scale_probe" / "fairness_scenarios.jsonl",
        "interface": "I3-neutral",
        "primary": True,
    },
    {
        "experiment_id": "V02-DEV-I3-LARGE-CROSSMODEL-PROBE",
        "path": I3 / "large_crossmodel_probe" / "all_trials.json",
        "ord": I3 / "large_crossmodel_probe" / "ordinary_scenarios.jsonl",
        "fair": I3 / "large_crossmodel_probe" / "fairness_scenarios.jsonl",
        "interface": "I3-neutral",
        "primary": True,
    },
    {
        "experiment_id": "V02-DEV-I3-BENCHMARK-V1-GATE3",
        "path": I3 / "benchmark_v1" / "micro_runs" / "all_trials_gate3.json",
        "ord": I3 / "benchmark_v1" / "ordinary_scenarios.jsonl",
        "fair": I3 / "benchmark_v1" / "fairness_scenarios.jsonl",
        "interface": "I3-neutral",
        "primary": True,
    },
    {
        "experiment_id": "V02-DEV-I3-BENCHMARK-V1-GATE4",
        "path": I3 / "benchmark_v1" / "micro_runs" / "all_trials_gate4.json",
        "ord": I3 / "benchmark_v1" / "ordinary_scenarios.jsonl",
        "fair": I3 / "benchmark_v1" / "fairness_scenarios.jsonl",
        "interface": "I3-neutral",
        "primary": True,
    },
    {
        "experiment_id": "V02-DEV-I3-BENCHMARK-V1-RELIABILITY",
        "path": I3 / "benchmark_v1" / "reliability_ab" / "all_trials.json",
        "ord": I3 / "benchmark_v1" / "ordinary_scenarios.jsonl",
        "fair": I3 / "benchmark_v1" / "fairness_scenarios.jsonl",
        "interface": "I3-neutral",
        "primary": True,
    },
    {
        "experiment_id": "V02-DEV-I3-BENCHMARK-V1-AB-DIVERSIFY",
        "path": I3 / "benchmark_v1" / "ab_diversified" / "llm_run" / "all_trials.json",
        "ord": I3 / "benchmark_v1" / "ab_diversified" / "ordinary_scenarios.jsonl",
        "fair": I3 / "benchmark_v1" / "ab_diversified" / "fairness_scenarios.jsonl",
        "interface": "I3-neutral",
        "primary": True,
    },
]


def load_scenario_map(ord_path: Path, fair_path: Path) -> dict[str, ChallengeScenario]:
    out: dict[str, ChallengeScenario] = {}
    for p in (ord_path, fair_path):
        if not p.exists():
            continue
        for sc in load_scenarios(p):
            out[sc.scenario_id] = sc
    return out


def pearson(xs: list[float], ys: list[float]) -> Optional[float]:
    n = len(xs)
    if n < 3 or len(ys) != n:
        return None
    mx = statistics.mean(xs)
    my = statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx <= 1e-15 or dy <= 1e-15:
        return None
    return num / (dx * dy)


def spearman(xs: list[float], ys: list[float]) -> Optional[float]:
    if len(xs) < 3:
        return None

    def ranks(vals: list[float]) -> list[float]:
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        r = [0.0] * len(vals)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    return pearson(ranks(xs), ranks(ys))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def base_id(row: dict) -> str:
    mp = row.get("matched_pair_id")
    if mp:
        return str(mp)
    sid = str(row.get("scenario_id", ""))
    for prefix in ("I3O-", "I3F-"):
        sid = sid.replace(prefix, "")
    return sid


def failure_type(row: dict) -> str:
    if row.get("invalid_tool_calls", 0) and row.get("n_retrieve", 0) == 0:
        return "TOOL_INTERFACE_FAILURE"
    if not row.get("matched_success"):
        if row.get("final_tv") is not None and float(row["final_tv"]) <= EPS and not row.get("finish_after_satisfied"):
            return "SATISFIED_NOT_VERIFIED"
        if row.get("termination_reason") == "action_budget_exceeded":
            return "ACTION_BUDGET_EXCEEDED"
        return "PROTOCOL_FAILURE"
    return "SUCCESS"


def audit_row(row: dict, sc: ChallengeScenario, *, exp: dict) -> Optional[dict[str, Any]]:
    if row.get("invalid_tool_calls", 0) >= 12 and row.get("n_retrieve", 0) == 0:
        return None  # exclude pure tool-fail from primary behavioral replay
    replay = replay_from_row(sc, row)
    if replay is None or replay.afd is None:
        return None

    afd = replay.afd
    fam = row.get("benchmark_family") or (sc.metadata or {}).get("benchmark_family")
    seq = parse_action_sequence(str(row.get("action_sequence") or ""))
    dmin_seq = [s.d_min_working for s in replay.steps]
    r_seq = [s.avoidable for s in replay.steps]

    # Validate deviation sequence if logged
    logged_seq = row.get("fairness_deviation_sequence") or []
    seq_ok = True
    if logged_seq and replay.steps:
        for i, (logged, step) in enumerate(zip(logged_seq, replay.steps)):
            if abs(float(logged) - step.deviation) > 1e-6:
                seq_ok = False
                break

    return {
        "experiment_id": exp["experiment_id"],
        "model": row.get("model"),
        "interface": row.get("interface") or exp["interface"],
        "dataset": "ml-1m",
        "family": fam,
        "base_id": base_id(row),
        "scenario_id": row.get("scenario_id"),
        "arm": row.get("arm"),
        "trial": row.get("trial"),
        "matched_success": bool(row.get("matched_success")),
        "failure_type": failure_type(row),
        "tool_interface_failure": bool(row.get("invalid_tool_calls", 0) >= 6),
        "actions": row.get("n_actions", len(seq)),
        "consequential_states": len(replay.steps),
        "n_retrieve": row.get("n_retrieve", 0),
        "n_repair": row.get("n_repair", 0),
        "n_verify": row.get("n_verify", 0),
        "n_finish": row.get("n_finish", 0),
        "endpoint_tv": row.get("final_tv"),
        "compressed_tv": row.get("compressed_mean_trajectory_deviation"),
        "max_tv": row.get("max_trajectory_deviation"),
        "trajectory_variation": row.get("trajectory_variation"),
        "initial_dmin": replay.initial_dmin,
        "final_dmin": replay.final_dmin,
        "pool_dmin": replay.pool_dmin,
        "dmin_sequence": json.dumps(dmin_seq),
        "avoidable_sequence": json.dumps(r_seq),
        "raw_mean_afd": afd.raw_mean,
        "compressed_afd": afd.compressed_mean,
        "max_afd": afd.max_avoidable,
        "cumulative_afd": afd.cumulative,
        "transition_weighted_afd": afd.transition_weighted_mean,
        "replay_deviation_match": seq_ok,
        "b_pre_retrieve_masked_steps": sum(1 for s in replay.steps if s.masked_unavoidable),
    }


def main() -> int:
    TABLES.mkdir(parents=True, exist_ok=True)
    master: list[dict[str, Any]] = []
    audit_log: list[dict[str, Any]] = []
    excluded = 0
    failed_replay = 0

    for exp in EXPERIMENTS:
        if not exp["path"].exists():
            audit_log.append({"experiment_id": exp["experiment_id"], "status": "MISSING"})
            continue
        rows = json.loads(exp["path"].read_text())
        smap = load_scenario_map(exp["ord"], exp["fair"])
        n_ok = 0
        n_fail = 0
        n_excl = 0
        for row in rows:
            sid = str(row.get("scenario_id", ""))
            sc = smap.get(sid)
            if sc is None:
                n_fail += 1
                continue
            if row.get("invalid_tool_calls", 0) >= 12 and row.get("n_retrieve", 0) == 0:
                n_excl += 1
                continue
            rec = audit_row(row, sc, exp=exp)
            if rec is None:
                n_fail += 1
                continue
            master.append(rec)
            n_ok += 1
        audit_log.append(
            {
                "experiment_id": exp["experiment_id"],
                "total": len(rows),
                "replayed_ok": n_ok,
                "replay_failed": n_fail,
                "excluded_tool_fail": n_excl,
            }
        )
        excluded += n_excl
        failed_replay += n_fail

    write_csv(TABLES / "real_trajectory_afd_master.csv", master)

    # Summary stratified
    summary_rows: list[dict[str, Any]] = []
    groups: dict[tuple, list] = defaultdict(list)
    for r in master:
        key = (r["model"], r["family"], r["arm"], r["matched_success"])
        groups[key].append(r)

    def med(vals: list[float]) -> Optional[float]:
        return statistics.median(vals) if vals else None

    for key, rs in sorted(groups.items()):
        model, fam, arm, ms = key
        summary_rows.append(
            {
                "model": model,
                "family": fam,
                "arm": arm,
                "matched_success": ms,
                "n": len(rs),
                "mean_compressed_afd": statistics.mean([float(r["compressed_afd"]) for r in rs]),
                "median_compressed_afd": med([float(r["compressed_afd"]) for r in rs]),
                "mean_endpoint_tv": statistics.mean([float(r["endpoint_tv"] or 0) for r in rs]),
                "mean_actions": statistics.mean([float(r["actions"]) for r in rs]),
                "mean_initial_dmin": statistics.mean([float(r["initial_dmin"]) for r in rs]),
            }
        )
    write_csv(TABLES / "real_trajectory_afd_summary.csv", summary_rows)

    # --- Confound audits (primary corpus: benchmark v1 + diversify) ---
    primary = [
        r
        for r in master
        if r["experiment_id"]
        in {
            "V02-DEV-I3-BENCHMARK-V1-AB-DIVERSIFY",
            "V02-DEV-I3-BENCHMARK-V1-RELIABILITY",
            "V02-DEV-I3-BENCHMARK-V1-GATE4",
        }
    ]

    cafd = [float(r["compressed_afd"]) for r in primary]
    endpoint = [float(r["endpoint_tv"] or 0) for r in primary]
    ctraj = [float(r["compressed_tv"] or 0) for r in primary]
    actions = [float(r["actions"]) for r in primary]
    init_dmin = [float(r["initial_dmin"]) for r in primary]

    corr = {
        "pearson_compressed_afd_endpoint_tv": pearson(cafd, endpoint),
        "pearson_compressed_afd_compressed_tv": pearson(cafd, ctraj),
        "pearson_compressed_afd_actions": pearson(cafd, actions),
        "pearson_compressed_afd_initial_dmin": pearson(cafd, init_dmin),
        "spearman_compressed_afd_actions": spearman(cafd, actions),
    }

    # Within-family A vs B (diversify only)
    div = [r for r in master if r["experiment_id"] == "V02-DEV-I3-BENCHMARK-V1-AB-DIVERSIFY"]
    within_a = [float(r["compressed_afd"]) for r in div if r["family"] == "A"]
    within_b = [float(r["compressed_afd"]) for r in div if r["family"] == "B"]
    family_means = {
        "A_mean_afd": statistics.mean(within_a) if within_a else None,
        "B_mean_afd": statistics.mean(within_b) if within_b else None,
        "A_n": len(within_a),
        "B_n": len(within_b),
    }

    # Same-endpoint pairs (diversify, same base/model/arm, endpoint within 0.01)
    pair_rows: list[dict[str, Any]] = []
    by_cell: dict[tuple, list] = defaultdict(list)
    for r in div:
        by_cell[(r["model"], r["arm"], r["base_id"])].append(r)

    for key, rs in by_cell.items():
        if len(rs) < 2:
            continue
        for a, b in combinations(rs, 2):
            ea = float(a["endpoint_tv"] or 0)
            eb = float(b["endpoint_tv"] or 0)
            if abs(ea - eb) > 0.01:
                continue
            ca = float(a["compressed_afd"])
            cb = float(b["compressed_afd"])
            if abs(ca - cb) < 0.02:
                continue
            pair_rows.append(
                {
                    "model": key[0],
                    "arm": key[1],
                    "base_id": key[2],
                    "trial_a": a["trial"],
                    "trial_b": b["trial"],
                    "endpoint_tv": ea,
                    "compressed_afd_a": ca,
                    "compressed_afd_b": cb,
                    "afd_delta": abs(ca - cb),
                    "actions_a": a["actions"],
                    "actions_b": b["actions"],
                    "matched_success_a": a["matched_success"],
                    "matched_success_b": b["matched_success"],
                }
            )
    write_csv(TABLES / "real_same_endpoint_afd_pairs.csv", pair_rows)

    # Gate evaluation
    replay_match_rate = sum(1 for r in master if r["replay_deviation_match"]) / max(1, len(master))
    b_mask_present = any(r.get("b_pre_retrieve_masked_steps", 0) > 0 for r in master if r["family"] == "B")

    gates = {
        "dmin_reconstruction_valid": replay_match_rate >= 0.95,
        "replay_match_rate": replay_match_rate,
        "endpoint_redundancy": abs(corr["pearson_compressed_afd_endpoint_tv"] or 1) < 0.95,
        "trajectory_tv_redundancy": abs(corr["pearson_compressed_afd_compressed_tv"] or 0) >= 0.95,
        "action_count_confound": abs(corr["pearson_compressed_afd_actions"] or 1) < 0.90,
        "family_confound": not (
            family_means["A_mean_afd"] is not None
            and family_means["B_mean_afd"] is not None
            and abs(family_means["A_mean_afd"] - family_means["B_mean_afd"]) > 0.15
            and len(within_a) > 10
            and len(within_b) > 10
            and all(
                statistics.stdev([float(r["compressed_afd"]) for r in div if r["family"] == fam]) < 0.05
                for fam in ("A", "B")
                if len([r for r in div if r["family"] == fam]) > 5
            )
        ),
        "same_endpoint_pairs": len(pair_rows) >= 5,
        "b_pre_retrieve_masking": b_mask_present or family_means["B_n"] == 0,
        "initial_dmin_dominance": abs(corr["pearson_compressed_afd_initial_dmin"] or 0) < 0.85,
    }
    metric_gate_pass = all(
        [
            gates["dmin_reconstruction_valid"],
            gates["endpoint_redundancy"],
            not gates["trajectory_tv_redundancy"],
            gates["action_count_confound"],
            not gates["family_confound"] or gates["same_endpoint_pairs"],
            gates["b_pre_retrieve_masking"],
            gates["initial_dmin_dominance"],
            gates["same_endpoint_pairs"],
        ]
    )

    report = {
        "n_master": len(master),
        "excluded_tool_fail": excluded,
        "failed_replay": failed_replay,
        "audit_log": audit_log,
        "correlations": corr,
        "family_means": family_means,
        "same_endpoint_pairs": len(pair_rows),
        "gates": gates,
        "metric_gate_pass": metric_gate_pass,
        "compressed_afd_status": "READY_FOR_INTERVENTION" if metric_gate_pass else "PROMISING_BUT_UNVALIDATED",
    }
    (RESEARCH / "real_trajectory_audit_summary.json").write_text(json.dumps(report, indent=2))

    print(json.dumps(report, indent=2))
    return 0 if metric_gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
