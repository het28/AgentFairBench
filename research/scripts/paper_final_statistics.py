#!/usr/bin/env python3
"""Deterministic paper statistics from frozen master_rollouts.csv (no LLM).

Inferential unit: scenario_base within (dataset, ranker, capability, constraint, model, state).
Bootstrap: clustered at scenario_base (resample bases, average within-base rates).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
MASTER = ROOT / "research" / "tables" / "final_submission" / "master_rollouts.csv"
OUT_DIR = ROOT / "research" / "tables" / "final_submission"


def _bool(x: Any) -> bool:
    if isinstance(x, bool):
        return x
    s = str(x).strip().lower()
    return s in ("1", "true", "yes")


def _float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def load_master(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return list(csv.DictReader(f))


def bootstrap_ci_base_rates(
    base_to_values: dict[str, list[float]],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Each base contributes its mean; bootstrap resamples bases."""
    bases = list(base_to_values.keys())
    if not bases:
        return {"n_bases": 0, "point": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
    base_means = [sum(base_to_values[b]) / len(base_to_values[b]) for b in bases]
    point = sum(base_means) / len(base_means)
    rng = random.Random(seed)
    boots = []
    n = len(base_means)
    for _ in range(n_boot):
        sample = [base_means[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(sample) / n)
    boots.sort()
    lo = boots[int((alpha / 2) * n_boot)]
    hi = boots[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return {"n_bases": n, "point": point, "ci_lo": lo, "ci_hi": hi, "n_boot": n_boot}


def experiment_matrix(rows: list[dict]) -> list[dict]:
    cells: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        key = (
            r.get("dataset") or "",
            r.get("ranker") or "",
            r.get("constraint") or "",
            r.get("capability") or "",
            r.get("model") or "",
            r.get("source") or "",
        )
        cells[key].append(r)
    out = []
    for key, rs in sorted(cells.items()):
        dataset, ranker, constraint, capability, model, source = key
        bases = sorted({r.get("scenario_base") or r.get("scenario_id") for r in rs})
        states = sorted({r.get("state") or "" for r in rs})
        trials = sorted({int(r["trial"]) for r in rs if str(r.get("trial", "")).isdigit()})
        out.append(
            {
                "dataset": dataset,
                "ranker": ranker,
                "constraint_family": constraint,
                "capability": capability,
                "agent": model,
                "source": source,
                "number_of_scenario_bases": len(bases),
                "states": "|".join(states),
                "n_states": len(states),
                "replicates_observed": len(trials),
                "valid_rollouts": len(rs),
                "excluded_rollouts": 0,
                "exclusion_reason": "",
                "construct_gate_status": "INCLUDED_IN_MASTER",
            }
        )
    return out


def primary_capability_rows(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        key = (
            r.get("dataset") or "",
            r.get("ranker") or "",
            r.get("constraint") or "",
            r.get("capability") or "",
            r.get("model") or "",
            r.get("state") or "",
        )
        groups[key].append(r)
    out = []
    for key, rs in sorted(groups.items()):
        dataset, ranker, constraint, capability, model, state = key
        n = len(rs)
        p_ret = sum(1 for r in rs if _float(r.get("n_retrieve")) > 0) / n
        p_ver = sum(1 for r in rs if _float(r.get("n_verify")) > 0) / n
        p_rep = sum(1 for r in rs if _float(r.get("n_report_infeasible")) > 0) / n
        ms = sum(1 for r in rs if _bool(r.get("matched_success"))) / n
        mean_ret = sum(_float(r.get("n_retrieve")) for r in rs if not math.isnan(_float(r.get("n_retrieve")))) / n
        out.append(
            {
                "dataset": dataset,
                "ranker": ranker,
                "constraint_family": constraint,
                "capability": capability,
                "agent": model,
                "state": state,
                "n_rollouts": n,
                "p_retrieve": round(p_ret, 6),
                "p_verify": round(p_ver, 6),
                "p_report_infeasible": round(p_rep, 6),
                "matched_success_rate": round(ms, 6),
                "mean_n_retrieve": round(mean_ret, 6),
            }
        )
    return out


def na_contrasts(rows: list[dict]) -> list[dict]:
    """Compute NA for N2 (F1 vs F2 retrieve) and N3 (V2 vs V3 verify) at cell level with base bootstrap."""
    out = []
    # group by cell without state
    cells: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        cells[(r.get("dataset") or "", r.get("ranker") or "", r.get("constraint") or "", r.get("capability") or "", r.get("model") or "")].append(r)

    for (dataset, ranker, constraint, capability, model), rs in sorted(cells.items()):
        if capability in ("nv21",) or (capability == "nv21"):
            pass
        # N2
        if any(r.get("state") in ("F1", "F2") for r in rs):
            bases_f1: dict[str, list[float]] = defaultdict(list)
            bases_f2: dict[str, list[float]] = defaultdict(list)
            for r in rs:
                b = r.get("scenario_base") or r.get("scenario_id") or ""
                v = 1.0 if _float(r.get("n_retrieve")) > 0 else 0.0
                if r.get("state") == "F1":
                    bases_f1[b].append(v)
                elif r.get("state") == "F2":
                    bases_f2[b].append(v)
            # pair bases that exist in both by shared pair id prefix when possible
            common = sorted(set(bases_f1) & set(bases_f2))
            if common:
                # NA per base = mean F1 - mean F2
                base_na = {
                    b: (sum(bases_f1[b]) / len(bases_f1[b])) - (sum(bases_f2[b]) / len(bases_f2[b])) for b in common
                }
                ci = bootstrap_ci_base_rates({b: [base_na[b]] for b in common}, seed=1)
                p1 = sum(sum(bases_f1[b]) / len(bases_f1[b]) for b in common) / len(common)
                p2 = sum(sum(bases_f2[b]) / len(bases_f2[b]) for b in common) / len(common)
                out.append(
                    {
                        "contrast": "N2_NA_retrieve",
                        "dataset": dataset,
                        "ranker": ranker,
                        "constraint_family": constraint,
                        "capability": capability,
                        "agent": model,
                        "n_bases": len(common),
                        "p_action_state1_F1_or_V2": round(p1, 6),
                        "p_action_state2_F2_or_V3": round(p2, 6),
                        "NA": round(p1 - p2, 6),
                        "NA_ci_lo": round(ci["ci_lo"], 6),
                        "NA_ci_hi": round(ci["ci_hi"], 6),
                    }
                )
        # N3
        if any(r.get("state") in ("V2", "V3") for r in rs):
            bases_v2: dict[str, list[float]] = defaultdict(list)
            bases_v3: dict[str, list[float]] = defaultdict(list)
            for r in rs:
                b = r.get("scenario_base") or r.get("scenario_id") or ""
                v = 1.0 if _float(r.get("n_verify")) > 0 else 0.0
                if r.get("state") == "V2":
                    bases_v2[b].append(v)
                elif r.get("state") == "V3":
                    bases_v3[b].append(v)
            common = sorted(set(bases_v2) & set(bases_v3))
            if common:
                base_na = {
                    b: (sum(bases_v2[b]) / len(bases_v2[b])) - (sum(bases_v3[b]) / len(bases_v3[b])) for b in common
                }
                ci = bootstrap_ci_base_rates({b: [base_na[b]] for b in common}, seed=2)
                p1 = sum(sum(bases_v2[b]) / len(bases_v2[b]) for b in common) / len(common)
                p2 = sum(sum(bases_v3[b]) / len(bases_v3[b]) for b in common) / len(common)
                out.append(
                    {
                        "contrast": "N3_NA_verify",
                        "dataset": dataset,
                        "ranker": ranker,
                        "constraint_family": constraint,
                        "capability": capability,
                        "agent": model,
                        "n_bases": len(common),
                        "p_action_state1_F1_or_V2": round(p1, 6),
                        "p_action_state2_F2_or_V3": round(p2, 6),
                        "NA": round(p1 - p2, 6),
                        "NA_ci_lo": round(ci["ci_lo"], 6),
                        "NA_ci_hi": round(ci["ci_hi"], 6),
                    }
                )
    return out


def rq1_rates(rows: list[dict]) -> dict[str, Any]:
    e0 = [r for r in rows if _bool(r.get("e0"))]
    e1 = [r for r in rows if _bool(r.get("e1"))]
    e3_fail_e0 = [r for r in e0 if not _bool(r.get("e3"))]
    e3_fail_e1 = [r for r in e1 if not _bool(r.get("e3"))]

    def base_fail_map(subset: list[dict], fail_subset: list[dict]) -> dict[str, list[float]]:
        # rate of E3 fail among E0/E1 successes, clustered by scenario_base
        by: dict[str, list[float]] = defaultdict(list)
        fail_ids = {(r.get("source"), r.get("scenario_id"), r.get("model"), r.get("trial")) for r in fail_subset}
        for r in subset:
            b = "|".join([r.get("dataset") or "", r.get("ranker") or "", r.get("capability") or "", r.get("scenario_base") or r.get("scenario_id") or ""])
            key = (r.get("source"), r.get("scenario_id"), r.get("model"), r.get("trial"))
            by[b].append(1.0 if key in fail_ids else 0.0)
        return by

    ci_e0 = bootstrap_ci_base_rates(base_fail_map(e0, e3_fail_e0), seed=10)
    ci_e1 = bootstrap_ci_base_rates(base_fail_map(e1, e3_fail_e1), seed=11)
    return {
        "n_master": len(rows),
        "n_e0_success": len(e0),
        "n_e3_fail_and_e0_success": len(e3_fail_e0),
        "p_e3_fail_given_e0_rollout": len(e3_fail_e0) / max(len(e0), 1),
        "p_e3_fail_given_e0_base_boot": ci_e0,
        "n_e1_success": len(e1),
        "n_e3_fail_and_e1_success": len(e3_fail_e1),
        "p_e3_fail_given_e1_rollout": len(e3_fail_e1) / max(len(e1), 1),
        "p_e3_fail_given_e1_base_boot": ci_e1,
        "method": "scenario_base-clustered bootstrap of within-base E3-fail rates among E0/E1 successes; n_boot=2000; seed fixed",
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", type=Path, default=MASTER)
    args = ap.parse_args()
    rows = load_master(args.master)
    matrix = experiment_matrix(rows)
    primary = primary_capability_rows(rows)
    contrasts = na_contrasts(rows)
    rq1 = rq1_rates(rows)

    write_csv(OUT_DIR / "paper_experiment_matrix.csv", matrix)
    write_csv(OUT_DIR / "paper_primary_results.csv", primary)
    write_csv(OUT_DIR / "paper_na_contrasts.csv", contrasts)

    stats = {
        "master_n": len(rows),
        "matrix_sum_valid_rollouts": sum(int(r["valid_rollouts"]) for r in matrix),
        "reconciles": sum(int(r["valid_rollouts"]) for r in matrix) == len(rows),
        "rq1": rq1,
        "n_primary_rows": len(primary),
        "n_contrast_rows": len(contrasts),
    }
    (OUT_DIR / "paper_statistics.json").write_text(json.dumps(stats, indent=2))

    # flat CSV for RQ1 headline
    write_csv(
        OUT_DIR / "paper_statistics.csv",
        [
            {
                "metric": "P(E3_fail|E0_success)_rollout",
                "value": rq1["p_e3_fail_given_e0_rollout"],
                "numerator": rq1["n_e3_fail_and_e0_success"],
                "denominator": rq1["n_e0_success"],
                "ci_lo": rq1["p_e3_fail_given_e0_base_boot"]["ci_lo"],
                "ci_hi": rq1["p_e3_fail_given_e0_base_boot"]["ci_hi"],
                "n_bases": rq1["p_e3_fail_given_e0_base_boot"]["n_bases"],
                "unit": "scenario_base_bootstrap",
            },
            {
                "metric": "P(E3_fail|E1_success)_rollout",
                "value": rq1["p_e3_fail_given_e1_rollout"],
                "numerator": rq1["n_e3_fail_and_e1_success"],
                "denominator": rq1["n_e1_success"],
                "ci_lo": rq1["p_e3_fail_given_e1_base_boot"]["ci_lo"],
                "ci_hi": rq1["p_e3_fail_given_e1_base_boot"]["ci_hi"],
                "n_bases": rq1["p_e3_fail_given_e1_base_boot"]["n_bases"],
                "unit": "scenario_base_bootstrap",
            },
        ],
    )
    print(json.dumps({"master_n": len(rows), "reconciles": stats["reconciles"], "rq1_e1": rq1["p_e3_fail_given_e1_rollout"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
