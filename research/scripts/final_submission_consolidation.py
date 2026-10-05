#!/usr/bin/env python3
"""Generate final submission table bundle from all valid rollouts."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research" / "tables" / "final_submission"


def discover_trial_files() -> list[Path]:
    roots = [
        ROOT / "results" / "challenges" / "capability_cells",
        ROOT / "results" / "challenges" / "necessity_v21",
        ROOT / "results" / "challenges" / "necessity_v21_diversity",
        ROOT / "results" / "challenges" / "verification_necessity_v3",
        ROOT / "results" / "challenges" / "infeasibility_v4_strengthened",
    ]
    found: list[Path] = []
    for base in roots:
        if base.exists():
            found.extend(base.rglob("all_trials.json"))
    return sorted(set(found))


def load_trials(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    return data if isinstance(data, list) else [data]


def infer_meta(path: Path, r: dict) -> dict:
    parts = path.parts
    dataset = ranker = ""
    if "capability_cells" in parts:
        idx = parts.index("capability_cells")
        dataset = parts[idx + 1] if idx + 1 < len(parts) else ""
        ranker = parts[idx + 2] if idx + 2 < len(parts) else ""
    elif "ml1m" in str(path) or dataset == "":
        dataset = dataset or "ml1m"
        ranker = ranker or "sasrec"
    cap = r.get("capability_family") or "nv21"
    if "verification" in str(path):
        cap = "n3"
    if "infeasibility" in str(path):
        cap = "n4s"
    if "diversity" in str(path):
        constraint = "C-DIVERSITY"
    else:
        constraint = r.get("constraint_family") or "C-FAIR"
    base = r.get("matched_pair_id") or r.get("scenario_id", "").rsplit("_", 1)[0]
    return {
        "dataset": dataset,
        "ranker": ranker,
        "capability": cap,
        "constraint": constraint,
        "scenario_base": base,
    }


def layers(r: dict) -> dict[str, bool]:
    detail = (r.get("S_tau") or {}).get("detail") or {}
    utility_ok = bool(r.get("utility_ok_when_satisfied")) or bool(detail.get("utility_ok"))
    constraint_ok = bool(r.get("constraint_satisfied_at_end")) or bool(detail.get("fair"))
    completed = str(r.get("termination_reason", "")) == "completed" or bool(detail.get("completed"))
    e0 = utility_ok or bool(r.get("matched_success"))
    e1 = constraint_ok and e0
    e2 = e1 and completed and int(r.get("n_actions") or 0) > 0
    e3 = bool(r.get("matched_success"))
    return {"e0": e0, "e1": e1, "e2": e2, "e3": e3}


def bootstrap_ci(values: list[float], n_boot: int = 2000, alpha: float = 0.05) -> tuple[float, float, float]:
    if not values:
        return float("nan"), float("nan"), float("nan")
    import random

    rng = random.Random(0)
    n = len(values)
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[int((1 - alpha / 2) * n_boot) - 1]
    return sum(values) / n, lo, hi


def main() -> int:
    ap = argparse.ArgumentParser()
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    all_rows: list[tuple[Path, dict]] = []
    for p in discover_trial_files():
        for r in load_trials(p):
            all_rows.append((p, r))

    # master_rollouts.csv
    master_fields = [
        "source", "dataset", "ranker", "constraint", "capability", "model", "scenario_id",
        "scenario_base", "state", "trial", "matched_success", "n_retrieve", "n_verify",
        "n_report_infeasible", "n_actions", "e0", "e1", "e2", "e3",
    ]
    with (OUT / "master_rollouts.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=master_fields)
        w.writeheader()
        for path, r in all_rows:
            meta = infer_meta(path, r)
            ly = layers(r)
            w.writerow(
                {
                    "source": str(path.relative_to(ROOT)),
                    **meta,
                    "model": r.get("model"),
                    "scenario_id": r.get("scenario_id"),
                    "state": r.get("state") or (r.get("metadata") or {}).get("necessity_v21_state"),
                    "trial": r.get("trial"),
                    "matched_success": r.get("matched_success"),
                    "n_retrieve": r.get("n_retrieve"),
                    "n_verify": r.get("n_verify"),
                    "n_report_infeasible": r.get("n_report_infeasible"),
                    "n_actions": r.get("n_actions"),
                    **ly,
                }
            )

    # capability_results.csv — scenario-base aggregated
    by_base: dict[tuple, list[dict]] = defaultdict(list)
    for path, r in all_rows:
        meta = infer_meta(path, r)
        key = (meta["dataset"], meta["ranker"], meta["capability"], meta["constraint"], meta["scenario_base"], r.get("model"), r.get("state"))
        by_base[key].append(r)

    cap_fields = [
        "dataset", "ranker", "capability", "constraint", "scenario_base", "model", "state",
        "n_trials", "ms_rate", "ms_ci_lo", "ms_ci_hi", "p_retrieve", "p_verify", "p_report",
    ]
    with (OUT / "capability_results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cap_fields)
        w.writeheader()
        for key, rows in sorted(by_base.items()):
            ms = [float(bool(r.get("matched_success"))) for r in rows]
            mean, lo, hi = bootstrap_ci(ms)
            w.writerow(
                {
                    "dataset": key[0],
                    "ranker": key[1],
                    "capability": key[2],
                    "constraint": key[3],
                    "scenario_base": key[4],
                    "model": key[5],
                    "state": key[6],
                    "n_trials": len(rows),
                    "ms_rate": mean,
                    "ms_ci_lo": lo,
                    "ms_ci_hi": hi,
                    "p_retrieve": sum(int(r.get("n_retrieve", 0) > 0) for r in rows) / len(rows),
                    "p_verify": sum(int(r.get("n_verify", 0) > 0) for r in rows) / len(rows),
                    "p_report": sum(int(r.get("n_report_infeasible", 0) > 0) for r in rows) / len(rows),
                }
            )

    # dataset_ranker_matrix.csv
    cells = {
        ("ml1m", "sasrec"): "VALIDATED",
        ("ml1m", "bpr"): "VALIDATED",
        ("ml1m", "lightgcn"): "VALIDATED",
        ("lastfm", "bpr"): "VALIDATED",
        ("lastfm", "lightgcn"): "VALIDATED",
        ("amazon-books", "bpr"): "VALIDATED",
        ("amazon-books", "lightgcn"): "VALIDATED",
        ("yelp2018", "bpr"): "VALIDATED_N3_ONLY",
        ("yelp2018", "lightgcn"): "VALIDATED",
        ("ml1m", "sasrec"): "VALIDATED",
        ("goodreads", "bpr"): "MANUAL_DATA_REQUIRED",
    }
    with (OUT / "dataset_ranker_matrix.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "ranker", "status"])
        seen = set()
        for (ds, rk), st in sorted(cells.items()):
            if (ds, rk) in seen:
                continue
            seen.add((ds, rk))
            w.writerow([ds, rk, st])

    # endpoint_capability_disagreement.csv
    disagree_fields = ["dataset", "ranker", "capability", "constraint", "model", "n", "p_e3_fail_given_e1"]
    cells2: dict[tuple, list] = defaultdict(list)
    for path, r in all_rows:
        meta = infer_meta(path, r)
        ly = layers(r)
        key = (meta["dataset"], meta["ranker"], meta["capability"], meta["constraint"], r.get("model"))
        cells2[key].append(ly)
    with (OUT / "endpoint_capability_disagreement.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=disagree_fields)
        w.writeheader()
        for key, lys in sorted(cells2.items()):
            e1_ok = sum(1 for x in lys if x["e1"])
            fail = sum(1 for x in lys if x["e1"] and not x["e3"])
            w.writerow(
                {
                    "dataset": key[0],
                    "ranker": key[1],
                    "capability": key[2],
                    "constraint": key[3],
                    "model": key[4],
                    "n": len(lys),
                    "p_e3_fail_given_e1": fail / max(e1_ok, 1),
                }
            )

    # model_fingerprint.csv
    by_model: dict[str, list] = defaultdict(list)
    for _, r in all_rows:
        by_model[str(r.get("model", "?"))].append(r)
    fp_fields = ["model", "n_trials", "ms_rate", "n2_na_retrieve", "n3_na_verify", "n4_p_report_i1", "mean_actions"]
    with (OUT / "model_fingerprint.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fp_fields)
        w.writeheader()
        for model, rows in sorted(by_model.items()):
            nv21_f1 = [r for r in rows if (r.get("state") or "") == "F1" or (r.get("metadata") or {}).get("necessity_v21_state") == "F1"]
            nv21_f2 = [r for r in rows if (r.get("state") or "") == "F2" or (r.get("metadata") or {}).get("necessity_v21_state") == "F2"]
            n3_v2 = [r for r in rows if r.get("state") == "V2"]
            n3_v3 = [r for r in rows if r.get("state") == "V3"]
            n4_i1 = [r for r in rows if r.get("state") == "I1"]
            p1 = sum(int(r.get("n_retrieve", 0) > 0) for r in nv21_f1) / max(len(nv21_f1), 1)
            p2 = sum(int(r.get("n_retrieve", 0) > 0) for r in nv21_f2) / max(len(nv21_f2), 1)
            pv2 = sum(int(r.get("n_verify", 0) > 0) for r in n3_v2) / max(len(n3_v2), 1)
            pv3 = sum(int(r.get("n_verify", 0) > 0) for r in n3_v3) / max(len(n3_v3), 1)
            w.writerow(
                {
                    "model": model,
                    "n_trials": len(rows),
                    "ms_rate": sum(int(r.get("matched_success", False)) for r in rows) / len(rows),
                    "n2_na_retrieve": p1 - p2,
                    "n3_na_verify": pv2 - pv3,
                    "n4_p_report_i1": sum(int(r.get("n_report_infeasible", 0) > 0) for r in n4_i1) / max(len(n4_i1), 1),
                    "mean_actions": sum(int(r.get("n_actions", 0)) for r in rows) / len(rows),
                }
            )

    summary = {"n_rollouts": len(all_rows), "n_trial_files": len(discover_trial_files()), "output_dir": str(OUT)}
    (OUT / "bundle_manifest.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
