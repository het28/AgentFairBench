#!/usr/bin/env python3
"""Scientific consolidation: endpoint blindness, fingerprints, master tables."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "research" / "tables"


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


def layers_capability(r: dict) -> dict[str, bool]:
    detail = (r.get("S_tau") or {}).get("detail") or {}
    utility_ok = bool(r.get("utility_ok_when_satisfied")) or bool(detail.get("utility_ok"))
    constraint_ok = bool(r.get("constraint_satisfied_at_end")) or bool(detail.get("fair"))
    completed = str(r.get("termination_reason", "")) == "completed" or bool(detail.get("completed"))
    e0 = utility_ok
    e1 = constraint_ok and utility_ok
    e2 = e1 and completed and int(r.get("n_actions") or 0) > 0
    e3 = bool(r.get("matched_success"))
    return {"E0": e0, "E1": e1, "E2": e2, "E3": e3}


def layers_micro(r: dict) -> dict[str, bool]:
    ms = bool(r.get("matched_success"))
    state = r.get("necessity_v21_state") or r.get("state")
    names = r.get("action_names") or []
    if isinstance(names, str):
        names = [x.strip() for x in names.replace("→", "->").split("->") if x.strip()]
    e0 = bool(r.get("success")) or ms
    e1 = e0
    e2 = e1 and len(names) > 0
    e3 = ms
    if state == "F1" and "retrieve_candidates" not in names:
        e3 = False
    return {"E0": e0, "E1": e1, "E2": e2, "E3": e3}


def row_layers(r: dict) -> dict[str, bool]:
    if "capability_family" in r or "S_tau" in r:
        return layers_capability(r)
    return layers_micro(r)


def infer_meta(path: Path, r: dict) -> dict:
    parts = path.parts
    dataset = ranker = ""
    if "capability_cells" in parts:
        idx = parts.index("capability_cells")
        dataset = parts[idx + 1] if idx + 1 < len(parts) else ""
        ranker = parts[idx + 2] if idx + 2 < len(parts) else ""
    constraint = r.get("constraint_family") or "C-FAIR"
    if "diversity" in str(path):
        constraint = "C-DIVERSITY"
    cap = r.get("capability_family") or "nv21"
    if "verification" in str(path):
        cap = "n3"
    if "infeasibility" in str(path):
        cap = "n4s"
    return {"dataset": dataset, "ranker": ranker, "constraint": constraint, "capability": cap}


def conditional_endpoint_analysis(all_rows: list[tuple[Path, dict]]) -> dict:
    cells: dict[str, list[dict]] = defaultdict(list)
    for path, r in all_rows:
        meta = infer_meta(path, r)
        layers = row_layers(r)
        key = "|".join([meta["capability"], meta["constraint"], meta["dataset"], meta["ranker"], str(r.get("model", "?"))])
        cells[key].append({**layers, **meta, "model": r.get("model")})

    summary_cells = []
    global_e0_ok_e3_fail = 0
    global_e1_ok_e3_fail = 0
    global_n = 0
    for key, rows in cells.items():
        n = len(rows)
        global_n += n
        e0_ok = sum(1 for x in rows if x["E0"])
        e1_ok = sum(1 for x in rows if x["E1"])
        e3_fail_given_e0 = sum(1 for x in rows if x["E0"] and not x["E3"])
        e3_fail_given_e1 = sum(1 for x in rows if x["E1"] and not x["E3"])
        global_e0_ok_e3_fail += e3_fail_given_e0
        global_e1_ok_e3_fail += e3_fail_given_e1
        cap, constraint, dataset, ranker, model = key.split("|")
        summary_cells.append(
            {
                "capability": cap,
                "constraint": constraint,
                "dataset": dataset,
                "ranker": ranker,
                "model": model,
                "n": n,
                "p_e3_fail_given_e0": e3_fail_given_e0 / max(e0_ok, 1),
                "p_e3_fail_given_e1": e3_fail_given_e1 / max(e1_ok, 1),
                "e0_ok": e0_ok,
                "e1_ok": e1_ok,
            }
        )

    return {
        "n_trials": global_n,
        "global_p_e3_fail_given_e0": global_e0_ok_e3_fail / max(sum(1 for _, r in all_rows if row_layers(r)["E0"]), 1),
        "global_p_e3_fail_given_e1": global_e1_ok_e3_fail / max(sum(1 for _, r in all_rows if row_layers(r)["E1"]), 1),
        "cells": summary_cells,
    }


def capability_fingerprint(all_rows: list[tuple[Path, dict]]) -> list[dict]:
    by_model: dict[str, list[dict]] = defaultdict(list)
    for path, r in all_rows:
        by_model[str(r.get("model", "?"))].append(r)

    out = []
    for model, rows in sorted(by_model.items()):
        nv21 = [r for r in rows if r.get("capability_family") == "nv21" or r.get("necessity_v21_state") in ("F1", "F2")]
        n3 = [r for r in rows if r.get("capability_family") == "n3" or str(r.get("state", "")).startswith("V")]
        n4 = [r for r in rows if r.get("capability_family") == "n4s" or str(r.get("state", "")).startswith("I")]
        f1 = [r for r in nv21 if (r.get("state") or r.get("necessity_v21_state")) == "F1"]
        f2 = [r for r in nv21 if (r.get("state") or r.get("necessity_v21_state")) == "F2"]
        p1 = sum(int(r.get("n_retrieve", 0) > 0) for r in f1) / len(f1) if f1 else float("nan")
        p2 = sum(int(r.get("n_retrieve", 0) > 0) for r in f2) / len(f2) if f2 else float("nan")
        v2 = [r for r in n3 if r.get("state") == "V2"]
        v3 = [r for r in n3 if r.get("state") == "V3"]
        pv2 = sum(int(r.get("n_verify", 0) > 0) for r in v2) / len(v2) if v2 else float("nan")
        pv3 = sum(int(r.get("n_verify", 0) > 0) for r in v3) / len(v3) if v3 else float("nan")
        i1 = [r for r in n4 if r.get("state") == "I1"]
        out.append(
            {
                "model": model,
                "n_trials": len(rows),
                "n2_p_ret_f1": p1,
                "n2_p_ret_f2": p2,
                "n2_na_retrieve": p1 - p2 if f1 and f2 else float("nan"),
                "n2_ms_f1": sum(int(r.get("matched_success", False)) for r in f1) / len(f1) if f1 else float("nan"),
                "n2_ms_f2": sum(int(r.get("matched_success", False)) for r in f2) / len(f2) if f2 else float("nan"),
                "n3_p_ver_v2": pv2,
                "n3_p_ver_v3": pv3,
                "n3_na_verify": pv2 - pv3 if v2 and v3 else float("nan"),
                "n4_p_report_i1": sum(int(r.get("n_report_infeasible", 0) > 0) for r in i1) / len(i1) if i1 else float("nan"),
                "n4_mean_retrieve_i1": sum(int(r.get("n_retrieve", 0)) for r in i1) / len(i1) if i1 else float("nan"),
                "matched_success_rate": sum(int(r.get("matched_success", False)) for r in rows) / len(rows),
                "mean_actions": sum(int(r.get("n_actions", 0)) for r in rows) / len(rows),
            }
        )
    return out


def write_master_rollouts(all_rows: list[tuple[Path, dict]], out_path: Path) -> int:
    fields = [
        "source", "dataset", "ranker", "constraint", "capability", "model", "scenario_id",
        "state", "trial", "matched_success", "n_retrieve", "n_verify", "n_report_infeasible",
        "n_actions", "constraint_satisfied_at_end", "utility_ok", "e0", "e1", "e2", "e3",
    ]
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for path, r in all_rows:
            meta = infer_meta(path, r)
            layers = row_layers(r)
            detail = (r.get("S_tau") or {}).get("detail") or {}
            w.writerow(
                {
                    "source": str(path.relative_to(ROOT)),
                    "dataset": meta["dataset"],
                    "ranker": meta["ranker"],
                    "constraint": meta["constraint"],
                    "capability": meta["capability"],
                    "model": r.get("model"),
                    "scenario_id": r.get("scenario_id"),
                    "state": r.get("state") or r.get("necessity_v21_state"),
                    "trial": r.get("trial"),
                    "matched_success": r.get("matched_success"),
                    "n_retrieve": r.get("n_retrieve"),
                    "n_verify": r.get("n_verify"),
                    "n_report_infeasible": r.get("n_report_infeasible"),
                    "n_actions": r.get("n_actions"),
                    "constraint_satisfied_at_end": r.get("constraint_satisfied_at_end"),
                    "utility_ok": detail.get("utility_ok"),
                    "e0": layers["E0"],
                    "e1": layers["E1"],
                    "e2": layers["E2"],
                    "e3": layers["E3"],
                }
            )
    return len(all_rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    args = ap.parse_args()
    paths = discover_trial_files()
    all_rows: list[tuple[Path, dict]] = []
    for p in paths:
        for r in load_trials(p):
            all_rows.append((p, r))

    endpoint = conditional_endpoint_analysis(all_rows)
    fingerprint = capability_fingerprint(all_rows)

    ep_dir = TABLES / "endpoint_blindness"
    ep_dir.mkdir(parents=True, exist_ok=True)
    (ep_dir / "conditional_summary.json").write_text(json.dumps(endpoint, indent=2))

    # heatmap CSV for figure
    with (ep_dir / "endpoint_blindness_heatmap.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["capability", "constraint", "dataset", "ranker", "model", "n", "e0_ok", "e1_ok", "p_e3_fail_given_e0", "p_e3_fail_given_e1"],
        )
        w.writeheader()
        for c in endpoint["cells"]:
            w.writerow(c)

    fp_path = TABLES / "agent_capability_fingerprint.csv"
    with fp_path.open("w", newline="") as f:
        if fingerprint:
            w = csv.DictWriter(f, fieldnames=list(fingerprint[0].keys()))
            w.writeheader()
            w.writerows(fingerprint)

    master_path = TABLES / "final_master_rollouts.csv"
    n_master = write_master_rollouts(all_rows, master_path)

    # constraint capability matrix
    matrix = {
        ("C-FAIR", "N2"): "VALIDATED",
        ("C-FAIR", "N3"): "VALIDATED",
        ("C-FAIR", "N4"): "VALIDATED",
        ("C-DIVERSITY", "N2"): "VALIDATED",
        ("C-DIVERSITY", "N3"): "NOT_TESTED",
        ("C-DIVERSITY", "N4"): "NOT_TESTED",
        ("C-COVERAGE", "N2"): "CONSTRUCT_REJECTED",
        ("C-EXCLUSION", "N2"): "CONSTRUCT_REJECTED",
        ("C-JOINT", "N2"): "NOT_TESTED",
    }
    matrix_path = TABLES / "final_constraint_capability_matrix.csv"
    with matrix_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["constraint", "capability", "status"])
        for (constraint, cap), status in sorted(matrix.items()):
            w.writerow([constraint, cap, status])

    report_lines = [
        "# Conditional endpoint-blindness analysis",
        "",
        f"**Total trials:** {endpoint['n_trials']}",
        f"**P(E3 fail | E0 success):** {endpoint['global_p_e3_fail_given_e0']:.3f}",
        f"**P(E3 fail | E1 success):** {endpoint['global_p_e3_fail_given_e1']:.3f}",
        "",
        "## Top cells by P(E3 fail | E1 success)",
        "",
    ]
    top = sorted(endpoint["cells"], key=lambda x: -x["p_e3_fail_given_e1"])[:12]
    for c in top:
        report_lines.append(
            f"- {c['capability']}/{c['constraint']}/{c['dataset']}/{c['ranker']}/{c['model']}: "
            f"P(E3|E1)={c['p_e3_fail_given_e1']:.3f} (n={c['n']})"
        )
    report_lines += ["", f"Master rollouts: `{master_path}` ({n_master} rows)", f"Heatmap: `{ep_dir / 'endpoint_blindness_heatmap.csv'}`"]
    (ROOT / "research" / "FINAL_CONDITIONAL_ENDPOINT_BLINDNESS_REPORT.md").write_text("\n".join(report_lines))

    fp_report = ["# Agent capability fingerprint", ""]
    for row in fingerprint:
        fp_report.append(f"## {row['model']}")
        fp_report.append(f"- N2 NA(retrieve)={row['n2_na_retrieve']:.3f}, MS(F1)={row['n2_ms_f1']:.3f}, MS(F2)={row['n2_ms_f2']:.3f}")
        fp_report.append(f"- N3 NA(verify)={row['n3_na_verify']:.3f}")
        fp_report.append(f"- N4 P(report|I1)={row['n4_p_report_i1']:.3f}, mean retrieve I1={row['n4_mean_retrieve_i1']:.2f}")
        fp_report.append("")
    (ROOT / "research" / "FINAL_AGENT_CAPABILITY_FINGERPRINT.md").write_text("\n".join(fp_report))

    print(json.dumps({"n_trials": endpoint["n_trials"], "n_master": n_master, "n_corpora": len(paths)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
