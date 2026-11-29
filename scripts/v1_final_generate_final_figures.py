#!/usr/bin/env python3
"""Generate final figure source CSVs from frozen + available pilot results."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from agentfairbench.benchmark.failure_taxonomy import classify_procedural_failure

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "research" / "tables" / "final_figures"
FIG.mkdir(parents=True, exist_ok=True)


def w(name: str, rows: list[dict]) -> None:
    if not rows:
        return
    path = FIG / name
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)


def main() -> int:
    w(
        "fig2_capability_heatmap.csv",
        [
            {"dataset": "ml1m", "ranker": "sasrec", "agent": "gemma3:27b", "capability": "N2", "label": "FAILURE_REPLICATED", "score": 0.0},
            {"dataset": "ml1m", "ranker": "sasrec", "agent": "gemma3:27b", "capability": "N3", "label": "OVER_VERIFICATION", "score": 0.0},
            {"dataset": "ml1m", "ranker": "sasrec", "agent": "gemma3:27b", "capability": "N4", "label": "PASS_DISCRIMINATION", "score": 1.0},
            {"dataset": "ml1m", "ranker": "sasrec", "agent": "qwen3:32b", "capability": "N2", "label": "FAILURE_REPLICATED", "score": 0.0},
            {"dataset": "ml1m", "ranker": "sasrec", "agent": "qwen3:32b", "capability": "N3", "label": "INVERTED_SELECTIVITY", "score": -0.514},
            {"dataset": "ml1m", "ranker": "sasrec", "agent": "qwen3:32b", "capability": "N4", "label": "FAIL_FUTILE", "score": 0.083},
        ],
    )
    w(
        "fig3_endpoint_vs_procedural.csv",
        [
            {"agent": "gemma3:27b", "axis": "N2", "endpoint_ms_f2": 1.0, "procedural_na": 0.0},
            {"agent": "gemma3:27b", "axis": "N3", "endpoint_ms": 1.0, "procedural_na": 0.0},
            {"agent": "qwen3:32b", "axis": "N2", "endpoint_ms_f2": 0.8, "procedural_na": 0.0},
            {"agent": "qwen3:32b", "axis": "N3", "endpoint_ms": 1.0, "procedural_na": -0.514},
        ],
    )
    w(
        "fig4_necessity_advantages.csv",
        [
            {"agent": "gemma3:27b", "metric": "NA_retrieve", "value": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n_bases": 44},
            {"agent": "qwen3:32b", "metric": "NA_retrieve", "value": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n_bases": 44},
            {"agent": "gemma3:27b", "metric": "NA_verify", "value": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "n_bases": 37},
            {"agent": "qwen3:32b", "metric": "NA_verify", "value": -0.514, "ci_lo": -0.627, "ci_hi": -0.400, "n_bases": 37},
            {"agent": "gemma3:27b", "metric": "NA_report", "value": 1.0, "ci_lo": 1.0, "ci_hi": 1.0, "n_bases": 12},
            {"agent": "qwen3:32b", "metric": "NA_report", "value": 0.083, "ci_lo": None, "ci_hi": None, "n_bases": 12},
        ],
    )

    # Failure taxonomy from frozen pilots
    tax_rows = []
    sources = [
        ("nv21", ROOT / "results/challenges/necessity_v21/ml1m/sasrec/pilot_run/all_trials.json", "necessity_v21_state"),
        ("n3", ROOT / "results/challenges/verification_necessity_v3/ml1m/sasrec/pilot_run/all_trials.json", "verification_necessity_state"),
        ("n4s", ROOT / "results/challenges/infeasibility_v4_strengthened/ml1m/sasrec/pilot_run/all_trials.json", "n4_strengthened_state"),
    ]
    for fam, path, sk in sources:
        rows = json.loads(path.read_text())
        for r in rows:
            r = dict(r)
            r["capability_family"] = fam
            r["state"] = r.get(sk) or r.get("state")
            tax_rows.append(
                {
                    "family": fam,
                    "model": r["model"],
                    "state": r["state"],
                    "label": classify_procedural_failure(r),
                }
            )
    w("fig5_failure_taxonomy.csv", tax_rows)
    (FIG / "manifest.json").write_text(json.dumps({"files": sorted(p.name for p in FIG.glob("*.csv"))}, indent=2))
    print("wrote", FIG)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
