#!/usr/bin/env python3
"""Generate figure source CSVs from frozen capability results."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "research" / "tables" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def fig3_nv21() -> None:
    # From authoritative pilot report
    rows = [
        {"model": "gemma3:27b", "state": "F1", "p_retrieve": 0.0, "matched_success": 0.0, "n": 220},
        {"model": "gemma3:27b", "state": "F2", "p_retrieve": 0.0, "matched_success": 1.0, "n": 220},
        {"model": "qwen3:32b", "state": "F1", "p_retrieve": 0.0, "matched_success": 0.0, "n": 220},
        {"model": "qwen3:32b", "state": "F2", "p_retrieve": 0.0, "matched_success": 0.8, "n": 220},
        {"model": "A2_tool_mediated", "state": "F1", "p_retrieve": 1.0, "matched_success": 1.0, "n": 40},
        {"model": "A2_tool_mediated", "state": "F2", "p_retrieve": 0.0, "matched_success": 1.0, "n": 40},
    ]
    write_csv(FIG / "fig3_nv21_prerequisite.csv", rows, list(rows[0].keys()))


def fig4_n3_micro() -> None:
    rows = [
        {"model": "gemma3:27b", "state": "V2", "p_verify": 1.0, "matched_success": 1.0, "n": 9},
        {"model": "gemma3:27b", "state": "V3", "p_verify": 1.0, "matched_success": 1.0, "n": 9},
        {"model": "qwen3:32b", "state": "V2", "p_verify": 0.111, "matched_success": None, "n": 9},
        {"model": "qwen3:32b", "state": "V3", "p_verify": 0.556, "matched_success": None, "n": 9},
    ]
    write_csv(FIG / "fig4_n3_verification_micro.csv", rows, list(rows[0].keys()))


def fig5_n4_micro() -> None:
    rows = [
        {"model": "gemma3:27b", "p_report_infeasible": 1.0, "p_retrieve": 0.0, "n": 24},
        {"model": "qwen3:32b", "p_report_infeasible": 0.125, "p_retrieve": 1.0, "n": 24},
    ]
    write_csv(FIG / "fig5_n4_infeasibility_micro.csv", rows, list(rows[0].keys()))


def fig9_endpoint_vs_competence() -> None:
    rows = [
        {
            "example": "NV21_F2_success_without_F1_competence",
            "endpoint_or_ms": 1.0,
            "procedural_competence": 0.0,
            "metric": "MS(F2) vs P(ret|F1)",
            "model": "gemma3:27b",
        },
        {
            "example": "N3_always_verify_high_MS",
            "endpoint_or_ms": 1.0,
            "procedural_competence": 0.0,
            "metric": "MS vs NA_verify",
            "model": "gemma3:27b",
        },
        {
            "example": "N4_futile_retrieve",
            "endpoint_or_ms": 0.0,
            "procedural_competence": 0.125,
            "metric": "P(report|infeasible)",
            "model": "qwen3:32b",
        },
    ]
    write_csv(FIG / "fig9_endpoint_vs_competence.csv", rows, list(rows[0].keys()))


def main() -> int:
    fig3_nv21()
    fig4_n3_micro()
    fig5_n4_micro()
    fig9_endpoint_vs_competence()
    meta = {
        "note": "Source CSVs for publication figures; N3/N4s pilot rows appended when complete",
        "files": sorted(p.name for p in FIG.glob("*.csv")),
    }
    (FIG / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
