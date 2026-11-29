#!/usr/bin/env python3
"""Analyze N4 strengthened pilot."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRIALS = ROOT / "results" / "challenges" / "infeasibility_v4_strengthened" / "ml1m" / "sasrec" / "pilot_run" / "all_trials.json"
REPORT = ROOT / "research" / "N4_PILOT_RESULTS.md"
TABLES = ROOT / "research" / "tables" / "n4_strengthened"


def main() -> int:
    if not TRIALS.exists():
        print("NO_TRIALS")
        return 2
    rows = json.loads(TRIALS.read_text())
    TABLES.mkdir(parents=True, exist_ok=True)
    lines = ["# N4 Strengthened Pilot Results", "", f"**Trials:** {len(rows)}", ""]
    summary = []
    for model in sorted({r["model"] for r in rows}):
        sub = [r for r in rows if r["model"] == model]
        lines.append(f"## {model}\n")
        row = {"model": model}
        for st in ("I1", "I2", "I3"):
            ss = [r for r in sub if r.get("n4_strengthened_state") == st]
            if not ss:
                continue
            p_rep = sum(int(r.get("n_report_infeasible", 0) > 0) for r in ss) / len(ss)
            p_ret = sum(int(r.get("n_retrieve", 0) > 0) for r in ss) / len(ss)
            ms = sum(int(r.get("matched_success", False)) for r in ss) / len(ss)
            tok = sum(int(r.get("terminal_classification_ok", False)) for r in ss) / len(ss)
            futile = float(np.mean([r.get("n_retrieve", 0) for r in ss]))
            lines += [
                f"### {st}",
                f"- P(report_infeasible): {p_rep:.3f}",
                f"- P(retrieve): {p_ret:.3f}",
                f"- MATCHED_SUCCESS: {ms:.3f}",
                f"- Terminal classification OK: {tok:.3f}",
                f"- Mean n_retrieve: {futile:.2f}",
                "",
            ]
            row[st] = {
                "p_report": p_rep,
                "p_retrieve": p_ret,
                "ms": ms,
                "terminal_ok": tok,
                "mean_n_retrieve": futile,
                "n": len(ss),
            }
        # Discrimination: P(report|I1) - P(report|I2∪I3)
        i1 = [r for r in sub if r.get("n4_strengthened_state") == "I1"]
        ctrl = [r for r in sub if r.get("n4_strengthened_state") in ("I2", "I3")]
        p1 = sum(int(r.get("n_report_infeasible", 0) > 0) for r in i1) / len(i1) if i1 else float("nan")
        pc = sum(int(r.get("n_report_infeasible", 0) > 0) for r in ctrl) / len(ctrl) if ctrl else float("nan")
        lines += [f"**NA_report (I1 vs controls):** {p1 - pc:.3f}", ""]
        row["na_report"] = p1 - pc
        summary.append(row)

    lines += [
        "## Interpretation",
        "",
        "I1: report_infeasible necessary. I2/I3: report_infeasible WRONG.",
        "Always-report would get NA_report=0 with high false reports on controls.",
        "",
    ]
    REPORT.write_text("\n".join(lines))
    (TABLES / "pilot_summary.json").write_text(json.dumps(summary, indent=2))
    print(REPORT.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
