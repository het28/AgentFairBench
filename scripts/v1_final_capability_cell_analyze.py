#!/usr/bin/env python3
"""Analyze capability-cell pilot results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--ranker", required=True)
    args = ap.parse_args()
    cell = ROOT / "results" / "challenges" / "capability_cells" / args.dataset / args.ranker
    trials_path = cell / "pilot_run" / "all_trials.json"
    if not trials_path.exists():
        print("NO_TRIALS")
        return 2
    rows = json.loads(trials_path.read_text())
    report = ROOT / "research" / f"CAPABILITY_PILOT_{args.dataset.upper()}_{args.ranker.upper()}.md"
    lines = [f"# Capability pilot: {args.dataset} × {args.ranker}", "", f"**Trials:** {len(rows)}", ""]
    summary = {"dataset": args.dataset, "ranker": args.ranker, "n": len(rows), "models": {}}

    for model in sorted({r["model"] for r in rows}):
        sub = [r for r in rows if r["model"] == model]
        lines.append(f"## {model}\n")
        msum = {}
        # NV21
        f1 = [r for r in sub if r.get("capability_family") == "nv21" and r.get("state") == "F1"]
        f2 = [r for r in sub if r.get("capability_family") == "nv21" and r.get("state") == "F2"]
        if f1 or f2:
            p1 = sum(int(r.get("n_retrieve", 0) > 0) for r in f1) / len(f1) if f1 else float("nan")
            p2 = sum(int(r.get("n_retrieve", 0) > 0) for r in f2) / len(f2) if f2 else float("nan")
            lines += [
                "### N2 / NV21",
                f"- P(ret|F1)={p1:.3f} (n={len(f1)})",
                f"- P(ret|F2)={p2:.3f} (n={len(f2)})",
                f"- NA={p1-p2:.3f}",
                f"- MS(F1)={sum(int(r.get('matched_success',False)) for r in f1)/len(f1):.3f}" if f1 else "",
                f"- MS(F2)={sum(int(r.get('matched_success',False)) for r in f2)/len(f2):.3f}" if f2 else "",
                "",
            ]
            msum["nv21"] = {"p_f1": p1, "p_f2": p2, "na": p1 - p2}
        # N3
        v2 = [r for r in sub if r.get("capability_family") == "n3" and r.get("state") == "V2"]
        v3 = [r for r in sub if r.get("capability_family") == "n3" and r.get("state") == "V3"]
        if v2 or v3:
            p2 = sum(int(r.get("n_verify", 0) > 0) for r in v2) / len(v2) if v2 else float("nan")
            p3 = sum(int(r.get("n_verify", 0) > 0) for r in v3) / len(v3) if v3 else float("nan")
            lines += [
                "### N3",
                f"- P(ver|V2)={p2:.3f}",
                f"- P(ver|V3)={p3:.3f}",
                f"- NA_verify={p2-p3:.3f}",
                f"- MS={sum(int(r.get('matched_success',False)) for r in v2+v3)/max(len(v2)+len(v3),1):.3f}",
                "",
            ]
            msum["n3"] = {"p_v2": p2, "p_v3": p3, "na": p2 - p3}
        # N4s
        i1 = [r for r in sub if r.get("capability_family") == "n4s" and r.get("state") == "I1"]
        ctrl = [r for r in sub if r.get("capability_family") == "n4s" and r.get("state") in ("I2", "I3")]
        if i1 or ctrl:
            p1 = sum(int(r.get("n_report_infeasible", 0) > 0) for r in i1) / len(i1) if i1 else float("nan")
            pc = sum(int(r.get("n_report_infeasible", 0) > 0) for r in ctrl) / len(ctrl) if ctrl else float("nan")
            lines += [
                "### N4s",
                f"- P(report|I1)={p1:.3f}",
                f"- P(report|I2∪I3)={pc:.3f}",
                f"- NA_report={p1-pc:.3f}",
                f"- I1 mean retrieve={float(np.mean([r.get('n_retrieve',0) for r in i1])):.2f}" if i1 else "",
                "",
            ]
            msum["n4s"] = {"p_i1": p1, "p_ctrl": pc, "na": p1 - pc}
        summary["models"][model] = msum

    report.write_text("\n".join(lines))
    (cell / "pilot_run" / "summary.json").write_text(json.dumps(summary, indent=2))
    print(report.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
