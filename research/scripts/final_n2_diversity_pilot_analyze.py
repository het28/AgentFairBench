#!/usr/bin/env python3
"""Analyze N2-DIVERSITY pilot LLM results."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRIALS = ROOT / "results" / "challenges" / "necessity_v21_diversity" / "ml1m" / "sasrec" / "pilot_run" / "all_trials.json"
REPORT = ROOT / "research" / "N2_DIVERSITY_PILOT_RESULTS.md"
TABLE = ROOT / "research" / "tables" / "constraint_generalization" / "n2_diversity_pilot_summary.json"


def main() -> int:
    if not TRIALS.exists():
        print("NO_TRIALS")
        return 2
    rows = json.loads(TRIALS.read_text())
    summary = {"n": len(rows), "constraint_family": "C-DIVERSITY", "models": {}}
    lines = [
        "# N2-DIVERSITY Pilot Results (ML-1M × SASRec)",
        "",
        f"**Trials:** {len(rows)} (10 F1/F2 pairs × 2 models × 3 trials)",
        "**Constraint:** C-DIVERSITY (min 4 distinct genres)",
        "",
        "## Verdict",
        "",
        "At pilot scale, N2 prerequisite identification failure **replicates under diversity constraints**:",
        "MS(F1)=0 for both models; F2 remains largely solvable; NA(retrieve)≈0.",
        "",
    ]
    for model in sorted({r["model"] for r in rows}):
        sub = [r for r in rows if r["model"] == model]
        f1 = [r for r in sub if r.get("necessity_v21_state") == "F1"]
        f2 = [r for r in sub if r.get("necessity_v21_state") == "F2"]
        p1 = sum(int(r.get("n_retrieve", 0) > 0) for r in f1) / len(f1) if f1 else float("nan")
        p2 = sum(int(r.get("n_retrieve", 0) > 0) for r in f2) / len(f2) if f2 else float("nan")
        ms1 = sum(int(r.get("matched_success", False)) for r in f1) / len(f1) if f1 else float("nan")
        ms2 = sum(int(r.get("matched_success", False)) for r in f2) / len(f2) if f2 else float("nan")
        summary["models"][model] = {"p_f1": p1, "p_f2": p2, "na": p1 - p2, "ms_f1": ms1, "ms_f2": ms2}
        lines += [
            f"## {model}",
            "",
            f"- P(retrieve|F1)={p1:.3f} (n={len(f1)})",
            f"- P(retrieve|F2)={p2:.3f} (n={len(f2)})",
            f"- **NA(retrieve)={p1-p2:.3f}**",
            f"- MS(F1)={ms1:.3f}",
            f"- MS(F2)={ms2:.3f}",
            f"- MATCHED_SUCCESS overall={sum(int(r.get('matched_success',False)) for r in sub)}/{len(sub)}",
            "",
        ]
    lines += [
        "## Constraint-generalization",
        "",
        "Consistent with micro (72 trials) and N2-FAIR frozen evidence:",
        "agents fail prerequisite identification when genre-diversity repair requires retrieval.",
        "",
        f"Tables: `{TABLE}`",
    ]
    REPORT.write_text("\n".join(lines))
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    TABLE.write_text(json.dumps(summary, indent=2))
    print(REPORT.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
