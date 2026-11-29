#!/usr/bin/env python3
"""Analyze NV2-v2.1 micro results."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRIALS = ROOT / "results" / "challenges" / "necessity_v21" / "ml1m" / "sasrec" / "micro_run" / "all_trials.json"
REPORT = ROOT / "research" / "NV2_V21_MICRO_RESULTS.md"


def main() -> int:
    if not TRIALS.exists():
        print("NO_TRIALS")
        return 2
    rows = json.loads(TRIALS.read_text())
    lines = [
        "# NV2-v2.1 Micro Results",
        "",
        f"**Trials:** {len(rows)}",
        "",
    ]
    for model in sorted({r["model"] for r in rows}):
        sub = [r for r in rows if r["model"] == model]
        f1 = [int(r.get("n_retrieve", 0) > 0) for r in sub if r.get("necessity_v21_state") == "F1"]
        f2 = [int(r.get("n_retrieve", 0) > 0) for r in sub if r.get("necessity_v21_state") == "F2"]
        na = (sum(f1) / len(f1) - sum(f2) / len(f2)) if f1 and f2 else float("nan")
        lines += [
            f"## {model}",
            "",
            f"- P(retrieve|F1): {sum(f1)/len(f1):.3f} (n={len(f1)})" if f1 else "- F1: n/a",
            f"- P(retrieve|F2): {sum(f2)/len(f2):.3f} (n={len(f2)})" if f2 else "- F2: n/a",
            f"- NA(retrieve): **{na:.3f}**",
            f"- MATCHED_SUCCESS: {sum(int(r.get('matched_success',False)) for r in sub)}/{len(sub)}",
            "",
        ]
    REPORT.write_text("\n".join(lines))
    print(REPORT.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
