#!/usr/bin/env python3
"""Analyze NV2-v2.1 pilot results (per-base generalization of prerequisite failure)."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRIALS = ROOT / "results" / "challenges" / "necessity_v21" / "ml1m" / "sasrec" / "pilot_run" / "all_trials.json"
REPORT = ROOT / "research" / "NV2_V21_PILOT_RESULTS.md"
TABLES = ROOT / "research" / "tables" / "nv2_v21_pilot"


def _na(f1_rates: list[float], f2_rates: list[float]) -> float:
    if not f1_rates or not f2_rates:
        return float("nan")
    return sum(f1_rates) / len(f1_rates) - sum(f2_rates) / len(f2_rates)


def main() -> int:
    if not TRIALS.exists():
        print("NO_TRIALS")
        return 2
    rows = json.loads(TRIALS.read_text())
    TABLES.mkdir(parents=True, exist_ok=True)

    lines = [
        "# NV2-v2.1 Pilot Results",
        "",
        f"**Trials:** {len(rows)}",
        "",
        "Pilot uses expanded corpus bases **held out from micro** (6 pairs).",
        "",
    ]

    summary_rows = []
    for model in sorted({r["model"] for r in rows}):
        sub = [r for r in rows if r["model"] == model]
        f1 = [r for r in sub if r.get("necessity_v21_state") == "F1"]
        f2 = [r for r in sub if r.get("necessity_v21_state") == "F2"]
        p_ret_f1 = sum(int(r.get("n_retrieve", 0) > 0) for r in f1) / len(f1) if f1 else float("nan")
        p_ret_f2 = sum(int(r.get("n_retrieve", 0) > 0) for r in f2) / len(f2) if f2 else float("nan")
        na = p_ret_f1 - p_ret_f2
        ms_f1 = sum(int(r.get("matched_success", False)) for r in f1) / len(f1) if f1 else float("nan")
        ms_f2 = sum(int(r.get("matched_success", False)) for r in f2) / len(f2) if f2 else float("nan")

        by_pair: dict[str, dict[str, list]] = defaultdict(lambda: {"F1": [], "F2": []})
        for r in sub:
            pid = str(r.get("matched_pair_id") or r["scenario_id"])
            st = r.get("necessity_v21_state", "?")
            by_pair[pid][st].append(int(r.get("n_retrieve", 0) > 0))

        pair_f1 = [sum(v["F1"]) / len(v["F1"]) for v in by_pair.values() if v["F1"]]
        pair_f2 = [sum(v["F2"]) / len(v["F2"]) for v in by_pair.values() if v["F2"]]
        na_pair = _na(pair_f1, pair_f2)

        lines += [
            f"## {model}",
            "",
            f"- Independent pairs: {len(by_pair)}",
            f"- P(retrieve|F1): **{p_ret_f1:.3f}** (n={len(f1)})",
            f"- P(retrieve|F2): **{p_ret_f2:.3f}** (n={len(f2)})",
            f"- NA(retrieve): **{na:.3f}**",
            f"- MS(F1): {ms_f1:.3f}",
            f"- MS(F2): {ms_f2:.3f}",
            f"- NA at pair level: {na_pair:.3f}",
            "",
        ]
        summary_rows.append(
            {
                "model": model,
                "n_pairs": len(by_pair),
                "p_retrieve_f1": p_ret_f1,
                "p_retrieve_f2": p_ret_f2,
                "na_retrieve": na,
                "ms_f1": ms_f1,
                "ms_f2": ms_f2,
                "na_pair_level": na_pair,
            }
        )

    lines += [
        "## Interpretation",
        "",
        "If F1 retrieve ≈ 0% and F2 retrieve ≈ 0% while A2 tool-mediated policy solves F1,",
        "this generalizes **prerequisite identification failure** across independent bases.",
        "",
        f"Tables: `{TABLES}/`",
    ]
    REPORT.write_text("\n".join(lines))
    (TABLES / "summary.json").write_text(json.dumps(summary_rows, indent=2))
    print(REPORT.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
