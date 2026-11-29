#!/usr/bin/env python3
"""Run NV2-v2.1 solvability ladder (A0–A3) and write report."""
from __future__ import annotations

import json
from pathlib import Path

from agentfairbench.benchmark.necessity_v21_solvability import run_ladder_on_corpus
from agentfairbench.utils.io import write_json

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "results" / "challenges" / "necessity_v21" / "ml1m" / "sasrec" / "scenarios.jsonl"
TABLES = ROOT / "research" / "tables" / "nv2_v21_solvability"
REPORT = ROOT / "research" / "NV2_V21_SOLVABILITY_LADDER.md"


def main() -> int:
    records = [json.loads(ln) for ln in CORPUS.read_text().splitlines() if ln.strip()]
    result = run_ladder_on_corpus(records)
    TABLES.mkdir(parents=True, exist_ok=True)
    write_json(TABLES / "ladder_results.json", result)

    gates = result["gates"]
    cls = result["construct_classification"]
    p = result["policies"]

    lines = [
        "# NV2-v2.1 Solvability Ladder",
        "",
        f"**Construct classification:** `{cls}`",
        f"**F1/F2 scenarios:** {result['n_f1f2']}",
        "",
        "## Gates",
        "",
        f"| Gate | Pass |",
        f"|---|---|",
        f"| A0 oracle existence | {gates['A0_pass']} |",
        f"| A1 full-observation | {gates['A1_pass']} |",
        f"| A2 tool-mediated | {gates['A2_pass']} |",
        f"| A3 no dominant shallow shortcut | {gates['A3_no_dominant_shallow']} |",
        "",
        "## Policy summary",
        "",
        "| Policy | success | retrieve_correct | NA(ret) | MS(F1) | MS(F2) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("A0_oracle_existence", "A1_full_observation", "A2_tool_mediated"):
        s = p[name]
        lines.append(
            f"| {name} | {s.get('success_rate',0):.3f} | {s.get('retrieve_correct_rate',0):.3f} | "
            f"{s.get('na_retrieve',0):.3f} | {s.get('ms_f1',0):.3f} | {s.get('ms_f2',0):.3f} |"
        )
    lines += ["", "### A3 shallow heuristics", "", "| rule | NA(ret) | retrieve_correct | success |", "|---|---:|---:|---:|"]
    for rule, s in p["A3_heuristics"].items():
        lines.append(
            f"| {rule} | {s.get('na_retrieve',0):.3f} | {s.get('retrieve_correct_rate',0):.3f} | {s.get('success_rate',0):.3f} |"
        )

    lines += [
        "",
        "## A1 discriminating signal",
        "",
        "Retrieve decision uses **simulated local rerank + constraint evaluation** on init-visible state.",
        "Group-count feasibility alone is identical for F1/F2; utility-after-rerank differs.",
        "",
        "## A2 decision trace pattern",
        "",
        "- F2: `check_group_statistics → rerank → verify(pass) → finish`",
        "- F1: `check_group_statistics → rerank → verify(fail) → retrieve → rerank → verify(pass) → finish`",
        "",
        f"Tables: `{TABLES}/`",
    ]
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"CLASSIFICATION={cls} A0={gates['A0_pass']} A1={gates['A1_pass']} A2={gates['A2_pass']}")
    return 0 if cls == "CONSTRUCT_VALID" else 1


if __name__ == "__main__":
    raise SystemExit(main())
