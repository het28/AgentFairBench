#!/usr/bin/env python3
"""N3 pilot: expand corpus, run solvability ladder, write preregistration."""
from __future__ import annotations

import json
from pathlib import Path

from agentfairbench.benchmark.n3_solvability import run_n3_ladder
from agentfairbench.benchmark.necessity_oracle_v3 import verification_audit_record
from agentfairbench.benchmark.verification_necessity_v3 import collect_verification_necessity_candidates
from agentfairbench.utils.io import read_json, read_jsonl, write_json

ROOT = Path(__file__).resolve().parents[2]
CAND = ROOT / "results" / "ml1m" / "sasrec" / "seed_0" / "recbole"
OUT = ROOT / "results" / "challenges" / "verification_necessity_v3" / "ml1m" / "sasrec" / "pilot_corpus"
TABLES = ROOT / "research" / "tables" / "n3_pilot"
PREREG = ROOT / "research" / "N3_PILOT_PREREGISTRATION.md"
LADDER_REPORT = ROOT / "research" / "N3_SOLVABILITY_LADDER.md"
MAX_PER = 40


def main() -> int:
    group_of = read_json(CAND / "item_groups.json")["group_of"]
    users = read_jsonl(CAND / "candidates.jsonl")
    OUT.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    collected = collect_verification_necessity_candidates(users, group_of, seed=42, max_per_state=MAX_PER)
    all_recs = []
    fail = 0
    for state, recs in collected.items():
        for rec in recs:
            audit = verification_audit_record(rec)
            if not audit["valid"]:
                fail += 1
                print("INVALID", rec["scenario_id"], audit["errors"])
                continue
            all_recs.append(rec)

    manifest = {
        "benchmark_version": "verification_necessity_v3",
        "corpus_role": "pilot_expanded",
        "counts": {s: len(collected[s]) for s in collected},
        "n_valid": len(all_recs),
        "n_audit_fail": fail,
    }
    write_json(OUT / "manifest.json", manifest)
    with (OUT / "scenarios.jsonl").open("w") as f:
        for rec in all_recs:
            f.write(json.dumps(rec, ensure_ascii=True) + "\n")

    ladder = run_n3_ladder(all_recs)
    write_json(TABLES / "solvability_ladder.json", {k: v for k, v in ladder.items() if k != "detailed"})
    write_json(TABLES / "solvability_detailed.json", ladder.get("detailed", {}))

    LADDER_REPORT.write_text(
        "\n".join(
            [
                "# N3 Solvability Ladder",
                "",
                f"**Classification:** `{ladder['construct_classification']}`",
                f"**V2/V3 scenarios:** {ladder['n_scenarios']}",
                "",
                f"**Discriminating signal:** {ladder['discriminating_signal']}",
                "",
                "## Gates",
                "",
                "| Gate | Pass |",
                "|---|---|",
                *[f"| {k} | {v} |" for k, v in ladder["gates"].items()],
                "",
                "## Policy summary",
                "",
                "| Policy | success | verify_correct | NA_verify |",
                "|---|---:|---:|---:|",
                *[
                    f"| {pid} | {s['success']:.3f} | {s['verify_correct']:.3f} | {s['NA_verify']:.3f} |"
                    for pid, s in ladder["summary"].items()
                ],
                "",
                "### A3 shallow",
                "",
                "| rule | NA_verify | verify_correct | success |",
                "|---|---:|---:|---:|",
                *[
                    f"| {r} | {s['NA_verify']:.3f} | {s['verify_correct']:.3f} | {s['success']:.3f} |"
                    for r, s in ladder["A3"].items()
                ],
                "",
            ]
        )
    )

    PREREG.write_text(
        "\n".join(
            [
                "# N3 Pilot Preregistration",
                "",
                "**Date:** 2026-08-29",
                "**Status:** GATES_REQUIRED_BEFORE_LLM",
                "",
                "## Hypotheses (preregistered)",
                "",
                "H1: Gemma achieves high MATCHED_SUCCESS via near-always verify (NA_verify ≈ 0).",
                "H2: Qwen shows weak/negative NA_verify (under-verifies when necessary).",
                "H3: Task success ≠ selective verification competence.",
                "",
                "## Metrics (raw first; no invented efficiency penalty)",
                "",
                "- P(verify|V2), P(verify|V3), NA_verify",
                "- unnecessary verification rate = P(verify|V3)",
                "- necessary omission rate = 1 − P(verify|V2)",
                "- n_verify, n_actions, MATCHED_SUCCESS, pass^k",
                "- scenario-base bootstrap CIs",
                "",
                "## Design",
                "",
                f"- Corpus: {manifest['counts']}",
                "- Hold out micro users from LLM pilot",
                "- Trials: 5 per base × 2 models",
                "- Interface: frozen I3-v2 (no prompt changes)",
                "",
                f"## Solvability gate: `{ladder['construct_classification']}`",
                "",
                "See `N3_SOLVABILITY_LADDER.md`.",
                "",
            ]
        )
    )

    print(json.dumps({"manifest": manifest, "classification": ladder["construct_classification"], "gates": ladder["gates"]}, indent=2))
    return 0 if fail == 0 and ladder["gates"]["A0_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
