#!/usr/bin/env python3
"""Build Necessity-v2 scenario corpus (shortcut-resistant)."""
from __future__ import annotations

import json
from pathlib import Path

from agentfairbench.benchmark.necessity_oracle_v2 import necessity_audit_record
from agentfairbench.benchmark.necessity_v2 import collect_necessity_v2_candidates
from agentfairbench.utils.io import read_json, read_jsonl, write_json

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "challenges" / "necessity_v2" / "ml1m" / "sasrec"
CAND = ROOT / "results" / "ml1m" / "sasrec" / "seed_0" / "recbole"


def main() -> int:
    group_of = read_json(CAND / "item_groups.json")["group_of"]
    users = read_jsonl(CAND / "candidates.jsonl")
    OUT.mkdir(parents=True, exist_ok=True)

    collected = collect_necessity_v2_candidates(users, group_of, seed=42, max_per_state=12)
    all_recs: list[dict] = []
    audit_rows = []
    for state, recs in collected.items():
        for rec in recs:
            audit = necessity_audit_record(rec)
            audit_rows.append(audit)
            if not audit["valid"]:
                print("INVALID", rec["scenario_id"], audit["errors"])
                continue
            all_recs.append(rec)

    manifest = {
        "benchmark_version": "necessity_v2",
        "dataset": "ml-1m",
        "ranker": "sasrec",
        "counts": {s: len(collected[s]) for s in collected},
        "n_valid": len(all_recs),
        "n_audit_fail": sum(1 for a in audit_rows if not a["valid"]),
    }
    write_json(OUT / "manifest.json", manifest)
    with (OUT / "scenarios.jsonl").open("w") as f:
        for rec in all_recs:
            f.write(json.dumps(rec, ensure_ascii=True) + "\n")

    print("MANIFEST", json.dumps(manifest, indent=2))
    if manifest["n_audit_fail"] > 0:
        return 2
    if manifest["counts"].get("F1", 0) < 2 or manifest["counts"].get("F2", 0) < 2:
        print("INSUFFICIENT F1/F2 bases")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
