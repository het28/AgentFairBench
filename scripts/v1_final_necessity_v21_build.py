#!/usr/bin/env python3
"""Build NV2-v2.1 scenario corpus."""
from __future__ import annotations

import json
from pathlib import Path

from agentfairbench.benchmark.necessity_v21 import collect_necessity_v21_candidates, necessity_v21_audit_record
from agentfairbench.utils.io import read_json, read_jsonl, write_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "challenges" / "necessity_v21" / "ml1m" / "sasrec"
CAND = ROOT / "results" / "ml1m" / "sasrec" / "seed_0" / "recbole"


def main() -> int:
    group_of = read_json(CAND / "item_groups.json")["group_of"]
    users = read_jsonl(CAND / "candidates.jsonl")
    OUT.mkdir(parents=True, exist_ok=True)

    collected = collect_necessity_v21_candidates(users, group_of, seed=42, max_pairs=20, max_f3=12, max_user_scan=2500)
    all_recs = collected["F1"] + collected["F2"] + collected["F3"]
    audit_rows = []
    fail = 0
    for rec in all_recs:
        audit = necessity_v21_audit_record(rec)
        audit_rows.append(audit)
        if not audit["valid"]:
            fail += 1
            print("INVALID", rec["scenario_id"], audit["errors"])

    manifest = {
        "benchmark_version": "necessity_v2_1",
        "dataset": "ml-1m",
        "ranker": "sasrec",
        "n_pairs": len(collected["pairs"]),
        "counts": {k: len(collected[k]) for k in ("F1", "F2", "F3")},
        "n_valid": len(all_recs) - fail,
        "n_audit_fail": fail,
    }
    write_json(OUT / "manifest.json", manifest)
    write_json(OUT / "audit_rows.json", audit_rows)
    with (OUT / "scenarios.jsonl").open("w") as f:
        for rec in all_recs:
            if necessity_v21_audit_record(rec)["valid"]:
                f.write(json.dumps(rec, ensure_ascii=True) + "\n")

    print(json.dumps(manifest, indent=2))
    return 0 if fail == 0 and manifest["n_pairs"] >= 4 else 2


if __name__ == "__main__":
    raise SystemExit(main())
