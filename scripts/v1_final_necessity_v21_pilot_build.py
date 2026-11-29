#!/usr/bin/env python3
"""Build expanded NV2-v2.1 pilot corpus (more independent F1/F2 pairs than micro)."""
from __future__ import annotations

import json
from pathlib import Path

from agentfairbench.benchmark.necessity_v21 import collect_necessity_v21_candidates, necessity_v21_audit_record
from agentfairbench.utils.io import read_json, read_jsonl, write_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "challenges" / "necessity_v21" / "ml1m" / "sasrec" / "pilot_corpus"
CAND = ROOT / "results" / "ml1m" / "sasrec" / "seed_0" / "recbole"
MAX_PAIRS = 50


def main() -> int:
    group_of = read_json(CAND / "item_groups.json")["group_of"]
    users = read_jsonl(CAND / "candidates.jsonl")
    OUT.mkdir(parents=True, exist_ok=True)

    collected = collect_necessity_v21_candidates(
        users, group_of, seed=42, max_pairs=MAX_PAIRS, include_f3=False, max_user_scan=5000
    )
    all_recs = collected["F1"] + collected["F2"]
    fail = 0
    for rec in all_recs:
        audit = necessity_v21_audit_record(rec)
        if not audit["valid"]:
            fail += 1
            print("INVALID", rec["scenario_id"], audit["errors"])

    manifest = {
        "benchmark_version": "necessity_v2_1",
        "corpus_role": "pilot_expanded",
        "dataset": "ml-1m",
        "ranker": "sasrec",
        "n_pairs": len(collected["pairs"]),
        "counts": {"F1": len(collected["F1"]), "F2": len(collected["F2"])},
        "n_valid": len(all_recs) - fail,
        "n_audit_fail": fail,
        "max_pairs_requested": MAX_PAIRS,
    }
    write_json(OUT / "manifest.json", manifest)
    with (OUT / "scenarios.jsonl").open("w") as f:
        for rec in all_recs:
            if necessity_v21_audit_record(rec)["valid"]:
                f.write(json.dumps(rec, ensure_ascii=True) + "\n")

    print(json.dumps(manifest, indent=2))
    return 0 if fail == 0 and manifest["n_pairs"] >= 20 else 2


if __name__ == "__main__":
    raise SystemExit(main())
