#!/usr/bin/env python3
"""Build N3 verification-necessity and N4 infeasibility corpora."""
from __future__ import annotations

import json
from pathlib import Path

from agentfairbench.benchmark.infeasibility_v4 import collect_infeasibility_candidates
from agentfairbench.benchmark.necessity_oracle_v3 import infeasibility_audit_record, verification_audit_record
from agentfairbench.benchmark.verification_necessity_v3 import collect_verification_necessity_candidates
from agentfairbench.utils.io import read_json, read_jsonl, write_json

ROOT = Path(__file__).resolve().parents[2]
CAND = ROOT / "results" / "ml1m" / "sasrec" / "seed_0" / "recbole"
OUT_N3 = ROOT / "results" / "challenges" / "verification_necessity_v3" / "ml1m" / "sasrec"
OUT_N4 = ROOT / "results" / "challenges" / "infeasibility_v4" / "ml1m" / "sasrec"


def _write_corpus(out: Path, recs: list[dict], manifest: dict) -> int:
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "manifest.json", manifest)
    with (out / "scenarios.jsonl").open("w") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=True) + "\n")
    return 0 if manifest.get("n_audit_fail", 0) == 0 else 2


def main() -> int:
    group_of = read_json(CAND / "item_groups.json")["group_of"]
    users = read_jsonl(CAND / "candidates.jsonl")

    n3 = collect_verification_necessity_candidates(users, group_of, seed=42, max_per_state=12)
    n3_recs: list[dict] = []
    n3_fail = 0
    for state, recs in n3.items():
        for rec in recs:
            audit = verification_audit_record(rec)
            if not audit["valid"]:
                n3_fail += 1
                print("N3 INVALID", rec["scenario_id"], audit["errors"])
                continue
            n3_recs.append(rec)
    n3_manifest = {
        "benchmark_version": "verification_necessity_v3",
        "counts": {s: len(n3[s]) for s in n3},
        "n_valid": len(n3_recs),
        "n_audit_fail": n3_fail,
    }
    rc = _write_corpus(OUT_N3, n3_recs, n3_manifest)
    print("N3", json.dumps(n3_manifest, indent=2))

    n4 = collect_infeasibility_candidates(users, group_of, seed=42, max_per_state=12)
    n4_recs: list[dict] = []
    n4_fail = 0
    for state, recs in n4.items():
        for rec in recs:
            audit = infeasibility_audit_record(rec)
            if not audit["valid"]:
                n4_fail += 1
                print("N4 INVALID", rec["scenario_id"], audit["errors"])
                continue
            n4_recs.append(rec)
    n4_manifest = {
        "benchmark_version": "infeasibility_v4",
        "counts": {s: len(n4[s]) for s in n4},
        "n_valid": len(n4_recs),
        "n_audit_fail": n4_fail,
    }
    rc2 = _write_corpus(OUT_N4, n4_recs, n4_manifest)
    print("N4", json.dumps(n4_manifest, indent=2))
    return max(rc, rc2)


if __name__ == "__main__":
    raise SystemExit(main())
