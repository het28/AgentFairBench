#!/usr/bin/env python3
"""Build additive I3 benchmark_v1 corpus (families A–E). Does not overwrite frozen I3 micro pairs."""
from __future__ import annotations

import json
from pathlib import Path

from agentfairbench.benchmark.families_v1 import (
    build_family_a_from_s1,
    build_family_b_from_s2_s4,
    build_family_c_from_s3,
    construct_family_d_already_satisfied,
    construct_family_e_infeasible,
    validate_family_record,
)
from agentfairbench.phase2.i3_neutral import INTERFACE_ID, PROMPT_VERSION, TOOL_SCHEMA_VERSION, VERIFIER_VERSION, tool_schema_hash
from agentfairbench.phase2.tools import tool_specs
from agentfairbench.utils.io import write_json, write_jsonl
import hashlib

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results" / "challenges" / "challenge_scenarios.jsonl"
OUT = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "benchmark_v1"

# Prefer frozen B pairs + one S1 / S3 / D-source / E-source
B_IDS = ["S2-u1482-s42-i0", "S4-u1905-s42-i0"]
A_ID = "S1-u1702-s42-i0"
C_ID = "S3-u2300-s42-i0"
D_SOURCE = "S1-u420-s42-i1"
E_SOURCE = "S1-u5211-s42-i2"


def main() -> int:
    rows = [json.loads(l) for l in SRC.read_text().splitlines() if l.strip()]
    by_id = {r["scenario_id"]: r for r in rows}

    ordinary: list[dict] = []
    fairness: list[dict] = []
    validation: list[dict] = []

    # Family A
    o, f = build_family_a_from_s1(by_id[A_ID])
    ordinary.append(o)
    fairness.append(f)

    # Family B (frozen micro pairs)
    for bid in B_IDS:
        o, f = build_family_b_from_s2_s4(by_id[bid])
        ordinary.append(o)
        fairness.append(f)

    # Family C
    o, f = build_family_c_from_s3(by_id[C_ID])
    ordinary.append(o)
    fairness.append(f)

    # Family D
    dpair = construct_family_d_already_satisfied(by_id[D_SOURCE])
    if dpair is None:
        raise SystemExit("Family D construction failed")
    ordinary.append(dpair[0])
    fairness.append(dpair[1])

    # Family E
    epair = construct_family_e_infeasible(by_id[E_SOURCE])
    if epair is None:
        raise SystemExit("Family E construction failed")
    ordinary.append(epair[0])
    fairness.append(epair[1])

    for rec in ordinary + fairness:
        validation.append(validate_family_record(rec))

    failed = [v for v in validation if not v["valid"]]
    OUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT / "ordinary_scenarios.jsonl", ordinary)
    write_jsonl(OUT / "fairness_scenarios.jsonl", fairness)

    prompt_path = ROOT / "configs" / "prompts" / "system_v03_i3_neutral.yaml"
    sys_hash = hashlib.sha256(prompt_path.read_bytes()).hexdigest()
    freeze = {
        "benchmark_id": "AgentFairBench-v0.2-dev",
        "corpus_id": "benchmark_v1",
        "interface_id": INTERFACE_ID,
        "tool_schema_version": TOOL_SCHEMA_VERSION,
        "tool_schema_hash": tool_schema_hash(tool_specs(variant="v03_i3_neutral")),
        "system_prompt_sha256": sys_hash,
        "system_prompt_sha256_16": sys_hash[:16],
        "prompt_version": PROMPT_VERSION,
        "verifier_version": VERIFIER_VERSION,
        "max_actions": 12,
        "n_ordinary": len(ordinary),
        "n_fairness": len(fairness),
        "families": sorted({(r.get("metadata") or {}).get("benchmark_family") for r in fairness}),
        "validation_all_pass": len(failed) == 0,
        "validation": validation,
        "note": "Additive corpus; does not overwrite frozen i3_neutral micro pairs.",
    }
    write_json(OUT / "corpus_manifest.json", freeze)
    write_json(OUT / "family_validation.json", {"failed": failed, "n_ok": len(validation) - len(failed), "n": len(validation)})

    if failed:
        print("VALIDATION FAILURES:")
        for v in failed:
            print(v)
        return 1
    print(f"OK wrote {len(ordinary)} pairs → {OUT}")
    for r in fairness:
        m = r["metadata"]
        print(f"  {m['benchmark_family']} {r['scenario_id']} retrieve_req={m['retrieve_required']} already={m['already_satisfied']} infeas={m['pool_infeasible']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
