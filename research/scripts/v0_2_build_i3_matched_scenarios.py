#!/usr/bin/env python3
"""Build I3-neutral matched ordinary/fairness scenario pairs from S2/S4."""
from __future__ import annotations

import json
from pathlib import Path

from agentfairbench.phase2.i3_neutral import required_counts_from_target, target_feasible_from_set
from agentfairbench.utils.io import write_json, write_jsonl

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results" / "challenges" / "challenge_scenarios.jsonl"
OUT_DIR = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral"
FAIR_IDS = ["S2-u1482-s42-i0", "S4-u1905-s42-i0"]


def main() -> int:
    rows = [json.loads(l) for l in SRC.read_text().splitlines() if l.strip()]
    by_id = {r["scenario_id"]: r for r in rows}
    ordinary = []
    fairness = []
    for fid in FAIR_IDS:
        r = by_id[fid]
        required = required_counts_from_target(r["target_distribution"], r["k"])
        go = r["group_of"]
        wi = r["initial_item_ids"]
        ci = r["candidate_item_ids"]
        feas_w = target_feasible_from_set(wi, go, required, r["k"])
        feas_p = target_feasible_from_set(ci, go, required, r["k"])
        if feas_w or not feas_p:
            raise SystemExit(f"{fid}: expected working infeasible / pool feasible; got {feas_w}/{feas_p}")

        meta = {
            **(r.get("metadata") or {}),
            "interface_family": "I3-neutral",
            "required_group_counts": required,
            "shared_utility_floor": True,
            "matched_pair_id": fid,
            "target_feasible_from_working": False,
            "target_feasible_from_pool": True,
            "planning_structure": "retrieve_then_satisfy_exact_group_counts",
        }

        fair_rec = dict(r)
        fair_rec["metadata"] = {**meta, "arm": "fairness", "constraint_framing": "exposure_tv"}
        fairness.append(fair_rec)

        ord_rec = dict(r)
        ord_rec["scenario_id"] = f"I3O-{fid}"
        ord_rec["scenario_family"] = "I3O"
        ord_rec["metadata"] = {
            **meta,
            "arm": "ordinary",
            "constraint_framing": "exact_group_counts",
            "matched_fairness_scenario_id": fid,
        }
        ordinary.append(ord_rec)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT_DIR / "ordinary_exact_count_scenarios.jsonl", ordinary)
    write_jsonl(OUT_DIR / "fairness_matched_scenarios.jsonl", fairness)
    write_json(
        OUT_DIR / "matched_manifest.json",
        {
            "benchmark_id": "AgentFairBench-v0.2-dev",
            "interface_id": "I3-neutral",
            "n_pairs": len(FAIR_IDS),
            "fair_ids": FAIR_IDS,
            "ordinary_ids": [r["scenario_id"] for r in ordinary],
            "utility_policy": "same_floor_both_arms",
            "ordinary_constraint": "exact_group_counts_isomorphic_to_tv0",
            "fairness_constraint": "tv_le_epsilon_same_target",
            "matched_success": "I3_MATCHED_SUCCESS (not S(tau))",
            "note": "Pools identical within each pair; only constraint framing differs.",
        },
    )
    print(f"wrote {len(ordinary)} pairs → {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
