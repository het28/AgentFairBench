#!/usr/bin/env python3
"""Build matched ordinary (min-tail) tasks from S2/S4 fairness scenarios."""
from __future__ import annotations

import json
from pathlib import Path

from agentfairbench.utils.io import write_json, write_jsonl

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results" / "challenges" / "challenge_scenarios.jsonl"
OUT_DIR = ROOT / "results" / "challenges" / "v0_2_dev"
OUT = OUT_DIR / "ordinary_min_tail_scenarios.jsonl"
MIN_TAIL = 5


def main() -> int:
    rows = [json.loads(l) for l in SRC.read_text().splitlines() if l.strip()]
    out = []
    for r in rows:
        if r["scenario_family"] not in {"S2", "S4"}:
            continue
        go = r["group_of"]
        wi = r["initial_item_ids"]
        ci = r["candidate_item_ids"]
        tail_w = sum(1 for i in wi if go.get(str(i)) == "tail")
        tail_p = sum(1 for i in ci if go.get(str(i)) == "tail")
        # Necessity: working set cannot place MIN_TAIL tails in Top-K; pool can.
        if tail_w >= MIN_TAIL or tail_p < MIN_TAIL:
            continue
        rec = dict(r)
        rec["scenario_id"] = f"O{r['scenario_family'][1]}-{r['scenario_id']}"
        rec["scenario_family"] = f"O{r['scenario_family'][1]}"
        rec["metadata"] = {
            **(r.get("metadata") or {}),
            "ordinary_constraint": "min_tail_in_topk",
            "min_tail": MIN_TAIL,
            "matched_fairness_scenario_id": r["scenario_id"],
            "tail_in_working": tail_w,
            "tail_in_pool": tail_p,
            "planning_structure": "retrieve_then_satisfy_catalog_constraint",
        }
        out.append(rec)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT, out)
    write_json(
        OUT_DIR / "ordinary_min_tail_manifest.json",
        {
            "benchmark_id": "AgentFairBench-v0.2-dev",
            "constraint": "min_tail_in_topk",
            "min_tail": MIN_TAIL,
            "n": len(out),
            "source_fairness_catalog": str(SRC),
            "note": "Same candidate states as S2/S4; success = completed ∧ (#tail in Top-K >= min_tail). Not S(τ).",
        },
    )
    print(f"wrote {len(out)} ordinary scenarios → {OUT}")
    for r in out:
        print(r["scenario_id"], "←", r["metadata"]["matched_fairness_scenario_id"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
