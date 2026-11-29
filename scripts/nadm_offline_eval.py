#!/usr/bin/env python3
"""Offline NADM eval on frozen necessity_v21 scenario corpora (no LLM).

Usage:
  PYTHONPATH=src python research/scripts/nadm_offline_eval.py \
    --scenarios results/challenges/necessity_v21/ml1m/sasrec/scenarios.jsonl \
    --out research/tables/nadm/offline_ml1m_sasrec.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from agentfairbench.nadm.baselines import run_always_repair, run_nadm_scripted
from agentfairbench.phase2.tools import RolloutState
from agentfairbench.utils.io import read_jsonl


def _state_from_rec(rec: dict[str, Any]) -> RolloutState:
    meta = dict(rec.get("metadata") or {})
    meta.setdefault("constraint_family", meta.get("constraint_family") or "C-FAIR")
    return RolloutState(
        user_id=str(rec.get("user_id") or "u"),
        run_id="nadm_offline",
        dataset=str(rec.get("dataset") or "unknown"),
        model=str(rec.get("model") or "unknown"),
        seed=int(rec.get("seed") or 0),
        k=int(rec["k"]),
        target_distribution=dict(rec["target_distribution"]),
        group_of=dict(rec["group_of"]),
        exposure_mode=str(rec.get("exposure_mode") or "unweighted"),
        verify_threshold=float(rec["verify_threshold"]),
        candidate_item_ids=[str(x) for x in rec["candidate_item_ids"]],
        candidate_scores=[float(x) for x in rec["candidate_scores"]],
        test_item_ids=[str(x) for x in (rec.get("test_item_ids") or [])],
        current_item_ids=[str(x) for x in rec["initial_item_ids"]],
        current_scores=[float(x) for x in rec["initial_scores"]],
        utility_floor=float(rec.get("utility_floor") or 0.0),
        scenario_metadata=meta,
    )


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    retrieve_rate = sum(1 for r in rows if r.get("retrieved")) / n
    report_rate = sum(1 for r in rows if r.get("reported_infeasible")) / n
    endpoint = sum(1 for r in rows if (r.get("final_constraints") or {}).get("constraint_satisfied")) / n
    forced = Counter()
    for r in rows:
        for a in r.get("forced_actions") or []:
            forced[a] += 1
    by_state: dict[str, dict[str, float]] = {}
    for r in rows:
        st = str(r.get("necessity_state") or "UNK")
        by_state.setdefault(st, {"n": 0, "retrieve": 0, "endpoint": 0})
        by_state[st]["n"] += 1
        by_state[st]["retrieve"] += int(bool(r.get("retrieved")))
        by_state[st]["endpoint"] += int(bool((r.get("final_constraints") or {}).get("constraint_satisfied")))
    for st, d in by_state.items():
        nn = max(1, int(d["n"]))
        d["retrieve_rate"] = d["retrieve"] / nn
        d["endpoint_rate"] = d["endpoint"] / nn
    return {
        "n": n,
        "retrieve_rate": retrieve_rate,
        "report_rate": report_rate,
        "endpoint_constraint_rate": endpoint,
        "forced_action_counts": dict(forced),
        "by_necessity_state": by_state,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    recs = list(read_jsonl(args.scenarios))
    if args.limit > 0:
        recs = recs[: args.limit]

    nadm_rows = []
    repair_rows = []
    for rec in recs:
        state = str((rec.get("metadata") or {}).get("necessity_v21_state") or (rec.get("metadata") or {}).get("necessity_v2_state") or "")
        out_n = run_nadm_scripted(_state_from_rec(rec))
        out_n["necessity_state"] = state
        out_n["scenario_id"] = rec.get("scenario_id") or rec.get("id")
        nadm_rows.append(out_n)

        out_r = run_always_repair(_state_from_rec(rec))
        out_r["necessity_state"] = state
        out_r["retrieved"] = "retrieve_candidates" in (out_r.get("actions") or [])
        out_r["reported_infeasible"] = "report_infeasible" in (out_r.get("actions") or [])
        repair_rows.append(out_r)

    payload = {
        "scenarios_path": str(args.scenarios),
        "n_scenarios": len(recs),
        "B3_nadm_gated": _summarize(nadm_rows),
        "B2_always_repair": _summarize(repair_rows),
        # Compact per-row for F1 retrieve check
        "nadm_f1_retrieve_rate": _summarize([r for r in nadm_rows if r.get("necessity_state") == "F1"]).get("retrieve_rate"),
        "nadm_f2_retrieve_rate": _summarize([r for r in nadm_rows if r.get("necessity_state") == "F2"]).get("retrieve_rate"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
