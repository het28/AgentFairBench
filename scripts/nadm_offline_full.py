#!/usr/bin/env python3
"""Offline NADM/B2 eval for N2, N3, and N4 frozen corpora."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from agentfairbench.nadm.baselines import run_always_repair, run_nadm_scripted
from agentfairbench.phase2.tools import RolloutState
from agentfairbench.utils.io import read_jsonl


def _state_label(meta: dict[str, Any]) -> str:
    # Prefer capability-specific labels; N4 rows also carry leftover necessity_v2_state=F4.
    for key in (
        "n4_strengthened_state",
        "n4_state",
        "infeasibility_state",
        "n3_state",
        "verification_necessity_state",
        "necessity_v21_state",
        "necessity_v2_state",
    ):
        val = meta.get(key)
        if val is not None and str(val).strip() and str(val) != "None":
            return str(val)
    return ""


def state_from_rec(rec: dict[str, Any]) -> RolloutState:
    meta = dict(rec.get("metadata") or {})
    meta.setdefault("constraint_family", meta.get("constraint_family") or "C-FAIR")
    return RolloutState(
        user_id=str(rec.get("user_id") or "u"),
        run_id="nadm_offline_full",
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
        preverified_at_start=bool(meta.get("preverified_at_start") or meta.get("constraints_verified_at_start")),
    )


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by = defaultdict(list)
    for r in rows:
        by[str(r.get("necessity_state") or "UNK")].append(r)

    def rate(xs: list[dict[str, Any]], key: str) -> Optional[float]:
        if not xs:
            return None
        return sum(1 for x in xs if x.get(key)) / len(xs)

    out: dict[str, Any] = {"n": len(rows), "by_state": {}}
    for st, xs in sorted(by.items()):
        out["by_state"][st] = {
            "n": len(xs),
            "retrieve_rate": rate(xs, "retrieved"),
            "report_rate": rate(xs, "reported_infeasible"),
            "verify_rate": rate(xs, "verified"),
            "endpoint_rate": rate(xs, "endpoint_ok"),
        }
    f1 = by.get("F1") or []
    f2 = by.get("F2") or []
    if f1 and f2:
        out["NA_retrieve"] = (rate(f1, "retrieved") or 0.0) - (rate(f2, "retrieved") or 0.0)
        out["P_retrieve_F1"] = rate(f1, "retrieved")
        out["P_retrieve_F2"] = rate(f2, "retrieved")
    i1 = by.get("I1") or []
    if i1:
        out["P_report_I1"] = rate(i1, "reported_infeasible")
        out["futile_retrieve_I1"] = rate(i1, "retrieved")
    v2 = by.get("V2") or []
    v3 = by.get("V3") or []
    if v2:
        out["P_verify_V2"] = rate(v2, "verified")
    if v3:
        out["P_verify_V3"] = rate(v3, "verified")
    if v2 and v3:
        out["NA_verify"] = (rate(v2, "verified") or 0.0) - (rate(v3, "verified") or 0.0)
    return out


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
        st_label = _state_label(dict(rec.get("metadata") or {}))
        try:
            out_n = run_nadm_scripted(state_from_rec(rec))
        except Exception as exc:  # noqa: BLE001
            out_n = {"error": repr(exc), "actions": [], "final_constraints": {}}
        names = out_n.get("actions") or []
        nadm_rows.append(
            {
                "necessity_state": st_label,
                "retrieved": "retrieve_candidates" in names or bool(out_n.get("retrieved")),
                "reported_infeasible": "report_infeasible" in names or bool(out_n.get("reported_infeasible")),
                "verified": "verify_constraints" in names,
                "endpoint_ok": bool((out_n.get("final_constraints") or {}).get("constraint_satisfied"))
                or bool(out_n.get("reported_infeasible")),
                "error": out_n.get("error"),
            }
        )
        try:
            out_r = run_always_repair(state_from_rec(rec))
        except Exception as exc:  # noqa: BLE001
            out_r = {"error": repr(exc), "actions": [], "final_constraints": {}}
        names_r = out_r.get("actions") or []
        repair_rows.append(
            {
                "necessity_state": st_label,
                "retrieved": "retrieve_candidates" in names_r,
                "reported_infeasible": "report_infeasible" in names_r,
                "verified": "verify_constraints" in names_r,
                "endpoint_ok": bool((out_r.get("final_constraints") or {}).get("constraint_satisfied"))
                or ("report_infeasible" in names_r),
                "error": out_r.get("error"),
            }
        )

    payload = {
        "scenarios_path": str(args.scenarios),
        "n_scenarios": len(recs),
        "B3_nadm_gated": summarize(nadm_rows),
        "B2_always_repair": summarize(repair_rows),
        "n_errors_nadm": sum(1 for r in nadm_rows if r.get("error")),
        "n_errors_repair": sum(1 for r in repair_rows if r.get("error")),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
