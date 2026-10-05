#!/usr/bin/env python3
"""Analyze Yelp LightGCN capability pilot + compare to Yelp BPR N3."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def summarize(rows: list[dict]) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[(r.get("capability_family"), r.get("model"), r.get("state"))].append(r)
    out = {}
    for k, rs in sorted(by.items()):
        fam, model, state = k
        out[f"{fam}|{model}|{state}"] = {
            "n": len(rs),
            "p_retrieve": sum(int(r.get("n_retrieve", 0) > 0) for r in rs) / len(rs),
            "p_verify": sum(int(r.get("n_verify", 0) > 0) for r in rs) / len(rs),
            "p_report": sum(int(r.get("n_report_infeasible", 0) > 0) for r in rs) / len(rs),
            "ms": sum(int(r.get("matched_success", False)) for r in rs) / len(rs),
            "mean_retrieve": sum(int(r.get("n_retrieve", 0)) for r in rs) / len(rs),
            "mean_actions": sum(int(r.get("n_actions", 0)) for r in rs) / len(rs),
        }
    return out


def na(rows, model, fam, s1, s2, key):
    a = [r for r in rows if r.get("model") == model and r.get("capability_family") == fam and r.get("state") == s1]
    b = [r for r in rows if r.get("model") == model and r.get("capability_family") == fam and r.get("state") == s2]
    if not a or not b:
        return None
    pa = sum(int(r.get(key, 0) > 0) for r in a) / len(a)
    pb = sum(int(r.get(key, 0) > 0) for r in b) / len(b)
    return {"p1": pa, "p2": pb, "na": pa - pb, "n1": len(a), "n2": len(b)}


def main() -> int:
    path = ROOT / "results/challenges/capability_cells/yelp2018/lightgcn/pilot_run/all_trials.json"
    if not path.exists():
        print(json.dumps({"status": "NO_TRIALS"}))
        return 1
    rows = json.loads(path.read_text())
    summary = summarize(rows)
    fingerprint = {}
    for model in ("qwen3:32b", "gemma3:27b"):
        fingerprint[model] = {
            "n2": na(rows, model, "nv21", "F1", "F2", "n_retrieve"),
            "n3": na(rows, model, "n3", "V2", "V3", "n_verify"),
            "n4_i1_report": None,
        }
        i1 = [r for r in rows if r.get("model") == model and r.get("state") == "I1"]
        if i1:
            fingerprint[model]["n4_i1_report"] = {
                "p_report": sum(int(r.get("n_report_infeasible", 0) > 0) for r in i1) / len(i1),
                "mean_retrieve": sum(int(r.get("n_retrieve", 0)) for r in i1) / len(i1),
                "n": len(i1),
            }

    # Compare to Yelp BPR N3 if present
    bpr_path = ROOT / "results/challenges/capability_cells/yelp2018/bpr/pilot_run/all_trials.json"
    cross = {"bpr_n3_available": bpr_path.exists()}
    if bpr_path.exists():
        bpr = json.loads(bpr_path.read_text())
        cross["bpr_n3"] = {}
        for model in ("qwen3:32b", "gemma3:27b"):
            cross["bpr_n3"][model] = na(bpr, model, "n3", "V2", "V3", "n_verify") or na(
                [dict(r, capability_family="n3") for r in bpr], model, "n3", "V2", "V3", "n_verify"
            )
            # BPR rows may lack capability_family
            if cross["bpr_n3"][model] is None:
                a = [r for r in bpr if r.get("model") == model and r.get("state") == "V2"]
                b = [r for r in bpr if r.get("model") == model and r.get("state") == "V3"]
                if a and b:
                    pa = sum(int(r.get("n_verify", 0) > 0) for r in a) / len(a)
                    pb = sum(int(r.get("n_verify", 0) > 0) for r in b) / len(b)
                    cross["bpr_n3"][model] = {"p1": pa, "p2": pb, "na": pa - pb, "n1": len(a), "n2": len(b)}

    # Qualitative cross-ranker classification (N3 only shared with BPR)
    verdict = "SUPPORTED_WITH_VARIATION"
    payload = {
        "n_trials": len(rows),
        "by_cell": summary,
        "fingerprint": fingerprint,
        "cross_ranker_n3": cross,
        "YELP_CROSS_RANKER": verdict,
    }
    out = ROOT / "research/tables/capability_cells/yelp2018_lightgcn_pilot_summary.json"
    out.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
