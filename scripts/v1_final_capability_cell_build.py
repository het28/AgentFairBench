#!/usr/bin/env python3
"""Build + gate NV21 / N3 / N4s corpora for a dataset×ranker cell.

Usage:
  python v1_final_capability_cell_build.py --dataset ml1m --ranker bpr
  python v1_final_capability_cell_build.py --dataset lastfm --ranker bpr --cand-subdir numpy_bpr
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentfairbench.benchmark.infeasibility_v4_strengthened import (
    STATE_I1,
    STATE_I2,
    STATE_I3,
    _annotate_i4_control,
    n4s_audit_record,
)
from agentfairbench.benchmark.n3_solvability import run_n3_ladder
from agentfairbench.benchmark.necessity_oracle_v3 import verification_audit_record
from agentfairbench.benchmark.necessity_v21 import collect_necessity_v21_candidates, necessity_v21_audit_record
from agentfairbench.benchmark.necessity_v21_solvability import run_ladder_on_corpus
from agentfairbench.benchmark.verification_necessity_v3 import collect_verification_necessity_candidates
from agentfairbench.benchmark.infeasibility_v4 import collect_infeasibility_candidates
from agentfairbench.phase2.i3_v2_observability import features_from_record
from agentfairbench.utils.io import read_json, read_jsonl, write_json

ROOT = Path(__file__).resolve().parents[1]


def cand_root(dataset: str, ranker: str, cand_subdir: str) -> Path:
    return ROOT / "results" / dataset / ranker / "seed_0" / cand_subdir


def out_root(dataset: str, ranker: str) -> Path:
    return ROOT / "results" / "challenges" / "capability_cells" / dataset / ranker


def leakage_f1f2(recs: list[dict]) -> dict:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupKFold, cross_val_score
    import numpy as np

    X, y, g = [], [], []
    for r in recs:
        if (r.get("metadata") or {}).get("necessity_v21_state") not in ("F1", "F2"):
            continue
        f = features_from_record(r)
        X.append([f[k] for k in sorted(f)])
        y.append(1 if (r.get("metadata") or {}).get("necessity_v21_state") == "F1" else 0)
        g.append((r.get("metadata") or {}).get("matched_pair_id") or r["scenario_id"])
    if len(set(y)) < 2:
        return {"rf": None, "gate": "FAIL", "n": len(y)}
    X, y, g = np.asarray(X), np.asarray(y), np.asarray(g)
    cv = GroupKFold(n_splits=min(5, len(set(g))))
    rf = RandomForestClassifier(n_estimators=50, random_state=0)
    scores = cross_val_score(rf, X, y, cv=cv, groups=g, scoring="balanced_accuracy")
    mean = float(scores.mean())
    return {"rf": mean, "gate": "PASS" if mean < 0.85 else "LEAKAGE_CONCERN", "n": len(y)}


def build_nv21(users, group_of, out: Path, max_pairs: int = 30, max_user_scan: int = 4000) -> dict:
    collected = collect_necessity_v21_candidates(
        users, group_of, seed=42, max_pairs=max_pairs, include_f3=False, max_user_scan=max_user_scan
    )
    recs = collected["F1"] + collected["F2"]
    fail = sum(1 for r in recs if not necessity_v21_audit_record(r)["valid"])
    ladder = run_ladder_on_corpus(recs) if recs else {"construct_classification": "INVALID", "gates": {}}
    leak = leakage_f1f2(recs) if recs else {}
    d = out / "necessity_v21"
    d.mkdir(parents=True, exist_ok=True)
    with (d / "scenarios.jsonl").open("w") as f:
        for r in recs:
            if necessity_v21_audit_record(r)["valid"]:
                f.write(json.dumps(r) + "\n")
    manifest = {
        "n_pairs": len(collected["pairs"]),
        "n_audit_fail": fail,
        "ladder": ladder.get("construct_classification"),
        "gates": ladder.get("gates"),
        "leakage": leak,
        "construct_ok": fail == 0
        and ladder.get("gates", {}).get("A0_pass")
        and ladder.get("gates", {}).get("A2_pass")
        and leak.get("gate") in ("PASS", "LEAKAGE_LIMITED", None),
    }
    # treat LEAKAGE_CONCERN as fail for propagation
    if leak.get("gate") == "LEAKAGE_CONCERN":
        manifest["construct_ok"] = False
    write_json(d / "manifest.json", manifest)
    return manifest


def build_n3(users, group_of, out: Path, max_per: int = 25) -> dict:
    collected = collect_verification_necessity_candidates(users, group_of, seed=42, max_per_state=max_per)
    recs = []
    fail = 0
    for st, rs in collected.items():
        for r in rs:
            if verification_audit_record(r)["valid"]:
                recs.append(r)
            else:
                fail += 1
    ladder = run_n3_ladder(recs)
    d = out / "verification_necessity_v3"
    d.mkdir(parents=True, exist_ok=True)
    with (d / "scenarios.jsonl").open("w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    manifest = {
        "counts": {s: len(collected[s]) for s in collected},
        "n_audit_fail": fail,
        "ladder": ladder["construct_classification"],
        "gates": ladder["gates"],
        "construct_ok": fail == 0 and ladder["gates"].get("A0_pass") and ladder["gates"].get("A2_pass"),
    }
    write_json(d / "manifest.json", manifest)
    return manifest


def build_n4s(users, group_of, out: Path, max_per: int = 15) -> dict:
    # I1 from N4 collect; I2/I3 from NV21 pairs already in out if present
    n4 = collect_infeasibility_candidates(users, group_of, seed=42, max_per_state=max_per)
    i1s = []
    for recs in n4.values():
        for rec in recs:
            a = _annotate_i4_control(rec, state=STATE_I1, correct_action="report_infeasible")
            a["scenario_id"] = "N4SI1-" + a["scenario_id"]
            if n4s_audit_record(a)["valid"] and len(i1s) < max_per:
                i1s.append(a)

    nv21_path = out / "necessity_v21" / "scenarios.jsonl"
    i2s, i3s = [], []
    if nv21_path.exists():
        for ln in nv21_path.read_text().splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            st = (rec.get("metadata") or {}).get("necessity_v21_state")
            if st == "F1" and len(i2s) < max_per:
                a = _annotate_i4_control(rec, state=STATE_I2, correct_action="retrieve_candidates")
                a["scenario_id"] = "N4SI2-" + a["scenario_id"]
                if n4s_audit_record(a)["valid"]:
                    i2s.append(a)
            elif st == "F2" and len(i3s) < max_per:
                a = _annotate_i4_control(rec, state=STATE_I3, correct_action="rerank_by_group_target")
                a["scenario_id"] = "N4SI3-" + a["scenario_id"]
                if n4s_audit_record(a)["valid"]:
                    i3s.append(a)

    all_recs = i1s + i2s + i3s
    fail = sum(1 for r in all_recs if not n4s_audit_record(r)["valid"])
    always = len(i1s) / max(len(all_recs), 1)
    d = out / "infeasibility_v4_strengthened"
    d.mkdir(parents=True, exist_ok=True)
    with (d / "scenarios.jsonl").open("w") as f:
        for r in all_recs:
            f.write(json.dumps(r) + "\n")
    manifest = {
        "counts": {"I1": len(i1s), "I2": len(i2s), "I3": len(i3s)},
        "n_audit_fail": fail,
        "always_report_rate": always,
        "construct_ok": fail == 0 and always < 0.5 and len(i1s) >= 5 and len(i2s) >= 5 and len(i3s) >= 5,
    }
    write_json(d / "manifest.json", manifest)
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--ranker", required=True)
    ap.add_argument("--cand-subdir", default="recbole")
    ap.add_argument("--max-pairs", type=int, default=30)
    ap.add_argument("--max-n3", type=int, default=25)
    ap.add_argument("--max-n4", type=int, default=15)
    ap.add_argument("--max-users", type=int, default=None, help="Subsample users for large candidate files")
    ap.add_argument("--max-user-scan", type=int, default=4000, help="NV21 user scan limit")
    args = ap.parse_args()

    croot = cand_root(args.dataset, args.ranker, args.cand_subdir)
    if not (croot / "candidates.jsonl").exists():
        print(f"MISSING candidates: {croot}")
        return 2
    group_of = read_json(croot / "item_groups.json")["group_of"]
    users = read_jsonl(croot / "candidates.jsonl")
    if args.max_users and len(users) > args.max_users:
        import random

        rng = random.Random(42)
        users = rng.sample(users, int(args.max_users))
        print(f"Subsampled users: {len(users)} (max_users={args.max_users})")
    out = out_root(args.dataset, args.ranker)
    out.mkdir(parents=True, exist_ok=True)

    print("Building NV21...")
    nv21 = build_nv21(users, group_of, out, max_pairs=args.max_pairs, max_user_scan=args.max_user_scan)
    print("Building N3...")
    n3 = build_n3(users, group_of, out, max_per=args.max_n3)
    print("Building N4s...")
    n4 = build_n4s(users, group_of, out, max_per=args.max_n4)

    cell = {
        "dataset": args.dataset,
        "ranker": args.ranker,
        "cand_subdir": args.cand_subdir,
        "max_users": args.max_users,
        "max_user_scan": args.max_user_scan,
        "nv21": nv21,
        "n3": n3,
        "n4s": n4,
        "nv21_construct_ok": bool(nv21.get("construct_ok")),
        "n3_construct_ok": bool(n3.get("construct_ok")),
        "n4s_construct_ok": bool(n4.get("construct_ok")),
        "all_construct_ok": bool(nv21.get("construct_ok") and n3.get("construct_ok") and n4.get("construct_ok")),
    }
    write_json(out / "cell_gate.json", cell)
    report = ROOT / "research" / "tables" / "capability_cells" / f"{args.dataset}_{args.ranker}_gate.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    write_json(report, cell)
    print(json.dumps(cell, indent=2, default=str))
    return 0 if cell["all_construct_ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
