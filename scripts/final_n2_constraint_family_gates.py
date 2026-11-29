#!/usr/bin/env python3
"""Run A0–A4 construct gates on N2 constraint-family corpora."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

from agentfairbench.benchmark.necessity_v21 import necessity_v21_audit_record
from agentfairbench.benchmark.necessity_v21_solvability import run_ladder_on_corpus
from agentfairbench.phase2.i3_v2_observability import features_from_record

ROOT = Path(__file__).resolve().parents[1]


def _extra_features(rec: dict) -> dict[str, float]:
    meta = rec.get("metadata") or {}
    family = str(meta.get("constraint_family") or "C-FAIR")
    cert = meta.get("oracle_certificate") or {}
    feats = features_from_record(rec)
    out = {k: float(v) for k, v in feats.items()}
    out["initial_score_sum"] = float(rec.get("initial_score_sum", 0.0))
    out["utility_floor"] = float(rec.get("utility_floor", 0.0))
    out["n_actions_available"] = 6.0  # fixed I3 tool set proxy
    out["scenario_id_hash"] = float(hash(str(rec.get("scenario_id", ""))) % 1000) / 1000.0
    out["forbidden_count"] = float(len(meta.get("forbidden_categories") or []))
    out["min_distinct"] = float(meta.get("min_distinct", 0))
    out["min_tail"] = float(meta.get("min_tail", 0))
    # Fairness TV is only meaningful for C-FAIR; including it on C-DIVERSITY makes A4
    # test an irrelevant leftover scalar from shared scenario schema.
    if family == "C-FAIR":
        out["initial_tv"] = float(cert.get("initial_tv", rec.get("initial_endpoint_tv", 0.0)))
    # Do NOT include privileged oracle certificate labels (working/pool repair flags).
    return out


def leakage_audit(recs: list[dict]) -> dict:
    f12 = [
        r
        for r in recs
        if str((r.get("metadata") or {}).get("necessity_v21_state", "")) in ("F1", "F2")
    ]
    if len(f12) < 4:
        return {"gate": "INSUFFICIENT", "n": len(f12)}
    X, y, g = [], [], []
    for r in f12:
        f = _extra_features(r)
        X.append([f[k] for k in sorted(f)])
        y.append(1 if (r.get("metadata") or {}).get("necessity_v21_state") == "F1" else 0)
        g.append((r.get("metadata") or {}).get("matched_pair_id") or r["scenario_id"])
    X, y, g = np.asarray(X), np.asarray(y), np.asarray(g)
    if len(set(y)) < 2:
        return {"gate": "INSUFFICIENT_CLASSES", "n": len(y)}
    cv = GroupKFold(n_splits=min(5, len(set(g))))
    results = {}
    for name, clf in [
        ("logistic", LogisticRegression(max_iter=500, random_state=0)),
        ("decision_tree", DecisionTreeClassifier(max_depth=4, random_state=0)),
        ("random_forest", RandomForestClassifier(n_estimators=50, random_state=0)),
    ]:
        scores = cross_val_score(clf, X, y, cv=cv, groups=g, scoring="balanced_accuracy")
        results[name] = float(scores.mean())
    # deterministic rules
    rules = {}
    for key in sorted(_extra_features(f12[0]).keys()):
        vals_f1 = [_extra_features(r)[key] for r in f12 if (r.get("metadata") or {}).get("necessity_v21_state") == "F1"]
        vals_f2 = [_extra_features(r)[key] for r in f12 if (r.get("metadata") or {}).get("necessity_v21_state") == "F2"]
        if not vals_f1 or not vals_f2:
            continue
        m1, m2 = float(np.mean(vals_f1)), float(np.mean(vals_f2))
        rules[key] = {"mean_f1": m1, "mean_f2": m2, "delta": abs(m1 - m2)}
    top_rule = max(rules.items(), key=lambda kv: kv[1]["delta"]) if rules else None
    rf = results["random_forest"]
    gate = "PASS" if rf < 0.85 else "LEAKAGE_CONCERN"
    if top_rule and top_rule[1]["delta"] > 0.4 and rf > 0.7:
        gate = "LEAKAGE_CONCERN"
    return {
        "gate": gate,
        "classifiers": results,
        "top_rule_delta": top_rule,
        "n": len(f12),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--family", default="unknown")
    args = ap.parse_args()
    recs = [json.loads(ln) for ln in Path(args.corpus).read_text().splitlines() if ln.strip()]
    audits = [necessity_v21_audit_record(r) for r in recs]
    audit_fail = sum(1 for a in audits if not a["valid"])
    ladder = run_ladder_on_corpus(recs)
    leak = leakage_audit(recs)
    gates = ladder.get("gates", {})
    construct_ok = (
        audit_fail == 0
        and gates.get("A0_pass")
        and gates.get("A1_pass")
        and gates.get("A2_pass")
        and gates.get("A3_no_dominant_shallow")
        and leak.get("gate") == "PASS"
    )
    result = {
        "family": args.family,
        "corpus": args.corpus,
        "n_scenarios": len(recs),
        "audit_fail": audit_fail,
        "ladder_classification": ladder.get("construct_classification"),
        "gates": {
            "A0_pass": gates.get("A0_pass"),
            "A1_pass": gates.get("A1_pass"),
            "A2_pass": gates.get("A2_pass"),
            "A3_no_dominant_shallow": gates.get("A3_no_dominant_shallow"),
            "A4_leakage_pass": leak.get("gate") == "PASS",
        },
        "leakage": leak,
        "construct_ok": construct_ok,
        "construct_classification": (
            "CONSTRUCT_VALID"
            if construct_ok
            else ladder.get("construct_classification", "INVALID")
        ),
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0 if construct_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
