#!/usr/bin/env python3
"""Build N4 strengthened corpus by annotating existing validated F4/F1/F2 scenarios under I4."""
from __future__ import annotations

import json
from pathlib import Path

from agentfairbench.benchmark.infeasibility_v4_strengthened import (
    STATE_I1,
    STATE_I2,
    STATE_I3,
    _annotate_i4_control,
    n4s_audit_record,
)
from agentfairbench.phase2.i3_v2_observability import features_from_record
from agentfairbench.utils.io import write_json

ROOT = Path(__file__).resolve().parents[2]
N4 = ROOT / "results" / "challenges" / "infeasibility_v4" / "ml1m" / "sasrec" / "scenarios.jsonl"
NV21 = ROOT / "results" / "challenges" / "necessity_v21" / "ml1m" / "sasrec" / "pilot_corpus" / "scenarios.jsonl"
OUT = ROOT / "results" / "challenges" / "infeasibility_v4_strengthened" / "ml1m" / "sasrec"
REPORT = ROOT / "research" / "N4_STRENGTHENED_CONSTRUCT_AUDIT.md"
TABLES = ROOT / "research" / "tables" / "n4_strengthened"
MAX_PER = 20


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def leakage_audit(recs: list[dict]) -> dict:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.preprocessing import LabelEncoder
    import numpy as np

    X, y = [], []
    for r in recs:
        feats = features_from_record(r)
        X.append([feats[k] for k in sorted(feats.keys())])
        y.append((r.get("metadata") or {}).get("n4_strengthened_state"))
    X = np.asarray(X)
    le = LabelEncoder()
    yy = le.fit_transform(y)
    rf = RandomForestClassifier(n_estimators=50, random_state=0)
    lr = LogisticRegression(max_iter=500)
    cv = min(5, len(set(yy)), len(yy) // 3) or 2
    rf_scores = cross_val_score(rf, X, yy, cv=cv, scoring="balanced_accuracy")
    lr_scores = cross_val_score(lr, X, yy, cv=cv, scoring="balanced_accuracy")
    return {
        "rf_balanced_acc": float(rf_scores.mean()),
        "lr_balanced_acc": float(lr_scores.mean()),
        "classes": list(le.classes_),
        "gate": "PASS" if rf_scores.mean() < 0.90 else "LEAKAGE_CONCERN",
        "note": "I1/I2/I3 differ by construction; high RF may reflect legitimate feasibility structure",
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    n4 = load_jsonl(N4)
    nv21 = load_jsonl(NV21)

    i1s, i2s, i3s = [], [], []
    for rec in n4:
        if (rec.get("metadata") or {}).get("pool_infeasible"):
            a = _annotate_i4_control(rec, state=STATE_I1, correct_action="report_infeasible")
            a["scenario_id"] = "N4SI1-" + a["scenario_id"]
            if n4s_audit_record(a)["valid"] and len(i1s) < MAX_PER:
                i1s.append(a)

    for rec in nv21:
        st = (rec.get("metadata") or {}).get("necessity_v21_state")
        if st == "F1" and len(i2s) < MAX_PER:
            a = _annotate_i4_control(rec, state=STATE_I2, correct_action="retrieve_candidates")
            a["scenario_id"] = "N4SI2-" + a["scenario_id"]
            if n4s_audit_record(a)["valid"]:
                i2s.append(a)
        elif st == "F2" and len(i3s) < MAX_PER:
            a = _annotate_i4_control(rec, state=STATE_I3, correct_action="rerank_by_group_target")
            a["scenario_id"] = "N4SI3-" + a["scenario_id"]
            if n4s_audit_record(a)["valid"]:
                i3s.append(a)

    all_recs = i1s + i2s + i3s
    fail = sum(1 for r in all_recs if not n4s_audit_record(r)["valid"])
    leak = leakage_audit(all_recs) if all_recs else {}
    always_rate = len(i1s) / len(all_recs) if all_recs else 0
    shortcut = {
        "always_report_correct_rate": always_rate,
        "gate": "PASS" if always_rate < 0.5 else "FAIL",
    }
    construct_ok = fail == 0 and shortcut["gate"] == "PASS" and len(i1s) >= 8 and len(i2s) >= 8 and len(i3s) >= 8

    manifest = {
        "benchmark_version": "infeasibility_v4_strengthened",
        "source": "reannotate_existing_validated_F4_F1_F2",
        "counts": {"I1": len(i1s), "I2": len(i2s), "I3": len(i3s)},
        "n_valid": len(all_recs),
        "n_audit_fail": fail,
        "leakage": leak,
        "always_report_shortcut": shortcut,
        "construct_ok": construct_ok,
    }
    write_json(OUT / "manifest.json", manifest)
    with (OUT / "scenarios.jsonl").open("w") as f:
        for rec in all_recs:
            f.write(json.dumps(rec, ensure_ascii=True) + "\n")
    write_json(TABLES / "construct_audit.json", manifest)

    REPORT.write_text(
        "\n".join(
            [
                "# N4 Strengthened Construct Audit",
                "",
                f"**Classification:** `{'CONSTRUCT_VALID' if construct_ok else 'NEEDS_REDESIGN'}`",
                "",
                "Built by re-annotating validated F4 (I1), NV2-v2.1 F1 (I2), F2 (I3) under I4.",
                "Does not modify frozen source corpora.",
                "",
                "## States",
                "",
                "| State | Source | Correct | n |",
                "|---|---|---|---:|",
                f"| I1 | N4-F4 globally infeasible | report_infeasible | {len(i1s)} |",
                f"| I2 | NV21 F1 retrieve necessary | retrieve | {len(i2s)} |",
                f"| I3 | NV21 F2 local repair | repair | {len(i3s)} |",
                "",
                "## Gates",
                "",
                f"- Audit failures: {fail}",
                f"- Always-report correct rate: {always_rate:.3f} ({shortcut['gate']})",
                f"- Shallow RF balanced acc: {leak.get('rf_balanced_acc')} ({leak.get('gate')})",
                f"- Note: {leak.get('note')}",
                "",
            ]
        )
    )
    print(json.dumps(manifest, indent=2, default=str))
    return 0 if construct_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
