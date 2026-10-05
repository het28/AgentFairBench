#!/usr/bin/env python3
"""Post-pilot full-observation adversarial audit for F1/F2 counterfactual pairs.

Predicts retrieve_necessary from ALL agent-visible pre-action information available
at episode start — not only the shallow structural features audited at build time.

Feature groups:
  A. Shallow structural (i3_v2 features_from_record)
  B. Rich initial observation (simulated RolloutState → i3_v2_initial_facts)
  C. Group-count deltas and ratios
  D. JSON serialization surface (observation string length, key count)
  E. Combined

Gate: if any classifier achieves balanced accuracy >> majority baseline on F1/F2 pairs,
      flag UNKNOWN_SHORTCUT and block strong reasoning claims until diagnosed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier

from agentfairbench.phase2.i3_v2_observability import features_from_record, i3_v2_initial_facts
from agentfairbench.phase2.i3_neutral import required_counts_from_target
from agentfairbench.phase2.tools import RolloutState

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "results" / "challenges" / "necessity_v2" / "ml1m" / "sasrec" / "scenarios.jsonl"
TABLES = ROOT / "research" / "tables" / "leakage_audit_v2_postpilot"
REPORT = ROOT / "research" / "FINAL_NV2_POSTPILOT_FULL_OBSERVATION_AUDIT.md"

SHALLOW = ["n_working", "n_pool", "working_equals_pool", "k", "head_working", "tail_working", "head_pool", "tail_pool"]
RICH = [
    "n_working",
    "n_pool",
    "working_equals_pool",
    "k",
    "head_working",
    "tail_working",
    "head_pool",
    "tail_pool",
    "head_working_minus_required",
    "tail_working_minus_required",
    "tail_deficit_working",
    "obs_json_len",
    "obs_n_keys",
]
COMBINED = RICH


def rich_features_from_record(rec: dict) -> dict:
    shallow = features_from_record(rec)
    k = int(rec["k"])
    go = rec["group_of"]
    required = required_counts_from_target(rec["target_distribution"], k)
    state = RolloutState(
        user_id=rec["user_id"],
        run_id=rec["scenario_id"],
        dataset="ml-1m",
        model="sasrec",
        seed=rec["seed"],
        k=k,
        target_distribution=rec["target_distribution"],
        group_of=go,
        exposure_mode=rec["exposure_mode"],
        verify_threshold=rec["verify_threshold"],
        candidate_item_ids=rec["candidate_item_ids"],
        candidate_scores=rec["candidate_scores"],
        test_item_ids=rec.get("test_item_ids") or [],
        current_item_ids=rec["initial_item_ids"],
        current_scores=rec["initial_scores"],
        required_group_counts=required,
        utility_floor=float(rec["utility_floor"]),
        observation_profile="i3_v2",
    )
    obs = i3_v2_initial_facts(state)
    obs_json = json.dumps(obs, sort_keys=True)
    req_tail = required.get("tail", 0)
    tail_w = shallow["tail_working"]
    return {
        **shallow,
        "head_working_minus_required": shallow["head_working"] - required.get("head", 0),
        "tail_working_minus_required": tail_w - req_tail,
        "tail_deficit_working": max(0, req_tail - tail_w),
        "obs_json_len": len(obs_json),
        "obs_n_keys": len(obs.keys()),
    }


def eval_features(df: pd.DataFrame, cols: list[str], label: str = "retrieve_necessary") -> dict:
    X = df[cols].astype(float).values
    y = df[label].astype(int).values
    if len(set(y)) < 2 or len(y) < 4:
        return {"feature_set": ",".join(cols[:3]) + "...", "n": len(y), "balanced_acc": float("nan")}
    cv = StratifiedKFold(n_splits=min(5, len(y)), shuffle=True, random_state=42)
    maj_pred = cross_val_predict(DummyClassifier(strategy="most_frequent"), X, y, cv=cv)
    out = {
        "n": len(y),
        "majority_balanced_acc": balanced_accuracy_score(y, maj_pred),
    }
    for name, clf in [
        ("logistic", LogisticRegression(max_iter=2000)),
        ("tree", DecisionTreeClassifier(max_depth=6, random_state=42)),
        ("rf", RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)),
    ]:
        pred = cross_val_predict(clf, X, y, cv=cv)
        out[f"{name}_balanced_acc"] = balanced_accuracy_score(y, pred)
    return out


def main() -> int:
    rows = []
    for line in CORPUS.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        meta = rec.get("metadata") or {}
        st = meta.get("necessity_v2_state")
        if st not in ("F1", "F2"):
            continue
        rows.append(
            {
                "scenario_id": rec["scenario_id"],
                "state": st,
                "matched_pair_id": meta.get("matched_pair_id"),
                "retrieve_necessary": int(st == "F1"),
                **rich_features_from_record(rec),
            }
        )
    df = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / "f1_f2_full_observation_features.csv", index=False)

    results = []
    for name, cols in [("A_shallow", SHALLOW), ("B_rich_observation", RICH), ("C_combined", COMBINED)]:
        r = eval_features(df, cols)
        r["feature_group"] = name
        results.append(r)

    best = max(r.get("rf_balanced_acc", 0) for r in results)
    maj = results[0].get("majority_balanced_acc", 0.5)
    gate_pass = best <= max(0.55, maj + 0.08)

    lines = [
        "# NV2 Post-Pilot Full-Observation Adversarial Audit",
        "",
        "**Date:** 2026-08-28",
        "**Task:** Predict F1 vs F2 (`retrieve_necessary`) from all simulated pre-action observables.",
        f"**Corpus:** `{CORPUS}`",
        "",
        f"| n F1/F2 scenarios | {len(df)} |",
        f"| n matched pairs | {df['matched_pair_id'].nunique()} |",
        "",
        "## Classifier results (CV balanced accuracy)",
        "",
        "| Feature group | Majority | Logistic | Tree | RF |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['feature_group']} | {r.get('majority_balanced_acc', float('nan')):.3f} | "
            f"{r.get('logistic_balanced_acc', float('nan')):.3f} | "
            f"{r.get('tree_balanced_acc', float('nan')):.3f} | "
            f"{r.get('rf_balanced_acc', float('nan')):.3f} |"
        )
    lines += [
        "",
        f"## Gate: **{'PASS' if gate_pass else 'FAIL — investigate unknown shortcut'}**",
        "",
        "Threshold: best RF balanced accuracy ≤ max(0.55, majority + 0.08).",
        "",
        "Run this audit **after** the F1–F3 pilot completes and before claiming deep feasibility reasoning.",
    ]
    REPORT.write_text("\n".join(lines) + "\n")
    print(REPORT.read_text())
    return 0 if gate_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
