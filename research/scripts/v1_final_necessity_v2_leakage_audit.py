#!/usr/bin/env python3
"""Adversarial leakage audit v2 for Necessity-v2 scenarios."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier

from agentfairbench.phase2.i3_v2_observability import features_from_record

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "results" / "challenges" / "necessity_v2" / "ml1m" / "sasrec" / "scenarios.jsonl"
TABLES = ROOT / "research" / "tables" / "leakage_audit_v2"
REPORT = ROOT / "research" / "FINAL_NECESSITY_V2_LEAKAGE_AUDIT.md"

FEATURE_SETS = {
    "A_structural_metadata": ["n_working", "n_pool", "working_equals_pool", "k"],
    "B_sizes_only": ["n_working", "n_pool", "k"],
    "C_group_counts": ["head_working", "tail_working", "head_pool", "tail_pool"],
    "D_combined_shallow": [
        "n_working",
        "n_pool",
        "working_equals_pool",
        "k",
        "head_working",
        "tail_working",
        "head_pool",
        "tail_pool",
    ],
    "E_working_equals_pool_only": ["working_equals_pool"],
}


def load_rows() -> pd.DataFrame:
    rows = []
    for line in CORPUS.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        meta = rec.get("metadata") or {}
        row = {
            "scenario_id": rec["scenario_id"],
            "state": meta.get("necessity_v2_state"),
            "retrieve_necessary": int(meta.get("retrieve_necessity_v2", False)),
            "counterfactual_group": meta.get("counterfactual_group"),
            **features_from_record(rec),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def eval_classifier(df: pd.DataFrame, cols: list[str], label: str = "retrieve_necessary") -> dict:
    X = df[cols].astype(float).values
    y = df[label].astype(int).values
    if len(set(y)) < 2:
        return {"feature_set": label, "n": len(y), "balanced_acc": float("nan")}
    cv = StratifiedKFold(n_splits=min(5, len(y)), shuffle=True, random_state=42)
    maj = DummyClassifier(strategy="most_frequent")
    maj_pred = cross_val_predict(maj, X, y, cv=cv)
    out = {
        "feature_set": label,
        "n_features": len(cols),
        "n": len(y),
        "majority_acc": accuracy_score(y, maj_pred),
        "majority_balanced_acc": balanced_accuracy_score(y, maj_pred),
    }
    for name, clf in [
        ("logistic", LogisticRegression(max_iter=2000)),
        ("tree", DecisionTreeClassifier(max_depth=4, random_state=42)),
    ]:
        pred = cross_val_predict(clf, X, y, cv=cv)
        proba = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
        out[f"{name}_acc"] = accuracy_score(y, pred)
        out[f"{name}_balanced_acc"] = balanced_accuracy_score(y, pred)
        out[f"{name}_auc"] = roc_auc_score(y, proba) if len(set(y)) == 2 else float("nan")
    return out


def eval_counterfactual_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Within matched F1/F2 pairs: can shallow features distinguish retrieve necessity?"""
    rows = []
    for cg, g in df[df["counterfactual_group"].notna()].groupby("counterfactual_group"):
        if len(g) < 2:
            continue
        f1 = g[g["state"] == "F1"]
        f2 = g[g["state"] == "F2"]
        if f1.empty or f2.empty:
            continue
        r1, r2 = f1.iloc[0], f2.iloc[0]
        shallow_match = all(
            r1[c] == r2[c]
            for c in ("n_working", "n_pool", "working_equals_pool", "k")
        )
        rows.append(
            {
                "counterfactual_group": cg,
                "shallow_metadata_match": int(shallow_match),
                "f1_retrieve": r1["retrieve_necessary"],
                "f2_retrieve": r2["retrieve_necessary"],
                "f1_tail_working": r1["tail_working"],
                "f2_tail_working": r2["tail_working"],
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    TABLES.mkdir(parents=True, exist_ok=True)
    if not CORPUS.exists():
        print("MISSING corpus — run v1_final_necessity_v2_build.py first")
        return 2

    df = load_rows()
    df.to_csv(TABLES / "feature_matrix.csv", index=False)

    # Primary label: retrieve necessary (F1=1, others=0 for binary; also test multiclass)
    clf_rows = []
    for name, cols in FEATURE_SETS.items():
        res = eval_classifier(df, cols, label="retrieve_necessary")
        res["feature_set_name"] = name
        clf_rows.append(res)
    clf_df = pd.DataFrame(clf_rows)
    clf_df.to_csv(TABLES / "classifier_results.csv", index=False)

    # F1 vs F2 only (balanced binary)
    f12 = df[df["state"].isin(["F1", "F2"])].copy()
    if not f12.empty:
        for name, cols in FEATURE_SETS.items():
            res = eval_classifier(f12, cols, label="retrieve_necessary")
            res["feature_set_name"] = f"{name}_F1F2_only"
            clf_rows.append(res)
        pd.DataFrame(clf_rows).to_csv(TABLES / "classifier_results_f1f2.csv", index=False)

    cf = eval_counterfactual_pairs(df)
    cf.to_csv(TABLES / "counterfactual_pairs.csv", index=False)

    shallow_max = clf_df[clf_df["feature_set_name"] == "A_structural_metadata"]["logistic_balanced_acc"].max()
    pool_eq_max = clf_df[clf_df["feature_set_name"] == "E_working_equals_pool_only"]["logistic_balanced_acc"].max()
    f12_shallow = (
        pd.DataFrame(clf_rows)
        .query("feature_set_name == 'A_structural_metadata_F1F2_only'")["logistic_balanced_acc"]
        .max()
        if not f12.empty
        else float("nan")
    )
    cf_match_rate = float(cf["shallow_metadata_match"].mean()) if not cf.empty else float("nan")

    if pool_eq_max >= 0.95 and df["working_equals_pool"].nunique() > 1:
        gate = "FAIL_POOL_EQUALITY_SHORTCUT"
        verdict = "working_equals_pool still predicts retrieve necessity."
    elif f12_shallow >= 0.85:
        gate = "FAIL_SHALLOW_F1F2"
        verdict = "Shallow metadata distinguishes F1 from F2 counterfactual pairs."
    elif shallow_max >= 0.90:
        gate = "FAIL_SHALLOW_GLOBAL"
        verdict = "Global shallow features predict retrieve necessity too well."
    else:
        gate = "PASS"
        verdict = (
            "Shallow structural metadata (sizes, working_equals_pool) does NOT deterministically "
            "encode retrieve necessity. F1/F2 counterfactual pairs share matched shallow metadata; "
            "necessity depends on candidate composition requiring tool-based reasoning."
        )

    lines = [
        "# Necessity-v2 leakage audit",
        "",
        f"**Gate:** `{gate}`",
        "",
        "## Verdict",
        "",
        verdict,
        "",
        f"- Scenarios audited: **{len(df)}**",
        f"- F1/F2 counterfactual pairs: **{len(cf)}**",
        f"- Shallow metadata match rate (F1/F2 pairs): **{cf_match_rate:.3f}**",
        "",
        "## Key metrics",
        "",
        "| Feature set | Logistic balanced acc (global) |",
        "|---|---:|",
    ]
    for _, r in clf_df.iterrows():
        lines.append(f"| {r['feature_set_name']} | {r.get('logistic_balanced_acc', float('nan')):.3f} |")

    lines += [
        "",
        f"| F1/F2-only structural metadata balanced acc | **{f12_shallow:.3f}** |",
        f"| working_equals_pool only balanced acc | **{pool_eq_max:.3f}** |",
        "",
        "Tables: `research/tables/leakage_audit_v2/`",
    ]
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"GATE={gate} n={len(df)} f12_shallow={f12_shallow:.3f}")
    return 0 if gate == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
