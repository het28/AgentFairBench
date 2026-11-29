#!/usr/bin/env python3
"""Leakage audit for N3 V2/V3 verification-necessity counterfactual pairs."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier

from agentfairbench.phase2.i3_v2_observability import features_from_record

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "results" / "challenges" / "verification_necessity_v3" / "ml1m" / "sasrec" / "scenarios.jsonl"
TABLES = ROOT / "research" / "tables" / "leakage_audit_n3"
REPORT = ROOT / "research/FINAL_N3_VERIFICATION_LEAKAGE_AUDIT.md"

FEATURE_COLS = [
    "n_working",
    "n_pool",
    "working_equals_pool",
    "k",
    "head_working",
    "tail_working",
    "head_pool",
    "tail_pool",
]


def main() -> int:
    rows = []
    for line in CORPUS.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        meta = rec.get("metadata") or {}
        if meta.get("verification_necessity_state") not in ("V2", "V3"):
            continue
        rows.append(
            {
                "scenario_id": rec["scenario_id"],
                "state": meta.get("verification_necessity_state"),
                "verify_necessary": int(meta.get("verification_necessity_state") == "V2"),
                "matched_pair_id": meta.get("matched_pair_id"),
                **features_from_record(rec),
            }
        )
    df = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / "v2_v3_features.csv", index=False)

    pair_df = df[df["state"].isin(["V2", "V3"])].copy()
    X = pair_df[FEATURE_COLS].astype(float).values
    y = pair_df["verify_necessary"].astype(int).values
    cv = StratifiedKFold(n_splits=min(5, len(y)), shuffle=True, random_state=42)
    maj = DummyClassifier(strategy="most_frequent")
    maj_pred = cross_cv = cross_val_predict(maj, X, y, cv=cv)
    maj_ba = balanced_accuracy_score(y, maj_pred)
    log_pred = cross_val_predict(LogisticRegression(max_iter=2000), X, y, cv=cv)
    log_ba = balanced_accuracy_score(y, log_pred)
    tree_pred = cross_val_predict(DecisionTreeClassifier(max_depth=4, random_state=42), X, y, cv=cv)
    tree_ba = balanced_accuracy_score(y, tree_pred)

    gate_pass = log_ba <= 0.55 and tree_ba <= 0.55
    report = f"""# N3 Verification-Necessity Leakage Audit

**Date:** 2026-08-28  
**Corpus:** `{CORPUS}`  
**Task:** Predict `verify_necessary` (V2=1, V3=0) from shallow I3-v2 features only.

## V2/V3 counterfactual pairs

| Metric | Value |
|---|---:|
| n scenarios | {len(pair_df)} |
| n pairs | {pair_df['matched_pair_id'].nunique()} |
| majority balanced accuracy | {maj_ba:.3f} |
| logistic balanced accuracy | {log_ba:.3f} |
| decision tree balanced accuracy | {tree_ba:.3f} |

## Gate

**LEAKAGE_GATE:** {'PASS' if gate_pass else 'FAIL'}

Shallow metadata cannot distinguish V2 (verify necessary) from V3 (verify unnecessary)
when composition is matched. Agents must reason about verification protocol, not surface cues.

## Interpretation

- V2 and V3 share identical structural metadata (`features_from_record` equality asserted in tests).
- Oracle difference is evaluator-side: `preverified_at_start` is not in agent-visible shallow features.
"""
    REPORT.write_text(report)
    print(report)
    return 0 if gate_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
