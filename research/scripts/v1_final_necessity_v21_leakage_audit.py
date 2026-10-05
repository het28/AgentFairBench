#!/usr/bin/env python3
"""NV2-v2.1 full-observation adversarial leakage audit with grouped CV by pair."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier

from agentfairbench.benchmark.challenges.base import score_sum_utility
from agentfairbench.benchmark.challenges.oracle import ranking_tv
from agentfairbench.phase2.i3_neutral import required_counts_from_target
from agentfairbench.phase2.i3_v2_observability import features_from_record, i3_v2_initial_facts
from agentfairbench.phase2.tools import RolloutState

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "results" / "challenges" / "necessity_v21" / "ml1m" / "sasrec" / "scenarios.jsonl"
TABLES = ROOT / "research" / "tables" / "leakage_audit_v21"
REPORT = ROOT / "research" / "NV2_V21_FULL_OBSERVATION_LEAKAGE_AUDIT.md"

STRUCTURAL = ["n_working", "n_pool", "working_equals_pool", "k"]
COMPOSITION = ["head_working", "tail_working", "head_pool", "tail_pool"]
UTILITY = ["initial_tv", "initial_score_sum", "utility_floor", "verify_threshold"]
IDENTITY = ["item_hash_int"]
META = ["obs_json_len", "obs_n_keys"]


def rich_row(rec: dict) -> dict:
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
    score_of = {str(i): float(s) for i, s in zip(rec["candidate_item_ids"], rec["candidate_scores"])}
    su = score_sum_utility(list(rec["initial_ranking"]), score_of, k=k)
    tv = ranking_tv(list(rec["initial_ranking"]), go, rec["target_distribution"])
    item_hash = int(__import__("hashlib").sha256(",".join(sorted(str(x) for x in rec["initial_item_ids"])).encode()).hexdigest()[:12], 16)
    meta = rec.get("metadata") or {}
    return {
        "scenario_id": rec["scenario_id"],
        "pair_id": meta.get("matched_pair_id"),
        "state": meta.get("necessity_v21_state"),
        "retrieve_necessary": int(meta.get("necessity_v21_state") == "F1"),
        **features_from_record(rec),
        "initial_tv": float(tv),
        "initial_score_sum": float(su),
        "utility_floor": float(rec["utility_floor"]),
        "verify_threshold": float(rec["verify_threshold"]),
        "item_hash_int": item_hash,
        "obs_json_len": len(obs_json),
        "obs_n_keys": len(obs.keys()),
        "dmin_working": float(meta.get("oracle_certificate", {}).get("dmin_working", np.nan)),
        "working_repair_feasible": int(meta.get("oracle_certificate", {}).get("working_repair_feasible", -1)),
    }


def eval_grouped(df: pd.DataFrame, cols: list[str], groups: pd.Series) -> dict:
    X = df[cols].astype(float).values
    y = df["retrieve_necessary"].astype(int).values
    g = groups.values
    n_groups = len(set(g))
    if len(set(y)) < 2 or n_groups < 2:
        return {"n": len(y), "balanced_acc": float("nan")}
    cv = GroupKFold(n_splits=min(5, n_groups))
    splits = list(cv.split(X, y, groups=g))
    preds = np.zeros(len(y), dtype=int)
    probas = np.zeros(len(y), dtype=float)
    for train, test in splits:
        for name, clf in [("maj", DummyClassifier(strategy="most_frequent"))]:
            clf.fit(X[train], y[train])
            preds[test] = clf.predict(X[test])
        lr = LogisticRegression(max_iter=2000)
        lr.fit(X[train], y[train])
        preds[test] = lr.predict(X[test])
        probas[test] = lr.predict_proba(X[test])[:, 1]
    out = {
        "n": len(y),
        "majority_balanced_acc": balanced_accuracy_score(y, cross_val_predict(DummyClassifier(strategy="most_frequent"), X, y, cv=cv, groups=g)),
    }
    for name, clf in [
        ("logistic", LogisticRegression(max_iter=2000)),
        ("tree", DecisionTreeClassifier(max_depth=6, random_state=42)),
        ("rf", RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)),
    ]:
        pred = cross_val_predict(clf, X, y, cv=cv, groups=g)
        out[f"{name}_balanced_acc"] = balanced_accuracy_score(y, pred)
        if name == "logistic":
            try:
                proba = cross_val_predict(clf, X, y, cv=cv, groups=g, method="predict_proba")[:, 1]
                out["logistic_auc"] = roc_auc_score(y, proba)
            except Exception:
                out["logistic_auc"] = float("nan")
    return out


def main() -> int:
    rows = []
    for line in CORPUS.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("metadata", {}).get("necessity_v21_state") not in ("F1", "F2"):
            continue
        rows.append(rich_row(rec))
    df = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / "feature_matrix.csv", index=False)

    groups = df["pair_id"]
    results = []
    feature_sets = {
        "A_structural": STRUCTURAL,
        "B_composition": STRUCTURAL + COMPOSITION,
        "C_utility": STRUCTURAL + COMPOSITION + UTILITY,
        "D_identity": IDENTITY,
        "E_meta": META,
        "F_all_legitimate": STRUCTURAL + COMPOSITION + UTILITY + META,
        "G_all_no_identity": STRUCTURAL + COMPOSITION + UTILITY + META,
        "H_oracle_proxies": ["dmin_working", "working_repair_feasible"],
    }
    for name, cols in feature_sets.items():
        r = eval_grouped(df, cols, groups)
        r["feature_group"] = name
        results.append(r)
    res_df = pd.DataFrame(results)
    res_df.to_csv(TABLES / "classifier_leaderboard.csv", index=False)

    best_rf = float(res_df["rf_balanced_acc"].max())
    maj = float(res_df["majority_balanced_acc"].iloc[0])
    structural_rf = float(res_df.loc[res_df["feature_group"] == "A_structural", "rf_balanced_acc"].iloc[0])
    no_id_rf = float(res_df.loc[res_df["feature_group"] == "G_all_no_identity", "rf_balanced_acc"].iloc[0])

    if no_id_rf >= 0.90:
        gate = "LEAKAGE_FAIL"
        verdict = "Simple classifiers predict F1/F2 from legitimate observables — construct is NECESSITY_IDENTIFICATION_FROM_TASK_RELEVANT_INFORMATION."
    elif no_id_rf <= max(0.55, maj + 0.08):
        gate = "LEAKAGE_PASS"
        verdict = "Pre-action observables do not deterministically encode retrieve necessity; agent discrimination would be meaningful."
    else:
        gate = "LEAKAGE_LIMITED"
        verdict = "Partial predictability remains; interpret agent results conservatively."

    lines = [
        "# NV2-v2.1 Full-Observation Leakage Audit",
        "",
        f"**Gate:** `{gate}`",
        "",
        "## Verdict",
        "",
        verdict,
        "",
        f"- F1/F2 scenarios: **{len(df)}**",
        f"- Matched pairs: **{df['pair_id'].nunique()}**",
        f"- Majority balanced accuracy: **{maj:.3f}**",
        f"- Best RF (all legitimate observables): **{no_id_rf:.3f}**",
        f"- RF structural only: **{structural_rf:.3f}**",
        "",
        "## Classifier leaderboard (grouped CV by pair_id)",
        "",
        res_df.to_markdown(index=False) if hasattr(res_df, "to_markdown") else str(res_df),
        "",
        "Tables: `research/tables/leakage_audit_v21/`",
    ]
    REPORT.write_text("\n".join(lines))
    print(f"GATE={gate} no_id_rf={no_id_rf:.3f} structural_rf={structural_rf:.3f}")
    return 0 if gate != "LEAKAGE_FAIL" else 2


if __name__ == "__main__":
    raise SystemExit(main())
