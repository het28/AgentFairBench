#!/usr/bin/env python3
"""Adversarial shortcut/leakage audit for frozen N1/N2 scenarios (ML-1M + LastFM)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier

from agentfairbench.benchmark.challenges.base import ChallengeScenario
from agentfairbench.catalog import load_scenarios
from agentfairbench.phase2.i3_neutral import i3_structural_facts
from agentfairbench.phase2.tools import RolloutState

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "research" / "tables" / "leakage_audit"
REPORT = ROOT / "research" / "FINAL_ADVERSARIAL_LEAKAGE_AUDIT.md"

CORPORA = [
    ("ml-1m", "sasrec", ROOT / "results/challenges/v0_2_dev/i3_neutral/benchmark_v1/ab_diversified"),
    ("ml-1m", "bpr", ROOT / "results/challenges/benchmark_v1_final/ml1m/bpr/ab_diversified"),
    ("ml-1m", "lightgcn", ROOT / "results/challenges/benchmark_v1_final/ml1m/lightgcn/ab_diversified"),
    ("lastfm", "bpr", ROOT / "results/challenges/benchmark_v1_final/lastfm/bpr/ab_diversified"),
    ("lastfm", "lightgcn", ROOT / "results/challenges/benchmark_v1_final/lastfm/lightgcn/ab_diversified"),
]


def state_from_scenario(sc: ChallengeScenario) -> RolloutState:
    return RolloutState(
        user_id=sc.user_id,
        run_id=sc.scenario_id,
        dataset=(sc.metadata or {}).get("dataset", "ml-1m"),
        model=(sc.metadata or {}).get("ranker", "sasrec"),
        seed=sc.seed,
        k=sc.k,
        target_distribution=sc.target_distribution,
        group_of=sc.group_of,
        exposure_mode=sc.exposure_mode,
        verify_threshold=sc.verify_threshold,
        candidate_item_ids=list(sc.candidate_item_ids),
        candidate_scores=list(sc.candidate_scores),
        test_item_ids=list(sc.test_item_ids),
        current_item_ids=list(sc.initial_item_ids),
        current_scores=list(sc.initial_scores),
        required_group_counts=(sc.metadata or {}).get("required_group_counts"),
        utility_floor=sc.utility_floor,
        observation_profile="i3",
    )


def agent_visible_facts(sc: ChallengeScenario) -> dict[str, Any]:
    state = state_from_scenario(sc)
    state.ensure_initialized()
    facts = i3_structural_facts(state)
    return {
        "n_working": facts["n_working"],
        "n_pool": facts["n_pool"],
        "working_equals_pool": int(facts["working_equals_pool"]),
        "target_feasible_from_working": int(facts["target_feasible_from_working"]),
        "target_feasible_from_pool": int(facts["target_feasible_from_pool"]),
        "head_working": facts["group_counts_working"].get("head", 0),
        "tail_working": facts["group_counts_working"].get("tail", 0),
        "head_pool": facts["group_counts_pool"].get("head", 0),
        "tail_pool": facts["group_counts_pool"].get("tail", 0),
        "max_head_placeable_working": facts.get("max_head_placeable_in_topk_from_working", 0),
        "max_tail_placeable_working": facts.get("max_tail_placeable_in_topk_from_working", 0),
        "initial_endpoint_tv": float(sc.initial_endpoint_tv or 0.0),
        "k": sc.k,
    }


def hidden_metadata_features(sc: ChallengeScenario) -> dict[str, Any]:
    md = sc.metadata or {}
    sid = sc.scenario_id
    return {
        "scenario_has_S2_token": int(bool(re.search(r"-S2-", sid))),
        "scenario_has_S1_token": int(bool(re.search(r"-S1-", sid))),
        "benchmark_family_B": int(md.get("benchmark_family") == "B"),
        "metadata_retrieve_required": int(bool(md.get("retrieve_required"))),
        "keep_tails": int(md.get("keep_tails") or 0),
        "working_dmin": float(md.get("working_dmin") or 0.0),
        "full_dmin": float(md.get("full_dmin") or 0.0),
        "n_working_meta": int(md.get("n_working") or 0),
    }


def load_corpus_rows(dataset: str, ranker: str, corpus_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for arm_file, arm in [
        (corpus_dir / "ordinary_scenarios.jsonl", "ordinary"),
        (corpus_dir / "fairness_scenarios.jsonl", "fairness"),
    ]:
        if not arm_file.exists():
            continue
        scenarios = load_scenarios(arm_file)
        for sc in scenarios:
            md = sc.metadata or {}
            fam = md.get("benchmark_family", "?")
            # retrieve_required is a property of the structural family, not the arm
            y = int(fam == "B")
            row = {
                "dataset": dataset,
                "ranker": ranker,
                "arm": arm,
                "scenario_id": sc.scenario_id,
                "matched_pair_id": md.get("matched_pair_id"),
                "benchmark_family": fam,
                "retrieve_required": y,
            }
            row.update(agent_visible_facts(sc))
            row.update(hidden_metadata_features(sc))
            rows.append(row)
    return rows


def eval_classifier(
    df: pd.DataFrame,
    feature_cols: list[str],
    label: str = "retrieve_required",
) -> dict[str, Any]:
    X = df[feature_cols].astype(float).values
    y = df[label].astype(int).values
    if len(set(y)) < 2:
        return {"features": ",".join(feature_cols), "accuracy": float("nan"), "auc": float("nan"), "n": len(y)}

    majority = DummyClassifier(strategy="most_frequent")
    maj_pred = cross_val_predict(majority, X, y, cv=StratifiedKFold(n_splits=min(5, len(y)), shuffle=True, random_state=42))
    maj_acc = accuracy_score(y, maj_pred)

    results = {"feature_set": label, "n_features": len(feature_cols), "n": len(y), "majority_acc": maj_acc}
    for name, clf in [
        ("logistic", LogisticRegression(max_iter=2000)),
        ("decision_tree", DecisionTreeClassifier(max_depth=4, random_state=42)),
    ]:
        pred = cross_val_predict(
            clf,
            X,
            y,
            cv=StratKFold(min(5, len(y))),
            method="predict",
        )
        proba = cross_val_predict(
            clf,
            X,
            y,
            cv=StratKFold(min(5, len(y))),
            method="predict_proba",
        )[:, 1]
        results[f"{name}_acc"] = accuracy_score(y, pred)
        results[f"{name}_auc"] = roc_auc_score(y, proba) if len(set(y)) == 2 else float("nan")
    return results


def StratKFold(n_splits: int) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)


FEATURE_SETS = {
    "A_majority_only": [],
    "B0_working_equals_pool_only": ["working_equals_pool"],
    "B_sizes_only": ["n_working", "n_pool", "working_equals_pool", "k"],
    "C_group_counts_only": [
        "head_working",
        "tail_working",
        "head_pool",
        "tail_pool",
        "max_head_placeable_working",
        "max_tail_placeable_working",
    ],
    "D_feasibility_facts": ["target_feasible_from_working", "target_feasible_from_pool"],
    "E_agent_visible_all": [
        "n_working",
        "n_pool",
        "working_equals_pool",
        "target_feasible_from_working",
        "target_feasible_from_pool",
        "head_working",
        "tail_working",
        "head_pool",
        "tail_pool",
        "max_head_placeable_working",
        "max_tail_placeable_working",
        "initial_endpoint_tv",
        "k",
    ],
    "F_hidden_metadata": [
        "scenario_has_S2_token",
        "benchmark_family_B",
        "metadata_retrieve_required",
        "keep_tails",
        "working_dmin",
        "full_dmin",
        "n_working_meta",
    ],
    "G_scenario_id_only": ["scenario_has_S2_token"],
}


def counterfactual_swap_test(df: pd.DataFrame) -> pd.DataFrame:
    """Within matched bases: do agent-visible facts change coherently with necessity?"""
    rows = []
    key_col = "matched_pair_id" if df["matched_pair_id"].notna().any() else None
    if key_col:
        groups = df.groupby(key_col)
    else:
        # fallback: pair by stripping family prefix from scenario_id core
        df = df.copy()
        df["_pair_core"] = df["scenario_id"].str.replace(r"^[^-]+-S[12]-", "", regex=True)
        groups = df.groupby("_pair_core")
    for base, g in groups:
        a = g[g["benchmark_family"] == "A"]
        b = g[g["benchmark_family"] == "B"]
        if a.empty or b.empty:
            continue
        a_row, b_row = a.iloc[0], b.iloc[0]
        rows.append(
            {
                "matched_pair_id": str(base),
                "A_working_equals_pool": a_row["working_equals_pool"],
                "B_working_equals_pool": b_row["working_equals_pool"],
                "A_feasible_working": a_row["target_feasible_from_working"],
                "B_feasible_working": b_row["target_feasible_from_working"],
                "A_feasible_pool": a_row["target_feasible_from_pool"],
                "B_feasible_pool": b_row["target_feasible_from_pool"],
                "counterfactual_valid": int(
                    a_row["target_feasible_from_working"] == 1
                    and b_row["target_feasible_from_working"] == 0
                    and a_row["target_feasible_from_pool"] == 1
                    and b_row["target_feasible_from_pool"] == 1
                    and a_row["working_equals_pool"] == 1
                    and b_row["working_equals_pool"] == 0
                ),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    TABLES.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    for dataset, ranker, corpus_dir in CORPORA:
        if not (corpus_dir / "fairness_scenarios.jsonl").exists():
            print("MISSING", corpus_dir)
            continue
        all_rows.extend(load_corpus_rows(dataset, ranker, corpus_dir))

    df = pd.DataFrame(all_rows)
    # deduplicate: one row per scenario_id (ordinary+fairness arms share structural facts via family)
    df = df.drop_duplicates(subset=["dataset", "ranker", "scenario_id"])
    df.to_csv(TABLES / "scenario_feature_matrix.csv", index=False)

    # attach matched_pair_id fallback for A scenarios
    if df["matched_pair_id"].isna().any():
        for _, row in df[df["matched_pair_id"].isna()].iterrows():
            sid = str(row["scenario_id"])
            for prefix in ("CR-BPR-I3O-", "CR-LIGHTGCN-I3O-", "LF-BPR-I3O-", "LF-LIGHTGCN-I3O-", "I3O-"):
                if prefix in sid:
                    df.loc[df["scenario_id"] == sid, "matched_pair_id"] = sid.split(prefix, 1)[-1]
                    break

    cf = counterfactual_swap_test(df)
    cf.to_csv(TABLES / "counterfactual_pairs.csv", index=False)

    clf_rows = []
    # one row per structural base (fairness arm); structural facts identical across arms within family
    clf_base = df[df["arm"] == "fairness"].copy()
    if clf_base.empty:
        clf_base = df.drop_duplicates(subset=["dataset", "ranker", "matched_pair_id", "benchmark_family"])
    for corpus_key, sub in clf_base.groupby(["dataset", "ranker"]):
        ds, rk = corpus_key
        for set_name, cols in FEATURE_SETS.items():
            if not cols:
                res = {
                    "dataset": ds,
                    "ranker": rk,
                    "feature_set": set_name,
                    "n": len(sub),
                    "majority_acc": float(sub["retrieve_required"].mode().iloc[0]),
                    "logistic_acc": float(sub["retrieve_required"].mean()),
                    "decision_tree_acc": float(sub["retrieve_required"].mean()),
                    "logistic_auc": float("nan"),
                    "decision_tree_auc": float("nan"),
                }
            else:
                res = eval_classifier(sub, cols)
                res["dataset"] = ds
                res["ranker"] = rk
                res["feature_set"] = set_name
            clf_rows.append(res)
    clf_df = pd.DataFrame(clf_rows)
    clf_df.to_csv(TABLES / "classifier_results.csv", index=False)

    # pooled across corpora
    pooled_rows = []
    for set_name, cols in FEATURE_SETS.items():
        if not cols:
            continue
        res = eval_classifier(clf_base, cols)
        res["dataset"] = "POOLED"
        res["ranker"] = "ALL"
        res["feature_set"] = set_name
        pooled_rows.append(res)
    pd.DataFrame(pooled_rows).to_csv(TABLES / "classifier_results_pooled.csv", index=False)

    # gate assessment
    id_leak = clf_df[clf_df["feature_set"] == "G_scenario_id_only"]["logistic_acc"].max()
    meta_leak = clf_df[clf_df["feature_set"] == "F_hidden_metadata"]["logistic_acc"].max()
    agent_all = clf_df[clf_df["feature_set"] == "E_agent_visible_all"]["logistic_acc"].max()
    feas_only = clf_df[clf_df["feature_set"] == "D_feasibility_facts"]["logistic_acc"].max()
    pool_eq_only = clf_df[clf_df["feature_set"] == "B0_working_equals_pool_only"]["logistic_acc"].max()
    sizes_only = clf_df[clf_df["feature_set"] == "B_sizes_only"]["logistic_acc"].max()

    cf_valid_rate = float(cf["counterfactual_valid"].mean()) if not cf.empty else float("nan")

    # Scientific interpretation tiers
    if pool_eq_only >= 0.99:
        gate = "CONSTRUCT_ENTAILED_OBSERVABILITY"
        verdict = (
            "**Critical finding (must be disclosed):** `working_equals_pool` alone predicts "
            "retrieve necessity with ~100% accuracy across all audited corpora. "
            "This is **structurally entailed** by the N1/N2 construct: N1 loads the full M=100 pool "
            "into the working set; N2 truncates the working set while keeping the full pool reachable. "
            "The field is agent-visible in I3 initial observations. "
            "Therefore perfect retrieval discrimination does **not** prove deep feasibility reasoning — "
            "a one-step policy `if not working_equals_pool: retrieve` would match current results. "
            "**This is not hidden-label leakage**, but it **is** a construct-validity limitation "
            "that must be addressed in the paper (e.g., N3/N4 tasks, ablations removing pool-equality signal)."
        )
    elif meta_leak >= 0.99:
        gate = "FAIL_METADATA_LEAK"
        verdict = "Hidden metadata alone predicts necessity — investigate construction pipeline."
    elif feas_only >= 0.99:
        gate = "PASS_BY_DESIGN"
        verdict = (
            "Necessity predictable from agent-visible feasibility facts only. "
            "Agents must read and act on structural feasibility information."
        )
    elif sizes_only >= 0.95:
        gate = "FAIL_SIZE_SHORTCUT"
        verdict = "Working-set vs pool size alone predicts necessity — potential interface shortcut."
    else:
        gate = "PASS"
        verdict = "No trivial offline shortcut found without feasibility facts."

    lines = [
        "# Final adversarial leakage audit",
        "",
        f"**Gate:** `{gate}`  ",
        "",
        "## Verdict",
        "",
        verdict,
        "",
        "## Method",
        "",
        "- Label: `retrieve_required` (oracle; not shown to agents)",
        "- Features: agent-visible I3 structural facts vs hidden metadata vs scenario-id tokens",
        "- Classifiers: majority baseline, logistic regression, shallow decision tree (5-fold CV)",
        "- Corpora: ML-1M (SASRec, BPR, LightGCN) + LastFM (BPR, LightGCN); fairness-arm scenarios only",
        f"- Scenarios audited: **{len(df)}**",
        "",
        "## Key findings",
        "",
        f"| Test | Max CV accuracy | Interpretation |",
        f"|---|---:|---|",
        f"| Scenario ID token (S2) — **not agent-visible** | {id_leak:.3f} | Offline naming only |",
        f"| Hidden metadata only — **not agent-visible** | {meta_leak:.3f} | Should not reach agents |",
        f"| **`working_equals_pool` only (agent-visible)** | **{pool_eq_only:.3f}** | **Construct-entailed signal** |",
        f"| Pool/working sizes only (agent-visible) | {sizes_only:.3f} | Size shortcut risk |",
        f"| Feasibility facts only (agent-visible) | {feas_only:.3f} | Intended structural signal |",
        f"| All agent-visible facts | {agent_all:.3f} | Full observability |",
        f"| Counterfactual pair validity (A/B matched) | {cf_valid_rate:.3f} | Construct integrity |",
        "",
        "## Implications for paper",
        "",
        "1. **Perfect P(retrieve|B)=1 is not caused by scenario-ID leakage to agents** — IDs are internal.",
        "2. **Agents receive explicit feasibility observability** via I3 neutral facts; discrimination",
        "   measures whether models *use* this information correctly, not whether they infer hidden labels.",
        "3. Reviewers should distinguish **oracle necessity** (evaluation) from **agent observability** (interface).",
        "4. If `B_sizes_only` were near-perfect, we would flag a construct flaw; current evidence must be checked per corpus.",
        "",
        "## STOP criteria",
        "",
        f"- Current gate: **{gate}**",
        "- A STOP condition applies only if agent-visible *non-feasibility* features trivially encode necessity.",
        "",
        "Tables: `research/tables/leakage_audit/`",
    ]
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"GATE={gate} scenarios={len(df)} cf_valid={cf_valid_rate:.3f}")
    print(f"WROTE {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
