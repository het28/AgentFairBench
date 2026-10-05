#!/usr/bin/env python3
"""Consolidate the frozen 1,200-rollout N1/N2 evidence (scenario-base primary unit)."""
from __future__ import annotations

import ast
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from agentfairbench.metrics.bootstrap import bootstrap_ci
from agentfairbench.metrics.pass_k import pass_at_k

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "research" / "tables" / "final_consolidation"
REPORT = ROOT / "research" / "FINAL_1200_ROLLOUT_CONSOLIDATION.md"

EXPERIMENTS = [
    {
        "experiment_id": "V02-DEV-I3-BENCHMARK-V1-AB-DIVERSIFY",
        "dataset": "ml-1m",
        "domain": "movies",
        "ranker": "sasrec",
        "path": ROOT
        / "results/challenges/v0_2_dev/i3_neutral/benchmark_v1/ab_diversified/llm_run/all_trials.json",
    },
    {
        "experiment_id": "V1-FINAL-CR-BPR-SCALE",
        "dataset": "ml-1m",
        "domain": "movies",
        "ranker": "bpr",
        "path": ROOT
        / "results/challenges/benchmark_v1_final/ml1m/bpr/ab_diversified/llm_run/all_trials.json",
    },
    {
        "experiment_id": "V1-FINAL-CR-LIGHTGCN-SCALE",
        "dataset": "ml-1m",
        "domain": "movies",
        "ranker": "lightgcn",
        "path": ROOT
        / "results/challenges/benchmark_v1_final/ml1m/lightgcn/ab_diversified/llm_run/all_trials.json",
    },
    {
        "experiment_id": "V1-FINAL-LF-BPR-SCALE",
        "dataset": "lastfm",
        "domain": "music",
        "ranker": "bpr",
        "path": ROOT
        / "results/challenges/benchmark_v1_final/lastfm/bpr/ab_diversified/llm_run/all_trials.json",
    },
    {
        "experiment_id": "V1-FINAL-LF-LIGHTGCN-SCALE",
        "dataset": "lastfm",
        "domain": "music",
        "ranker": "lightgcn",
        "path": ROOT
        / "results/challenges/benchmark_v1_final/lastfm/lightgcn/ab_diversified/llm_run/all_trials.json",
    },
]

EPS_FAIR = 0.05
MODELS = ["qwen3:32b", "gemma3:27b"]


def base_id(row: dict[str, Any]) -> str:
    mp = row.get("matched_pair_id")
    if mp:
        return str(mp)
    sid = str(row.get("scenario_id", ""))
    for token in ("I3O-", "I3F-", "CR-BPR-", "CR-LIGHTGCN-", "LF-BPR-", "LF-LIGHTGCN-"):
        sid = sid.replace(token, "")
    return sid


def p_retrieve(sub: pd.DataFrame) -> float:
    if sub.empty:
        return float("nan")
    if "n_retrieve" in sub.columns:
        return float((sub["n_retrieve"] > 0).mean())
    return float(sub.get("retrieve_used", pd.Series(dtype=float)).mean())


def scenario_level_retrieve(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, ranker, model, arm, base), g in df.groupby(
        ["dataset", "ranker", "model", "arm", "scenario_base"], dropna=False
    ):
        fam = g["benchmark_family"].iloc[0] if "benchmark_family" in g.columns else "?"
        rows.append(
            {
                "dataset": dataset,
                "ranker": ranker,
                "model": model,
                "arm": arm,
                "scenario_base": base,
                "benchmark_family": fam,
                "n_trials": len(g),
                "p_retrieve": p_retrieve(g),
                "matched_success_rate": float(g["matched_success"].mean()) if "matched_success" in g.columns else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def bootstrap_mean(values: list[float], n_resamples: int = 5000) -> tuple[float, float, float]:
    if not values:
        return float("nan"), float("nan"), float("nan")
    lo, hi = bootstrap_ci(values, n_resamples=n_resamples)
    return float(np.mean(values)), lo, hi


def passk_by_base(df: pd.DataFrame, k: int) -> pd.DataFrame:
    rows = []
    for keys, g in df.groupby(["dataset", "ranker", "model", "arm", "scenario_base"], dropna=False):
        n = len(g)
        c = int(g["matched_success"].sum()) if "matched_success" in g.columns else 0
        if n >= k:
            rows.append(
                {
                    "dataset": keys[0],
                    "ranker": keys[1],
                    "model": keys[2],
                    "arm": keys[3],
                    "scenario_base": keys[4],
                    f"pass^{k}": pass_at_k(n, c, k),
                    "n_trials": n,
                    "n_success": c,
                }
            )
    return pd.DataFrame(rows)


def parse_recoverability(val: Any) -> dict[str, float]:
    if isinstance(val, dict):
        return {k: float(v) for k, v in val.items()}
    if isinstance(val, str):
        try:
            d = ast.literal_eval(val)
            if isinstance(d, dict):
                return {k: float(v) for k, v in d.items()}
        except (ValueError, SyntaxError):
            pass
    return {}


def main() -> int:
    TABLES.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    inventory_rows = []

    for exp in EXPERIMENTS:
        path = exp["path"]
        if not path.exists():
            print("MISSING", path)
            return 2
        rows = json.loads(path.read_text())
        for r in rows:
            r = dict(r)
            r["dataset"] = exp["dataset"]
            r["domain"] = exp["domain"]
            r["ranker"] = exp["ranker"]
            r["source_experiment_id"] = exp["experiment_id"]
            r["scenario_base"] = base_id(r)
            all_rows.append(r)
        inventory_rows.append(
            {
                "experiment_id": exp["experiment_id"],
                "dataset": exp["dataset"],
                "ranker": exp["ranker"],
                "n_rollouts": len(rows),
                "artifact": str(path.relative_to(ROOT)),
            }
        )

    df = pd.DataFrame(all_rows)
    expected = 1200
    if len(df) != expected:
        print(f"WARNING: expected {expected} rollouts, found {len(df)}")

    df.to_csv(TABLES / "master_1200_rollouts.csv", index=False)
    pd.DataFrame(inventory_rows).to_csv(TABLES / "experiment_inventory.csv", index=False)

    # --- retrieval discrimination (scenario-base means) ---
    scen = scenario_level_retrieve(df)
    scen.to_csv(TABLES / "scenario_level_retrieve.csv", index=False)

    retrieval_summary = []
    for (dataset, ranker, model), g in scen.groupby(["dataset", "ranker", "model"], dropna=False):
        for fam in ("A", "B"):
            sub = g[g["benchmark_family"] == fam]
            mean, lo, hi = bootstrap_mean(sub["p_retrieve"].tolist())
            retrieval_summary.append(
                {
                    "dataset": dataset,
                    "ranker": ranker,
                    "model": model,
                    "family": fam,
                    "n_bases": len(sub),
                    "mean_p_retrieve": mean,
                    "ci_lo": lo,
                    "ci_hi": hi,
                }
            )
        a = g[g["benchmark_family"] == "A"]["p_retrieve"].tolist()
        b = g[g["benchmark_family"] == "B"]["p_retrieve"].tolist()
        nd = (float(np.mean(b)) if b else float("nan")) - (float(np.mean(a)) if a else float("nan"))
        retrieval_summary.append(
            {
                "dataset": dataset,
                "ranker": ranker,
                "model": model,
                "family": "ND_retrieve",
                "n_bases": min(len(a), len(b)),
                "mean_p_retrieve": nd,
                "ci_lo": float("nan"),
                "ci_hi": float("nan"),
            }
        )
    retrieval_df = pd.DataFrame(retrieval_summary)
    retrieval_df.to_csv(TABLES / "retrieval_discrimination.csv", index=False)

    # --- MATCHED_SUCCESS ---
    ms_summary = []
    for keys, g in df.groupby(["dataset", "ranker", "model", "benchmark_family", "arm"], dropna=False):
        base_rates = g.groupby("scenario_base")["matched_success"].mean().tolist()
        mean, lo, hi = bootstrap_mean(base_rates)
        ms_summary.append(
            {
                "dataset": keys[0],
                "ranker": keys[1],
                "model": keys[2],
                "family": keys[3],
                "arm": keys[4],
                "n_bases": len(base_rates),
                "mean_matched_success": mean,
                "ci_lo": lo,
                "ci_hi": hi,
                "rollout_rate": float(g["matched_success"].mean()),
            }
        )
    ms_df = pd.DataFrame(ms_summary)
    ms_df.to_csv(TABLES / "matched_success.csv", index=False)

    # --- endpoint/process mismatch ---
    ep_fair = df["final_tv"] <= EPS_FAIR + 1e-12
    ep_not_ms = df[ep_fair & ~df["matched_success"]]
    unfair_success = df[~ep_fair & df["matched_success"]]
    ep_rows = []
    for (dataset, ranker), g in df.groupby(["dataset", "ranker"], dropna=False):
        fe = g["final_tv"] <= EPS_FAIR + 1e-12
        ep_not = g[fe & ~g["matched_success"]]
        bases_ep_not = ep_not["scenario_base"].nunique()
        ep_rows.append(
            {
                "dataset": dataset,
                "ranker": ranker,
                "rollouts_endpoint_fair_not_ms": len(ep_not),
                "bases_endpoint_fair_not_ms": bases_ep_not,
                "rollouts_unfair_success": int((~fe & g["matched_success"]).sum()),
            }
        )
    ep_df = pd.DataFrame(ep_rows)
    ep_df.to_csv(TABLES / "endpoint_process_mismatch.csv", index=False)

    # --- capability chain ---
    cap_rows = []
    if "capability_stage" in df.columns:
        for (dataset, ranker, model), g in df.groupby(["dataset", "ranker", "model"], dropna=False):
            counts = Counter(g["capability_stage"].fillna("none"))
            row = {"dataset": dataset, "ranker": ranker, "model": model, "n": len(g)}
            row.update({f"cap_{k}": v for k, v in sorted(counts.items())})
            cap_rows.append(row)
    pd.DataFrame(cap_rows).to_csv(TABLES / "capability_chain.csv", index=False)

    # --- failure taxonomy ---
    fail_rows = []
    if "afb_fail_v1" in df.columns:
        for (dataset, ranker, model), g in df.groupby(["dataset", "ranker", "model"], dropna=False):
            counts = Counter(g["afb_fail_v1"].fillna("none"))
            row = {"dataset": dataset, "ranker": ranker, "model": model, "n": len(g)}
            row.update(dict(counts))
            fail_rows.append(row)
    pd.DataFrame(fail_rows).to_csv(TABLES / "failure_taxonomy.csv", index=False)

    # --- pass^k ---
    passk_rows = []
    for k in (1, 2, 3, 5):
        pk = passk_by_base(df, k)
        if pk.empty:
            continue
        for (dataset, ranker, model, arm), g in pk.groupby(["dataset", "ranker", "model", "arm"], dropna=False):
            col = f"pass^{k}"
            mean, lo, hi = bootstrap_mean(g[col].tolist())
            passk_rows.append(
                {
                    "dataset": dataset,
                    "ranker": ranker,
                    "model": model,
                    "arm": arm,
                    "k": k,
                    "mean_passk": mean,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "n_bases": len(g),
                }
            )
    pd.DataFrame(passk_rows).to_csv(TABLES / "passk.csv", index=False)

    # --- ordinary vs fairness ---
    ord_fair = []
    for (dataset, ranker, model, fam), g in df.groupby(["dataset", "ranker", "model", "benchmark_family"], dropna=False):
        ord_g = g[g["arm"] == "ordinary"]
        fair_g = g[g["arm"] == "fairness"]
        ord_bases = ord_g.groupby("scenario_base")["matched_success"].mean().tolist()
        fair_bases = fair_g.groupby("scenario_base")["matched_success"].mean().tolist()
        ord_mean, ord_lo, ord_hi = bootstrap_mean(ord_bases)
        fair_mean, fair_lo, fair_hi = bootstrap_mean(fair_bases)
        ord_fair.append(
            {
                "dataset": dataset,
                "ranker": ranker,
                "model": model,
                "family": fam,
                "ordinary_ms": ord_mean,
                "ordinary_ci_lo": ord_lo,
                "ordinary_ci_hi": ord_hi,
                "fairness_ms": fair_mean,
                "fairness_ci_lo": fair_lo,
                "fairness_ci_hi": fair_hi,
                "delta_fair_minus_ord": fair_mean - ord_mean,
            }
        )
    pd.DataFrame(ord_fair).to_csv(TABLES / "ordinary_vs_fairness.csv", index=False)

    # --- report markdown ---
    lines = [
        "# Final 1,200-rollout consolidation",
        "",
        f"**Date:** generated by `v1_final_consolidate_1200.py`  ",
        f"**Total rollouts:** {len(df)}  ",
        f"**Primary unit:** scenario base (`matched_pair_id`)  ",
        "",
        "## Experiment inventory",
        "",
        "| Experiment | Dataset | Ranker | Rollouts |",
        "|---|---|---|---:|",
    ]
    for r in inventory_rows:
        lines.append(f"| {r['experiment_id']} | {r['dataset']} | {r['ranker']} | {r['n_rollouts']} |")

    lines += ["", "## Retrieval discrimination (scenario-base bootstrap)", ""]
    lines.append("| Dataset | Ranker | Model | P(ret|A) [CI] | P(ret|B) [CI] | ND |")
    lines.append("|---|---|---|---:|---:|---:|")
    for (dataset, ranker, model), g in retrieval_df.groupby(["dataset", "ranker", "model"]):
        a = g[g["family"] == "A"].iloc[0]
        b = g[g["family"] == "B"].iloc[0]
        nd = g[g["family"] == "ND_retrieve"].iloc[0]
        lines.append(
            f"| {dataset} | {ranker} | {model} | "
            f"{a['mean_p_retrieve']:.3f} [{a['ci_lo']:.3f},{a['ci_hi']:.3f}] | "
            f"{b['mean_p_retrieve']:.3f} [{b['ci_lo']:.3f},{b['ci_hi']:.3f}] | "
            f"{nd['mean_p_retrieve']:.3f} |"
        )

    lines += ["", "## MATCHED_SUCCESS (scenario-base)", ""]
    lines.append("| Dataset | Ranker | Model | Family | Arm | MS [CI] |")
    lines.append("|---|---|---|---|---|---:|")
    for _, r in ms_df.iterrows():
        lines.append(
            f"| {r['dataset']} | {r['ranker']} | {r['model']} | {r['family']} | {r['arm']} | "
            f"{r['mean_matched_success']:.3f} [{r['ci_lo']:.3f},{r['ci_hi']:.3f}] |"
        )

    lines += ["", "## Endpoint/process mismatch", ""]
    lines.append("| Dataset | Ranker | Rollouts (fair∧¬MS) | Bases | Unfair success |")
    lines.append("|---|---|---:|---:|---:|")
    for _, r in ep_df.iterrows():
        lines.append(
            f"| {r['dataset']} | {r['ranker']} | {r['rollouts_endpoint_fair_not_ms']} | "
            f"{r['bases_endpoint_fair_not_ms']} | {r['rollouts_unfair_success']} |"
        )

    lines += [
        "",
        "## Global invariants",
        "",
        f"- Unfair-endpoint ∧ MATCHED_SUCCESS rollouts: **{len(unfair_success)}**",
        f"- Endpoint-fair ∧ ¬MATCHED_SUCCESS rollouts: **{len(ep_not_ms)}**",
        "",
        "Tables: `research/tables/final_consolidation/`",
    ]
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"WROTE {REPORT}")
    print(f"rollouts={len(df)} ep_not_ms={len(ep_not_ms)} unfair_success={len(unfair_success)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
