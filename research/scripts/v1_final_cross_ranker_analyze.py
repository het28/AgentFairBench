#!/usr/bin/env python3
"""Analyze cross-ranker LLM experiment results."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "research" / "tables" / "cross_ranker"
REPORT = ROOT / "research" / "CROSS_RANKER_RESULTS_REPORT.md"


def load_trials(ranker: str) -> list[dict]:
    for sub in ("llm_run", "llm_run_pilot"):
        p = ROOT / "results" / "challenges" / "benchmark_v1_final" / "ml1m" / ranker / "ab_diversified" / sub / "all_trials.json"
        if p.exists():
            return json.loads(p.read_text())
    p = ROOT / "results" / "challenges" / "benchmark_v1_final" / "ml1m" / ranker / "ab_diversified" / "llm_run" / "all_trials.json"
    if p.exists():
        return json.loads(p.read_text())
    return []


def analyze_ranker(ranker: str, rows: list[dict]) -> dict:
    if not rows:
        return {"ranker": ranker, "n_rollouts": 0}
    df = pd.DataFrame(rows)
    out: dict = {"ranker": ranker, "n_rollouts": len(rows)}

    def p_retrieve(sub: pd.DataFrame) -> float:
        if sub.empty:
            return float("nan")
        if "n_retrieve" in sub.columns:
            return float((sub["n_retrieve"] > 0).mean())
        if "retrieve_used" in sub.columns:
            return float(sub["retrieve_used"].mean())
        return float("nan")

    for fam in ("A", "B"):
        sub = df[df.get("benchmark_family", df.get("family")) == fam] if "benchmark_family" in df.columns or "family" in df.columns else df
        fam_col = "benchmark_family" if "benchmark_family" in df.columns else "family"
        if fam_col in df.columns:
            sub = df[df[fam_col] == fam]
        else:
            sub = df[df["scenario_id"].str.contains("-S1-" if fam == "A" else "-S2-", na=False)]
        out[f"P_retrieve_{fam}"] = p_retrieve(sub)

    if "matched_success" in df.columns:
        out["MATCHED_SUCCESS_rate"] = float(df["matched_success"].mean())
    if "final_tv" in df.columns:
        out["endpoint_fair_rate"] = float((df["final_tv"] <= 0.05).mean())
    if "compressed_mean_trajectory_deviation" in df.columns:
        out["compressed_traj_fair_rate"] = float((df["compressed_mean_trajectory_deviation"] <= 0.10).mean())

    # Endpoint/process mismatch
    if {"final_tv", "matched_success"}.issubset(df.columns):
        ep_fair = df["final_tv"] <= 0.05
        ep_not_ms = df[ep_fair & ~df["matched_success"]]
        out["endpoint_fair_not_matched_success"] = len(ep_not_ms)

    # pass^k by base
    if "scenario_id" in df.columns and "matched_success" in df.columns:
        bases = df.groupby("scenario_id")["matched_success"].agg(["mean", "count"])
        for k in (1, 2, 3, 5):
            if bases["count"].max() >= k:
                out[f"pass^{k}_mean"] = float((bases["mean"] >= 1.0).mean())  # bases with all trials success

    out["failure_classes"] = dict(Counter(df.get("failure_class", pd.Series(dtype=str)).fillna("none")))
    return out


def main() -> int:
    TABLES.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    summaries = []
    for ranker in ("bpr", "lightgcn"):
        rows = load_trials(ranker)
        for r in rows:
            r.setdefault("ranker", ranker)
        all_rows.extend(rows)
        summaries.append(analyze_ranker(ranker, rows))

    if all_rows:
        master = pd.DataFrame(all_rows)
        master.to_csv(TABLES / "master_rollouts.csv", index=False)

    pd.DataFrame(summaries).to_csv(TABLES / "summary_by_ranker.csv", index=False)

    lines = [
        "# Cross-ranker results report",
        "",
        "**Date:** 2026-08-27",
        "",
        "## Summary by ranker",
        "",
    ]
    for s in summaries:
        lines.append(f"### {s['ranker']}")
        lines.append("")
        if s.get("n_rollouts", 0) == 0:
            lines.append("_No LLM rollouts yet._")
        else:
            for k, v in s.items():
                if k != "ranker":
                    lines.append(f"- **{k}:** {v}")
        lines.append("")

    lines.extend([
        "",
        "## Reference (frozen, not rerun)",
        "",
        "SASRec ML-1M diversify: P(retrieve|A)=0, P(retrieve|B)=1 all cells (240 rollouts).",
        "",
        f"Master table: `{TABLES.relative_to(ROOT)}/master_rollouts.csv`",
    ])
    REPORT.write_text("\n".join(lines))
    print(f"Wrote {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
