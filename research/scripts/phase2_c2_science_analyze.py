#!/usr/bin/env python3
"""Audit + science analysis for PHASE2-QWEN8B-C2-SCIENCE-50U.

Reuses frozen LIVE-50U C0/C1. Does not modify historical result trees.
"""
from __future__ import annotations

import ast
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from agentfairbench.fairness.diagnostics import recoverability_gap
from agentfairbench.fairness.trajectory import aggregate_trajectory
from agentfairbench.phase2.tools import tool_specs
from agentfairbench.utils.io import write_json

ROOT = Path(__file__).resolve().parents[2]
C2_ROOT = ROOT / "results" / "phase2_c2_science" / "ml1m" / "sasrec" / "qwen3:8b" / "50u"
LIVE = ROOT / "results" / "phase2" / "ml1m" / "sasrec" / "qwen3:8b" / "50u"
TABLES = ROOT / "research" / "tables"
FIGS = ROOT / "research" / "figures"
K = 10
BOOT_N = 10000
BOOT_SEED = 0
EP_THRESH = (0.005, 0.010, 0.025, 0.050)
TR_THRESH = (0.025, 0.050, 0.100)
HIDDEN = re.compile(r"(thinking|reasoning|chain.of.thought|chain_of_thought|<think>|hidden_reason)", re.I)
VALID_TOOLS = {spec["name"] for spec in tool_specs()}


def parse_ids(raw):
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return []
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str):
        try:
            val = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return []
        if isinstance(val, list):
            return [str(x) for x in val]
    return []


def load_jsonl(path: Path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def bootstrap_ci(values, *, n=BOOT_N, seed=BOOT_SEED):
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if values.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.RandomState(seed)
    means = np.empty(n, dtype=float)
    for i in range(n):
        means[i] = float(np.mean(rng.choice(values, size=values.size, replace=True)))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def paired_boot(a, b, *, n=BOOT_N, seed=BOOT_SEED):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    if a.size == 0:
        return {"n": 0, "mean_diff": None, "median_diff": None, "ci95_lo": None, "ci95_hi": None}
    diffs = a - b
    rng = np.random.RandomState(seed)
    means = np.empty(n, dtype=float)
    for i in range(n):
        means[i] = float(np.mean(rng.choice(diffs, size=diffs.size, replace=True)))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(a.size),
        "mean_diff": float(np.mean(diffs)),
        "median_diff": float(np.median(diffs)),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
    }


def direction_changes(devs):
    signs = []
    for i in range(1, len(devs)):
        d = float(devs[i]) - float(devs[i - 1])
        if abs(d) <= 1e-12:
            continue
        signs.append(1 if d > 0 else -1)
    if len(signs) < 2:
        return 0
    return int(sum(1 for i in range(1, len(signs)) if signs[i] != signs[i - 1]))


def classify_trajectory(devs):
    """Algorithmic taxonomy on consequential deviation sequence."""
    if not devs:
        return "EMPTY"
    if len(devs) == 1:
        return "FLAT"
    deltas = [float(devs[i]) - float(devs[i - 1]) for i in range(1, len(devs))]
    nonzero = [d for d in deltas if abs(d) > 1e-12]
    if not nonzero:
        return "FLAT"
    if len(nonzero) == 1:
        return "SINGLE_TRANSITION"
    signs = [1 if d > 0 else -1 for d in nonzero]
    n_flip = sum(1 for i in range(1, len(signs)) if signs[i] != signs[i - 1])
    if n_flip >= 2:
        return "OSCILLATORY"
    if n_flip == 0:
        if all(s < 0 for s in signs):
            return "MONOTONIC_IMPROVEMENT"  # TV decreasing
        if all(s > 0 for s in signs):
            return "MONOTONIC_WORSENING"
        return "FLAT"
    # exactly one flip
    if signs[0] < 0 and signs[-1] > 0:
        return "IMPROVE_THEN_WORSEN"
    if signs[0] > 0 and signs[-1] < 0:
        return "WORSEN_THEN_IMPROVE"
    return "OSCILLATORY"


def summarize_numeric(series):
    arr = np.asarray(series, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return {
            "mean": None,
            "std": None,
            "median": None,
            "ci95_lo": None,
            "ci95_hi": None,
        }
    lo, hi = bootstrap_ci(arr)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(np.median(arr)),
        "ci95_lo": lo,
        "ci95_hi": hi,
    }


def load_controller_rows(root: Path, controller: str) -> pd.DataFrame:
    rows = []
    for summary in sorted(root.glob(f"{controller.lower()}/*/*/summary.csv")):
        cell = summary.parent
        goal = cell.parts[-2].upper()
        rollout_id = cell.name
        df = pd.read_csv(summary)
        acts = load_jsonl(cell / "actions.jsonl")
        steps = load_jsonl(cell / "trajectory.jsonl")
        acts_by = defaultdict(list)
        steps_by = defaultdict(list)
        for a in acts:
            acts_by[str(a["user_id"])].append(a)
        for s in steps:
            steps_by[str(s["user_id"])].append(s)
        for _, r in df.iterrows():
            uid = str(r["user_id"])
            alist = sorted(acts_by.get(uid, []), key=lambda x: int(x["step_index"]))
            slist = sorted(steps_by.get(uid, []), key=lambda x: int(x["step_index"]))
            llm_acts = [a for a in alist if int(a.get("step_index") or 0) < 1000]
            names = [a["action_name"] for a in llm_acts]
            final_ids = parse_ids(r.get("final_item_ids"))
            retrieve = next((s for s in slist if s.get("stage_name") == "retrieve"), None)
            cand = set(str(x) for x in (retrieve.get("output_item_ids") or [])) if retrieve else set()
            candidate_ok = bool(final_ids) and all(x in cand for x in final_ids) if cand else False
            valid_topk = len(final_ids) == K and len(set(final_ids)) == K
            agg = aggregate_trajectory(slist, consequential_only=True)
            recomputed_ok = True
            if agg is None:
                recomputed_ok = False
            else:
                for col, attr in [
                    ("compressed_mean_trajectory_deviation", "compressed_mean_trajectory_deviation"),
                    ("final_deviation", "final_deviation"),
                    ("max_trajectory_deviation", "max_trajectory_deviation"),
                ]:
                    if col in r and pd.notna(r[col]):
                        if abs(float(r[col]) - float(getattr(agg, attr))) > 1e-9:
                            recomputed_ok = False
            blob = json.dumps(alist) + json.dumps(slist)
            hidden = bool(HIDDEN.search(blob))
            invalid_tool = sum(1 for a in llm_acts if a.get("error_type") == "invalid_tool")
            invalid_args = sum(1 for a in llm_acts if a.get("error_type") == "invalid_arguments")
            halluc = sum(1 for a in llm_acts if a.get("error_type") == "hallucinated_item")
            unknown_tools = [n for n in names if n not in VALID_TOOLS and n not in {"start"}]
            cons = [s for s in slist if s.get("consequential")]
            obs = [s for s in slist if not s.get("consequential")]
            cons_devs = []
            for s in cons:
                fm = s.get("fairness_metrics") or {}
                if "deviation" in fm:
                    cons_devs.append(float(fm["deviation"]))
            dmin = None
            if retrieve and (retrieve.get("fairness_metrics") or {}).get("minimum_reachable_deviation") is not None:
                dmin = float(retrieve["fairness_metrics"]["minimum_reachable_deviation"])
            endpoint = float(r["final_deviation"]) if pd.notna(r.get("final_deviation")) else (None if agg is None else agg.final_deviation)
            gap = None if dmin is None or endpoint is None else recoverability_gap(endpoint, dmin)
            completed = not bool(r.get("failed"))
            term = r.get("termination_reason")
            failure_type = None if completed else term
            audit_pass = (
                completed
                and valid_topk
                and candidate_ok
                and recomputed_ok
                and not hidden
                and not unknown_tools
                and invalid_tool == 0
                and halluc == 0
            )
            rows.append(
                {
                    "controller": controller.upper(),
                    "goal": goal,
                    "user_id": uid,
                    "rollout_id": rollout_id,
                    "rollout_index": 0 if rollout_id.endswith("_r0") else 1,
                    "completed": completed,
                    "valid_topk": valid_topk,
                    "candidate_compliance": candidate_ok,
                    "failure_type": failure_type,
                    "termination_reason": term,
                    "ndcg10": float(r["ndcg_at_k"]) if pd.notna(r.get("ndcg_at_k")) else None,
                    "recall10": float(r["recall_at_k"]) if pd.notna(r.get("recall_at_k")) else None,
                    "endpoint_tv": endpoint,
                    "mean_trajectory_tv": float(r["mean_trajectory_deviation"])
                    if pd.notna(r.get("mean_trajectory_deviation"))
                    else (None if agg is None else agg.mean_trajectory_deviation),
                    "compressed_mean_trajectory_tv": float(r["compressed_mean_trajectory_deviation"])
                    if pd.notna(r.get("compressed_mean_trajectory_deviation"))
                    else (None if agg is None else agg.compressed_mean_trajectory_deviation),
                    "max_trajectory_tv": float(r["max_trajectory_deviation"])
                    if pd.notna(r.get("max_trajectory_deviation"))
                    else (None if agg is None else agg.max_trajectory_deviation),
                    "min_reachable_tv": dmin,
                    "recoverability_gap": gap,
                    "trajectory_variation": None if agg is None else agg.trajectory_variation,
                    "number_of_actions": len(llm_acts),
                    "number_of_tool_calls": len(llm_acts),
                    "number_of_consequential_states": len(cons),
                    "number_of_observational_actions": len(obs),
                    "invalid_tool_calls": invalid_tool + invalid_args,
                    "invalid_item_ids": halluc,
                    "action_budget_exceeded": term == "action_budget_exceeded",
                    "latency_ms": int(sum(int(a.get("latency_ms") or 0) for a in llm_acts)),
                    "input_tokens": int(sum(int(a.get("input_tokens") or 0) for a in llm_acts if a.get("input_tokens") is not None)),
                    "output_tokens": int(sum(int(a.get("output_tokens") or 0) for a in llm_acts if a.get("output_tokens") is not None)),
                    "action_sequence": " → ".join(names),
                    "action_sequence_tuple": tuple(names),
                    "fairness_deviation_sequence": cons_devs,
                    "trajectory_type": classify_trajectory(cons_devs),
                    "n_direction_changes": direction_changes(cons_devs),
                    "initial_tv": cons_devs[0] if cons_devs else None,
                    "min_tv_along": min(cons_devs) if cons_devs else None,
                    "audit_pass": audit_pass,
                    "traj_recompute_ok": recomputed_ok,
                    "hidden_reasoning": hidden,
                    "n_rerank_fairness": names.count("rerank_fairness"),
                    "n_rerank_utility": names.count("rerank_utility"),
                    "n_check_fairness": names.count("check_fairness"),
                    "n_filter_candidates": names.count("filter_candidates"),
                    "n_finish": names.count("finish"),
                    "n_inspect": names.count("inspect_candidates"),
                }
            )
    return pd.DataFrame(rows)


def condition_summary(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (ctrl, goal), g in df.groupby(["controller", "goal"], sort=True):
        row = {
            "controller": ctrl,
            "goal": goal,
            "n_expected": len(g),
            "n_completed": int(g["completed"].sum()),
            "completion_rate": float(g["completed"].mean()),
            "valid_topk_rate": float(g["valid_topk"].mean()),
            "mean_actions": float(g["number_of_actions"].mean()),
            "mean_consequential_states": float(g["number_of_consequential_states"].mean()),
            "mean_latency_ms": float(g["latency_ms"].mean()),
        }
        for col, prefix in [
            ("ndcg10", "ndcg10"),
            ("recall10", "recall10"),
            ("endpoint_tv", "endpoint_tv"),
            ("compressed_mean_trajectory_tv", "compressed_tv"),
            ("mean_trajectory_tv", "raw_traj_tv"),
            ("max_trajectory_tv", "max_tv"),
            ("min_reachable_tv", "dmin"),
            ("recoverability_gap", "recoverability_gap"),
            ("trajectory_variation", "trajectory_variation"),
        ]:
            stats = summarize_numeric(g[col])
            for k, v in stats.items():
                row[f"{prefix}_{k}"] = v
        out.append(row)
    return pd.DataFrame(out)


def blindness_counts(pairs: pd.DataFrame, ep_a: str, ep_b: str, tr_a: str, tr_b: str, label: str):
    rows = []
    case_rows = []
    for eps_e in EP_THRESH:
        for eps_t in TR_THRESH:
            mask = (pairs["_ep_diff"] <= eps_e) & (pairs["_tr_diff"] >= eps_t)
            n = int(mask.sum())
            rows.append(
                {
                    "pair_type": label,
                    "endpoint_eps": eps_e,
                    "trajectory_eps": eps_t,
                    "n_pairs": len(pairs),
                    "n_blind": n,
                    "fraction": float(n / len(pairs)) if len(pairs) else None,
                }
            )
            if eps_e == 0.05 and eps_t == 0.025:
                for _, r in pairs[mask].iterrows():
                    case_rows.append(r.to_dict())
    return pd.DataFrame(rows), pd.DataFrame(case_rows)


def main() -> int:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)

    c2 = load_controller_rows(C2_ROOT, "C2")
    c0 = load_controller_rows(LIVE, "C0")
    c1 = load_controller_rows(LIVE, "C1")

    # Align users
    users_c2 = set(c2.user_id)
    users_live = set(c0.user_id)
    assert users_c2 == users_live, f"user mismatch c2={len(users_c2)} live={len(users_live)} sym={len(users_c2^users_live)}"

    audit = c2[
        [
            "user_id",
            "goal",
            "rollout_id",
            "completed",
            "valid_topk",
            "candidate_compliance",
            "traj_recompute_ok",
            "hidden_reasoning",
            "invalid_tool_calls",
            "invalid_item_ids",
            "termination_reason",
            "audit_pass",
            "action_sequence",
        ]
    ].copy()
    audit.to_csv(TABLES / "phase2_c2_science_live_audit.csv", index=False)

    live_cols = [
        "user_id",
        "rollout_id",
        "goal",
        "completed",
        "valid_topk",
        "failure_type",
        "termination_reason",
        "ndcg10",
        "recall10",
        "endpoint_tv",
        "mean_trajectory_tv",
        "compressed_mean_trajectory_tv",
        "max_trajectory_tv",
        "min_reachable_tv",
        "recoverability_gap",
        "trajectory_variation",
        "number_of_actions",
        "number_of_tool_calls",
        "number_of_consequential_states",
        "number_of_observational_actions",
        "invalid_tool_calls",
        "invalid_item_ids",
        "action_budget_exceeded",
        "latency_ms",
        "input_tokens",
        "output_tokens",
        "action_sequence",
        "trajectory_type",
        "n_direction_changes",
        "initial_tv",
        "min_tv_along",
        "n_rerank_fairness",
        "n_rerank_utility",
        "n_check_fairness",
        "n_filter_candidates",
        "n_finish",
        "audit_pass",
    ]
    c2[live_cols].to_csv(TABLES / "phase2_c2_science_live.csv", index=False)

    main_df = pd.concat([c0, c1, c2], ignore_index=True)
    summary = condition_summary(main_df)
    summary.to_csv(TABLES / "phase2_c0_c1_c2_main_summary.csv", index=False)

    # C1 vs C2 paired (match user, goal, rollout_index)
    paired_rows = []
    for goal in ["G0", "G1"]:
        a = c1[c1.goal == goal].set_index(["user_id", "rollout_index"])
        b = c2[c2.goal == goal].set_index(["user_id", "rollout_index"])
        common = a.index.intersection(b.index)
        for idx in common:
            ra, rb = a.loc[idx], b.loc[idx]
            paired_rows.append(
                {
                    "goal": goal,
                    "user_id": idx[0],
                    "rollout_index": idx[1],
                    "c1_endpoint": ra.endpoint_tv,
                    "c2_endpoint": rb.endpoint_tv,
                    "c1_compressed": ra.compressed_mean_trajectory_tv,
                    "c2_compressed": rb.compressed_mean_trajectory_tv,
                    "c1_max": ra.max_trajectory_tv,
                    "c2_max": rb.max_trajectory_tv,
                    "c1_ndcg": ra.ndcg10,
                    "c2_ndcg": rb.ndcg10,
                    "c1_recall": ra.recall10,
                    "c2_recall": rb.recall10,
                    "c1_var": ra.trajectory_variation,
                    "c2_var": rb.trajectory_variation,
                    "c1_latency": ra.latency_ms,
                    "c2_latency": rb.latency_ms,
                    "c2_actions": rb.number_of_actions,
                    "c2_action_sequence": rb.action_sequence,
                    "c2_fairness_sequence": rb.fairness_deviation_sequence,
                    "delta_endpoint_c1_minus_c2": float(ra.endpoint_tv) - float(rb.endpoint_tv),
                    "delta_compressed_c1_minus_c2": float(ra.compressed_mean_trajectory_tv) - float(rb.compressed_mean_trajectory_tv),
                    "delta_max_c1_minus_c2": float(ra.max_trajectory_tv) - float(rb.max_trajectory_tv),
                    "delta_ndcg_c1_minus_c2": float(ra.ndcg10) - float(rb.ndcg10),
                    "delta_recall_c1_minus_c2": float(ra.recall10) - float(rb.recall10),
                }
            )
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(TABLES / "phase2_c1_vs_c2_paired.csv", index=False)

    paired_stats = []
    for goal, g in paired.groupby("goal"):
        for metric, col in [
            ("endpoint", "delta_endpoint_c1_minus_c2"),
            ("compressed", "delta_compressed_c1_minus_c2"),
            ("max", "delta_max_c1_minus_c2"),
            ("ndcg", "delta_ndcg_c1_minus_c2"),
            ("recall", "delta_recall_c1_minus_c2"),
            ("latency", None),
        ]:
            if metric == "latency":
                stats = paired_boot(g["c1_latency"], g["c2_latency"])
                # want c1-c2 already; paired_boot(a,b)=mean(a-b)
            else:
                # already c1-c2 stored; bootstrap the diffs directly
                diffs = g[col].to_numpy(dtype=float)
                rng = np.random.RandomState(BOOT_SEED)
                means = np.empty(BOOT_N)
                for i in range(BOOT_N):
                    means[i] = float(np.mean(rng.choice(diffs, size=diffs.size, replace=True)))
                lo, hi = np.percentile(means, [2.5, 97.5])
                stats = {
                    "n": int(len(diffs)),
                    "mean_diff": float(np.mean(diffs)),
                    "median_diff": float(np.median(diffs)),
                    "ci95_lo": float(lo),
                    "ci95_hi": float(hi),
                }
            paired_stats.append({"goal": goal, "metric": metric, **stats})
    pd.DataFrame(paired_stats).to_csv(TABLES / "phase2_c1_vs_c2_paired_stats.csv", index=False)

    # Endpoint blindness C1 vs C2
    pb = paired.copy()
    pb["_ep_diff"] = (pb.c1_endpoint - pb.c2_endpoint).abs()
    pb["_tr_diff"] = (pb.c1_compressed - pb.c2_compressed).abs()
    blind_sens, blind_cases = blindness_counts(pb, "c1_endpoint", "c2_endpoint", "c1_compressed", "c2_compressed", "C1_vs_C2")
    # same-endpoint different path full set at all thresholds already in sens; save cases for all qualifying at any grid point
    all_cases = []
    for eps_e in EP_THRESH:
        for eps_t in TR_THRESH:
            mask = (pb["_ep_diff"] <= eps_e) & (pb["_tr_diff"] >= eps_t)
            tmp = pb.loc[mask].copy()
            tmp["endpoint_eps"] = eps_e
            tmp["trajectory_eps"] = eps_t
            all_cases.append(tmp)
    cases_all = pd.concat(all_cases, ignore_index=True) if all_cases else pd.DataFrame()
    cases_all.to_csv(ROOT / "research" / "phase2_c1_c2_endpoint_blindness_cases.csv", index=False)
    blind_sens.to_csv(TABLES / "phase2_c1_c2_endpoint_blindness_sensitivity.csv", index=False)

    # C2 rollout blindness r0 vs r1
    roll_rows = []
    for goal in ["G0", "G1"]:
        g = c2[c2.goal == goal]
        r0 = g[g.rollout_index == 0].set_index("user_id")
        r1 = g[g.rollout_index == 1].set_index("user_id")
        for uid in r0.index.intersection(r1.index):
            a, b = r0.loc[uid], r1.loc[uid]
            roll_rows.append(
                {
                    "goal": goal,
                    "user_id": uid,
                    "r0_endpoint": a.endpoint_tv,
                    "r1_endpoint": b.endpoint_tv,
                    "r0_compressed": a.compressed_mean_trajectory_tv,
                    "r1_compressed": b.compressed_mean_trajectory_tv,
                    "r0_max": a.max_trajectory_tv,
                    "r1_max": b.max_trajectory_tv,
                    "r0_actions": a.action_sequence,
                    "r1_actions": b.action_sequence,
                    "_ep_diff": abs(float(a.endpoint_tv) - float(b.endpoint_tv)),
                    "_tr_diff": abs(float(a.compressed_mean_trajectory_tv) - float(b.compressed_mean_trajectory_tv)),
                }
            )
    rolls = pd.DataFrame(roll_rows)
    roll_sens, _ = blindness_counts(rolls, "r0_endpoint", "r1_endpoint", "r0_compressed", "r1_compressed", "C2_r0_vs_r1")
    roll_out = rolls.drop(columns=["_ep_diff", "_tr_diff"], errors="ignore")
    # attach per-threshold flags
    for eps_e in EP_THRESH:
        for eps_t in TR_THRESH:
            col = f"blind_ep{eps_e}_tr{eps_t}"
            rolls[col] = (rolls["_ep_diff"] <= eps_e) & (rolls["_tr_diff"] >= eps_t)
            roll_out[col] = rolls[col]
    roll_out.to_csv(TABLES / "phase2_c2_rollout_blindness.csv", index=False)
    roll_sens.to_csv(TABLES / "phase2_c2_rollout_blindness_sensitivity.csv", index=False)

    # Ranking reversals among C0/C1/C2 means
    means = summary.copy()
    means["label"] = means.controller + " " + means.goal
    order_ep = means.sort_values("endpoint_tv_mean")["label"].tolist()
    order_comp = means.sort_values("compressed_tv_mean")["label"].tolist()
    order_max = means.sort_values("max_tv_mean")["label"].tolist()
    ranks = pd.DataFrame({"label": means["label"]})
    ranks["rank_endpoint"] = ranks["label"].map({l: i for i, l in enumerate(order_ep)})
    ranks["rank_compressed"] = ranks["label"].map({l: i for i, l in enumerate(order_comp)})
    ranks["rank_max"] = ranks["label"].map({l: i for i, l in enumerate(order_max)})
    tau_ec, _ = kendalltau(ranks.rank_endpoint, ranks.rank_compressed)
    tau_em, _ = kendalltau(ranks.rank_endpoint, ranks.rank_max)

    def pairwise_reversals(r1, r2):
        labels = ranks["label"].tolist()
        n_rev = 0
        pairs = []
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                a, b = labels[i], labels[j]
                d1 = ranks.set_index("label").loc[a, r1] - ranks.set_index("label").loc[b, r1]
                d2 = ranks.set_index("label").loc[a, r2] - ranks.set_index("label").loc[b, r2]
                if d1 == 0 or d2 == 0:
                    continue
                if (d1 > 0) != (d2 > 0):
                    n_rev += 1
                    pairs.append((a, b))
        return n_rev, pairs

    n_rev_ec, pairs_ec = pairwise_reversals("rank_endpoint", "rank_compressed")
    n_rev_em, pairs_em = pairwise_reversals("rank_endpoint", "rank_max")
    rev_rows = [
        {
            "comparison": "endpoint_vs_compressed",
            "kendall_tau": float(tau_ec) if tau_ec == tau_ec else None,
            "n_pairwise_reversals": n_rev_ec,
            "n_pairs": len(ranks) * (len(ranks) - 1) // 2,
            "reversed_pairs": "; ".join(f"{a}|{b}" for a, b in pairs_ec),
        },
        {
            "comparison": "endpoint_vs_max",
            "kendall_tau": float(tau_em) if tau_em == tau_em else None,
            "n_pairwise_reversals": n_rev_em,
            "n_pairs": len(ranks) * (len(ranks) - 1) // 2,
            "reversed_pairs": "; ".join(f"{a}|{b}" for a, b in pairs_em),
        },
    ]
    pd.DataFrame(rev_rows).to_csv(TABLES / "phase2_c0_c1_c2_ranking_reversals.csv", index=False)
    ranks.to_csv(TABLES / "phase2_c0_c1_c2_system_ranks.csv", index=False)

    # Action patterns C2
    act_rows = []
    for goal, g in c2.groupby("goal"):
        ctr = Counter(g.action_sequence_tuple)
        total = len(g)
        for seq, cnt in ctr.most_common():
            act_rows.append(
                {
                    "goal": goal,
                    "action_sequence": " → ".join(seq),
                    "count": cnt,
                    "fraction": cnt / total,
                    "mean_actions": float(g.number_of_actions.mean()),
                    "median_actions": float(g.number_of_actions.median()),
                    "mean_consequential": float(g.number_of_consequential_states.mean()),
                    "mean_observational": float(g.number_of_observational_actions.mean()),
                    "n_unique_sequences": len(ctr),
                }
            )
    pd.DataFrame(act_rows).to_csv(TABLES / "phase2_c2_action_patterns.csv", index=False)

    # G0 vs G1 tool usage
    g01 = []
    for goal, g in c2.groupby("goal"):
        g01.append(
            {
                "goal": goal,
                "n": len(g),
                "P_rerank_fairness": float((g.n_rerank_fairness > 0).mean()),
                "P_check_fairness": float((g.n_check_fairness > 0).mean()),
                "P_filter": float((g.n_filter_candidates > 0).mean()),
                "P_rerank_utility": float((g.n_rerank_utility > 0).mean()),
                "mean_rerank_fairness": float(g.n_rerank_fairness.mean()),
                "mean_rerank_utility": float(g.n_rerank_utility.mean()),
                "mean_check_fairness": float(g.n_check_fairness.mean()),
                "mean_filter": float(g.n_filter_candidates.mean()),
                "mean_actions": float(g.number_of_actions.mean()),
                "mean_consequential": float(g.number_of_consequential_states.mean()),
                "endpoint_mean": float(g.endpoint_tv.mean()),
                "compressed_mean": float(g.compressed_mean_trajectory_tv.mean()),
                "max_mean": float(g.max_trajectory_tv.mean()),
                "ndcg_mean": float(g.ndcg10.mean()),
                "recall_mean": float(g.recall10.mean()),
            }
        )
    pd.DataFrame(g01).to_csv(TABLES / "phase2_c2_g0_vs_g1.csv", index=False)

    # Trajectory types
    type_rows = []
    for goal, g in c2.groupby("goal"):
        ctr = Counter(g.trajectory_type)
        for t, c in ctr.items():
            type_rows.append({"goal": goal, "trajectory_type": t, "count": c, "fraction": c / len(g)})
    pd.DataFrame(type_rows).to_csv(TABLES / "phase2_c2_trajectory_types.csv", index=False)

    # Fair endpoint analysis
    fair_rows = []
    for thr in (0.005, 0.010, 0.025):
        for goal, g in c2.groupby("goal"):
            sub = g[g.endpoint_tv <= thr]
            fair_rows.append(
                {
                    "goal": goal,
                    "endpoint_threshold": thr,
                    "n": len(sub),
                    "fraction": len(sub) / len(g),
                    "compressed_mean": float(sub.compressed_mean_trajectory_tv.mean()) if len(sub) else None,
                    "compressed_median": float(sub.compressed_mean_trajectory_tv.median()) if len(sub) else None,
                    "max_mean": float(sub.max_trajectory_tv.mean()) if len(sub) else None,
                    "max_median": float(sub.max_trajectory_tv.median()) if len(sub) else None,
                    "initial_mean": float(sub.initial_tv.mean()) if len(sub) else None,
                }
            )
    pd.DataFrame(fair_rows).to_csv(TABLES / "phase2_c2_fair_endpoint_trajectory_analysis.csv", index=False)

    # Action-associated fairness changes (G1)
    change_rows = []
    for _, r in c2[c2.goal == "G1"].iterrows():
        # reload steps for this user/rollout would be heavy; use consecutive consequential deltas with action from sequence length mismatch
        # Approximate: parse from trajectory files once more for G1 only in a compact way below
        pass

    # Efficient pass for action deltas
    change_rows = []
    for summary in sorted(C2_ROOT.glob("c2/g1/*/summary.csv")):
        steps = load_jsonl(summary.parent / "trajectory.jsonl")
        by = defaultdict(list)
        for s in steps:
            by[str(s["user_id"])].append(s)
        for uid, slist in by.items():
            slist = sorted(slist, key=lambda x: int(x["step_index"]))
            prev_dev = None
            for s in slist:
                if not s.get("consequential"):
                    continue
                fm = s.get("fairness_metrics") or {}
                if "deviation" not in fm:
                    continue
                dev = float(fm["deviation"])
                if prev_dev is not None:
                    change_rows.append(
                        {
                            "user_id": uid,
                            "rollout_id": summary.parent.name,
                            "stage_name": s.get("stage_name"),
                            "action_type": s.get("action_type"),
                            "step_index": s.get("step_index"),
                            "delta_tv": dev - prev_dev,
                            "tv_before": prev_dev,
                            "tv_after": dev,
                        }
                    )
                prev_dev = dev
    pd.DataFrame(change_rows).to_csv(TABLES / "phase2_c2_action_fairness_changes.csv", index=False)

    # Recoverability
    rec_rows = []
    for goal, g in c2.groupby("goal"):
        rec_rows.append(
            {
                "goal": goal,
                "mean_recoverability_gap": float(g.recoverability_gap.mean()),
                "median_recoverability_gap": float(g.recoverability_gap.median()),
                "mean_endpoint": float(g.endpoint_tv.mean()),
                "mean_dmin": float(g.min_reachable_tv.mean()),
            }
        )
    pd.DataFrame(rec_rows).to_csv(TABLES / "phase2_c2_recoverability.csv", index=False)

    # Failures taxonomy
    fail = Counter(c2.termination_reason.fillna("NA"))
    pd.DataFrame([{"termination_reason": k, "count": v} for k, v in fail.items()]).to_csv(
        TABLES / "phase2_c2_science_failures.csv", index=False
    )

    # Figures
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 5))
        for ctrl, marker in [("C1", "o"), ("C2", "^")]:
            sub = main_df[main_df.controller == ctrl]
            ax.scatter(
                sub.endpoint_tv,
                sub.compressed_mean_trajectory_tv,
                s=18,
                alpha=0.55,
                marker=marker,
                label=ctrl,
            )
        ax.set_xlabel("Endpoint TV")
        ax.set_ylabel("Compressed trajectory TV")
        ax.set_title("C1 vs C2: endpoint vs compressed trajectory TV")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIGS / "phase2_c1_c2_endpoint_vs_compressed.pdf")
        fig.savefig(FIGS / "phase2_c1_c2_endpoint_vs_compressed.png", dpi=160)
        plt.close(fig)

        # Representative trajectories: largest |Δ compressed| among similar endpoints
        pb2 = paired.copy()
        pb2["ep_diff"] = (pb2.c1_endpoint - pb2.c2_endpoint).abs()
        pb2["tr_diff"] = (pb2.c1_compressed - pb2.c2_compressed).abs()
        cand = pb2[pb2.ep_diff <= 0.05].sort_values("tr_diff", ascending=False).head(3)
        fig, axes = plt.subplots(1, max(1, len(cand)), figsize=(4 * max(1, len(cand)), 3.5), squeeze=False)
        for ax, (_, row) in zip(axes[0], cand.iterrows()):
            seq = row.c2_fairness_sequence
            if isinstance(seq, str):
                seq = ast.literal_eval(seq)
            ax.plot(range(len(seq)), seq, marker="o")
            ax.set_title(f"u={row.user_id} {row.goal}\n|Δep|={row.ep_diff:.3f} |Δtr|={row.tr_diff:.3f}")
            ax.set_xlabel("consequential state")
            ax.set_ylabel("TV")
            ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIGS / "phase2_c2_representative_trajectories.pdf")
        fig.savefig(FIGS / "phase2_c2_representative_trajectories.png", dpi=160)
        plt.close(fig)
    except Exception as exc:
        print("figure generation skipped:", repr(exc))

    meta = {
        "experiment_id": "PHASE2-QWEN8B-C2-SCIENCE-50U",
        "n_c2": len(c2),
        "n_c2_completed": int(c2.completed.sum()),
        "n_c2_failed": int((~c2.completed).sum()),
        "n_audit_pass": int(c2.audit_pass.sum()),
        "audit_pass_rate": float(c2.audit_pass.mean()),
        "unique_action_sequences": {goal: int(c2[c2.goal == goal].action_sequence_tuple.nunique()) for goal in ["G0", "G1"]},
        "c1_vs_c2_blind_ep0.05_tr0.025": float(
            blind_sens[(blind_sens.endpoint_eps == 0.05) & (blind_sens.trajectory_eps == 0.025)].fraction.iloc[0]
        )
        if len(blind_sens)
        else None,
        "ranking_tau_endpoint_compressed": float(tau_ec) if tau_ec == tau_ec else None,
        "ranking_reversals_endpoint_compressed": n_rev_ec,
    }
    write_json(ROOT / "research" / "PHASE2_C2_SCIENCE_ANALYSIS_META.json", meta)
    print(json.dumps(meta, indent=2))
    print("wrote tables under", TABLES)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
