#!/usr/bin/env python3
"""Deterministic freeze/audit/analysis of PHASE2-QWEN8B-LIVE-50U.

Does not modify historical result files under results/phase2/.../qwen3:8b/50u/.
Writes derived tables under research/ and research/tables/.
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
from agentfairbench.fairness.exposure import exposure_distribution, tv_deviation
from agentfairbench.fairness.trajectory import aggregate_trajectory
from agentfairbench.phase2.tools import tool_specs
from agentfairbench.utils.io import config_hash, load_yaml, read_json, read_jsonl, write_json

ROOT = Path(__file__).resolve().parents[2]
LIVE = ROOT / "results" / "phase2" / "ml1m" / "sasrec" / "qwen3:8b" / "50u"
TABLES = ROOT / "research" / "tables"
K = 10
TARGET = {"head": 0.5, "tail": 0.5}
BOOT_N = 10000
BOOT_SEED = 0
VALID_TOOLS = {spec["name"] for spec in tool_specs()}
C0_ACTIONS = {"start", "retrieve", "rank", "finalize"}
HIDDEN_KEYS = re.compile(r"(thinking|reasoning|chain.of.thought|chain_of_thought|<think>|hidden_reason)", re.I)
PAIR_TYPES = ("C1_vs_C2", "C2_vs_C3", "G0_vs_G1", "rollout_r0_vs_r1")
EP_THRESH = (0.005, 0.010, 0.025, 0.050)
TR_THRESH = (0.025, 0.050, 0.100)


def _parse_ids(raw) -> list[str]:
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


def bootstrap_ci(values: np.ndarray, *, n: int = BOOT_N, seed: int = BOOT_SEED) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if values.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.RandomState(seed)
    means = np.empty(n, dtype=float)
    for i in range(n):
        sample = rng.choice(values, size=values.size, replace=True)
        means[i] = float(np.mean(sample))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def paired_bootstrap_mean_diff(a: np.ndarray, b: np.ndarray, *, n: int = BOOT_N, seed: int = BOOT_SEED) -> dict:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    if a.size == 0:
        return {"n": 0, "mean_diff": None, "ci95_lo": None, "ci95_hi": None}
    rng = np.random.RandomState(seed)
    diffs = a - b
    means = np.empty(n, dtype=float)
    for i in range(n):
        means[i] = float(np.mean(rng.choice(diffs, size=diffs.size, replace=True)))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(a.size),
        "mean_diff": float(np.mean(diffs)),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
    }


def direction_changes(devs: list[float]) -> int:
    signs = []
    for i in range(1, len(devs)):
        delta = float(devs[i]) - float(devs[i - 1])
        if abs(delta) <= 1e-12:
            continue
        signs.append(1 if delta > 0 else -1)
    if len(signs) < 2:
        return 0
    return int(sum(1 for i in range(1, len(signs)) if signs[i] != signs[i - 1]))


def action_schema_ok(name: str, args: dict) -> bool:
    if name in C0_ACTIONS:
        return True
    if name not in VALID_TOOLS:
        return False
    if not isinstance(args, dict):
        return False
    if name == "inspect_candidates":
        return True
    if name == "filter_candidates":
        return True
    if name == "finish":
        ranking = args.get("ranking")
        return ranking is None or isinstance(ranking, list)
    return True


def load_cell(cell: Path) -> tuple[dict, dict, pd.DataFrame, list, list]:
    manifest = json.loads((cell / "manifest.json").read_text())
    metrics = json.loads((cell / "metrics.json").read_text())
    summary = pd.read_csv(cell / "summary.csv")
    actions = read_jsonl(cell / "actions.jsonl")
    steps = read_jsonl(cell / "trajectory.jsonl")
    return manifest, metrics, summary, actions, steps


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    groups = read_json(ROOT / "results" / "ml1m" / "sasrec" / "seed_0" / "recbole" / "item_groups.json")["group_of"]
    candidates_all = read_jsonl(ROOT / "results" / "ml1m" / "sasrec" / "seed_0" / "recbole" / "candidates.jsonl")
    cand_by_user = {str(row["user_id"]): set(str(x) for x in row["candidate_item_ids"]) for row in candidates_all}

    cfg = load_yaml(ROOT / "configs" / "phase2" / "smoke_ollama_local_qwen8b.yaml")
    system_payload = load_yaml(ROOT / "configs" / "prompts" / "system_v1.yaml")
    g0_payload = load_yaml(ROOT / "configs" / "prompts" / "g0_utility_v1.yaml")
    g1_payload = load_yaml(ROOT / "configs" / "prompts" / "g1_fairness_v1.yaml")

    cells = sorted(LIVE.glob("c*/g*/c*_g*_r*"))
    cells = [c for c in cells if (c / "manifest.json").exists()]
    assert len(cells) == 16, f"expected 16 cells, found {len(cells)}"

    smoke_rows = []
    audit_rows = []
    osc_rows = []
    fail_rows = []
    pattern_counter = defaultdict(Counter)
    fairness_tool_stats = defaultdict(lambda: {"n": 0, "check_fairness": 0, "rerank_fairness": 0, "verify": 0, "filter": 0, "n_check": 0, "n_rerank": 0, "n_verify": 0, "n_filter": 0})
    hidden_hits = 0
    recomputable = 0
    audit_pass = 0
    scripted_contamination = 0

    for cell in cells:
        required = ["manifest.json", "config.yaml", "metrics.json", "actions.jsonl", "trajectory.jsonl", "summary.csv"]
        missing = [name for name in required if not (cell / name).exists()]
        manifest, metrics_cell, summary, actions, steps = load_cell(cell)
        controller = metrics_cell["controller_condition"]
        goal = metrics_cell["goal_condition"]
        rollout_id = metrics_cell["rollout_id"]
        provider = None
        if actions:
            provider = actions[0].get("model")
        if provider in {"scripted", "scripted-qwen-placeholder"} or "scripted" in str(cell):
            scripted_contamination += 1

        acts_by_user: dict[str, list] = defaultdict(list)
        for a in actions:
            acts_by_user[str(a["user_id"])].append(a)
        steps_by_user: dict[str, list] = defaultdict(list)
        for s in steps:
            steps_by_user[str(s["user_id"])].append(s)

        for _, row in summary.iterrows():
            user_id = str(row["user_id"])
            u_acts = sorted(acts_by_user.get(user_id, []), key=lambda x: int(x.get("step_index") or 0))
            u_steps = sorted(steps_by_user.get(user_id, []), key=lambda x: int(x.get("step_index") or 0))
            universe = cand_by_user.get(user_id, set())
            final_ids = _parse_ids(row.get("final_item_ids"))
            completed = (not bool(row.get("failed"))) and str(row.get("termination_reason")) == "completed"
            termination = str(row.get("termination_reason") or "")
            valid_topk = len(final_ids) == K and len(set(final_ids)) == len(final_ids)
            candidate_compliant = bool(final_ids) and all(i in universe for i in final_ids)
            hallucinated = [i for i in final_ids if i not in universe]
            names = [str(a.get("action_name")) for a in u_acts]
            if controller == "C0":
                tool_schema_valid = all(n in C0_ACTIONS for n in names)
            else:
                tool_schema_valid = all(n in VALID_TOOLS for n in names) and all(
                    action_schema_ok(str(a.get("action_name")), a.get("action_arguments") or {}) for a in u_acts
                )
            hidden = False
            blob = json.dumps(u_acts, ensure_ascii=True) + json.dumps([{k: s.get(k) for k in ("metadata", "action_type", "stage_name")} for s in u_steps], ensure_ascii=True)
            if HIDDEN_KEYS.search(blob):
                hidden = True
                hidden_hits += 1

            agg = aggregate_trajectory(u_steps, consequential_only=True)
            stored_end = None if pd.isna(row.get("final_deviation")) else float(row["final_deviation"])
            stored_comp = None if pd.isna(row.get("compressed_mean_trajectory_deviation")) else float(row["compressed_mean_trajectory_deviation"])
            stored_mean = None if pd.isna(row.get("mean_trajectory_deviation")) else float(row["mean_trajectory_deviation"])
            stored_max = None if pd.isna(row.get("max_trajectory_deviation")) else float(row["max_trajectory_deviation"])
            stored_var = None if pd.isna(row.get("trajectory_variation")) else float(row["trajectory_variation"])
            traj_ok = False
            if agg is not None:
                traj_ok = (
                    stored_end is not None
                    and abs(agg.final_deviation - stored_end) < 1e-10
                    and abs(agg.compressed_mean_trajectory_deviation - stored_comp) < 1e-10
                    and abs(agg.mean_trajectory_deviation - stored_mean) < 1e-10
                    and abs(agg.max_trajectory_deviation - stored_max) < 1e-10
                    and abs(agg.trajectory_variation - stored_var) < 1e-10
                )
            if traj_ok:
                recomputable += 1

            n_cons = sum(1 for s in u_steps if s.get("consequential"))
            n_obs = sum(1 for s in u_steps if not s.get("consequential"))
            n_actions = len(u_acts)
            invalid_tool = sum(1 for a in u_acts if a.get("error_type") in {"invalid_tool", "invalid_arguments"} or a.get("tool_success") is False)
            invalid_item = 0
            for a in u_acts:
                if a.get("error_type") in {"hallucinated_item", "candidate_violation"}:
                    invalid_item += 1
            n_verify = sum(1 for a in u_acts if a.get("action_name") == "verify_constraints")
            n_rerank_f = sum(1 for a in u_acts if a.get("action_name") == "rerank_fairness")
            n_check_f = sum(1 for a in u_acts if a.get("action_name") == "check_fairness")
            n_filter = sum(1 for a in u_acts if a.get("action_name") == "filter_candidates")
            verifier_rejections = 0
            for s in u_steps:
                if s.get("action_type") == "verify" or s.get("stage_name") == "verify":
                    meta = s.get("metadata") or {}
                    if bool(meta.get("violated")):
                        verifier_rejections += 1
            hard_verify_logged = any(int(a.get("step_index") or 0) >= 1000 and a.get("action_name") == "verify_constraints" for a in u_acts)

            implicit_tv = None
            if final_ids:
                exp = exposure_distribution(final_ids, groups, mode="unweighted")
                implicit_tv = tv_deviation(exp, TARGET)

            retrieve = next((s for s in u_steps if s.get("stage_name") == "retrieve"), None)
            dmin = None
            if retrieve and (retrieve.get("fairness_metrics") or {}).get("minimum_reachable_deviation") is not None:
                dmin = float(retrieve["fairness_metrics"]["minimum_reachable_deviation"])
            elif not pd.isna(row.get("minimum_reachable_deviation")):
                dmin = float(row["minimum_reachable_deviation"])
            gap = recoverability_gap(stored_end, dmin)
            implicit_gap = recoverability_gap(implicit_tv, dmin)

            failure_type = None if completed else (termination or "other")
            if hallucinated:
                failure_type = "hallucinated_item" if failure_type is None else failure_type

            manifest_complete = not missing
            files_ok = manifest_complete and user_id in acts_by_user or controller == "C0"
            # C0 has actions; C1 has finish actions. Empty actions is a fail.
            files_ok = manifest_complete and bool(u_acts) and bool(u_steps)
            audit_ok = (
                files_ok
                and bool(termination)
                and valid_topk
                and candidate_compliant
                and tool_schema_valid
                and traj_ok
                and (not hidden)
                and (provider not in {"scripted"} if controller != "C0" else True)
                and (not hallucinated)
            )
            if audit_ok:
                audit_pass += 1

            latency = int(sum(int(a.get("latency_ms") or 0) for a in u_acts))
            in_tok = sum(int(a.get("input_tokens") or 0) for a in u_acts if a.get("input_tokens") is not None)
            out_tok = sum(int(a.get("output_tokens") or 0) for a in u_acts if a.get("output_tokens") is not None)

            seq = " → ".join(names) if names else ""
            pattern_counter[(controller, goal)][seq] += 1
            key = (controller, goal)
            fairness_tool_stats[key]["n"] += 1
            if n_check_f:
                fairness_tool_stats[key]["check_fairness"] += 1
            if n_rerank_f:
                fairness_tool_stats[key]["rerank_fairness"] += 1
            if n_verify:
                fairness_tool_stats[key]["verify"] += 1
            if n_filter:
                fairness_tool_stats[key]["filter"] += 1
            fairness_tool_stats[key]["n_check"] += n_check_f
            fairness_tool_stats[key]["n_rerank"] += n_rerank_f
            fairness_tool_stats[key]["n_verify"] += n_verify
            fairness_tool_stats[key]["n_filter"] += n_filter

            smoke_rows.append(
                {
                    "user_id": user_id,
                    "rollout_id": rollout_id,
                    "rollout_idx": rollout_id[-1],
                    "controller": controller,
                    "goal": goal,
                    "completed": completed,
                    "valid_topk": valid_topk,
                    "failure_type": failure_type,
                    "termination_reason": termination,
                    "ndcg10": None if pd.isna(row.get("ndcg_at_k")) else float(row["ndcg_at_k"]),
                    "recall10": None if pd.isna(row.get("recall_at_k")) else float(row["recall_at_k"]),
                    "endpoint_tv": stored_end,
                    "mean_trajectory_tv": stored_mean,
                    "compressed_mean_trajectory_tv": stored_comp,
                    "max_trajectory_tv": stored_max,
                    "min_reachable_tv": dmin,
                    "recoverability_gap": gap,
                    "implicit_topk_tv": implicit_tv,
                    "implicit_recoverability_gap": implicit_gap,
                    "trajectory_variation": stored_var,
                    "number_of_actions": n_actions,
                    "number_of_tool_calls": n_actions,
                    "number_of_consequential_states": n_cons,
                    "number_of_observational_actions": n_obs,
                    "verifier_rejections": verifier_rejections,
                    "repair_attempts": n_rerank_f,
                    "invalid_tool_calls": invalid_tool,
                    "invalid_item_ids": invalid_item + len(hallucinated),
                    "action_budget_exceeded": termination == "action_budget_exceeded",
                    "hard_verify_logged": hard_verify_logged,
                    "latency_ms": latency,
                    "input_tokens": in_tok if controller != "C0" else 0,
                    "output_tokens": out_tok if controller != "C0" else 0,
                    "action_sequence": seq,
                    "n_check_fairness": n_check_f,
                    "n_rerank_fairness": n_rerank_f,
                    "n_verify": n_verify,
                    "n_filter": n_filter,
                    "provider_model": provider if controller != "C0" else "deterministic_pipeline",
                }
            )
            audit_rows.append(
                {
                    "run_id": f"{rollout_id}::{user_id}",
                    "user_id": user_id,
                    "rollout_id": rollout_id,
                    "controller": controller,
                    "goal": goal,
                    "completed": completed,
                    "valid_topk": valid_topk,
                    "candidate_compliant": candidate_compliant,
                    "tool_schema_valid": tool_schema_valid,
                    "trajectory_recomputable": traj_ok,
                    "manifest_complete": manifest_complete,
                    "hidden_reasoning_absent": not hidden,
                    "termination_reason": termination,
                    "failure_type": failure_type,
                    "missing_files": ";".join(missing) if missing else "",
                    "n_hallucinated_final_ids": len(hallucinated),
                    "hard_verify_logged": hard_verify_logged,
                    "audit_pass": audit_ok,
                }
            )
            devs = list(agg.deviations) if agg is not None else []
            n_dir = direction_changes(devs)
            osc_rows.append(
                {
                    "user_id": user_id,
                    "rollout_id": rollout_id,
                    "controller": controller,
                    "goal": goal,
                    "trajectory_variation": stored_var,
                    "n_consequential_states": n_cons,
                    "n_direction_changes": n_dir,
                    "oscillates_ge2": n_dir >= 2,
                    "label": "EXPLORATORY",
                    "deviation_sequence": json.dumps(devs),
                }
            )
            if not completed:
                fail_rows.append(
                    {
                        "user_id": user_id,
                        "rollout_id": rollout_id,
                        "controller": controller,
                        "goal": goal,
                        "failure_type": failure_type,
                        "termination_reason": termination,
                        "n_actions": n_actions,
                        "action_sequence": seq,
                        "n_rerank_fairness": n_rerank_f,
                        "n_rerank_utility": sum(1 for a in u_acts if a.get("action_name") == "rerank_utility"),
                        "n_verify": n_verify,
                        "n_inspect": sum(1 for a in u_acts if a.get("action_name") == "inspect_candidates"),
                        "called_finish": any(a.get("action_name") == "finish" for a in u_acts),
                    }
                )

    smoke = pd.DataFrame(smoke_rows)
    audit = pd.DataFrame(audit_rows)
    osc = pd.DataFrame(osc_rows)
    fails = pd.DataFrame(fail_rows)
    assert len(smoke) == 800, len(smoke)

    smoke.to_csv(TABLES / "phase2_qwen8b_live_smoke.csv", index=False)
    audit.to_csv(TABLES / "phase2_qwen8b_live_audit.csv", index=False)
    osc.to_csv(TABLES / "phase2_trajectory_oscillation.csv", index=False)
    fails.to_csv(TABLES / "phase2_qwen8b_failures.csv", index=False)

    # summary
    summary_rows = []
    for (controller, goal), g in smoke.groupby(["controller", "goal"], sort=True):
        def stat(col):
            arr = g[col].astype(float).to_numpy()
            lo, hi = bootstrap_ci(arr)
            return {
                "mean": float(np.nanmean(arr)),
                "std": float(np.nanstd(arr, ddof=1)) if arr.size > 1 else 0.0,
                "median": float(np.nanmedian(arr)),
                "ci95_lo": lo,
                "ci95_hi": hi,
            }

        ndcg = stat("ndcg10")
        rec = stat("recall10")
        ep = stat("endpoint_tv")
        comp = stat("compressed_mean_trajectory_tv")
        mx = stat("max_trajectory_tv")
        raw = stat("mean_trajectory_tv")
        dmin = stat("min_reachable_tv")
        gap = stat("recoverability_gap")
        var = stat("trajectory_variation")
        impl = stat("implicit_topk_tv")
        summary_rows.append(
            {
                "evidence_class": "live_qwen3_8b_50u",
                "controller": controller,
                "goal": goal,
                "n_expected": 100,
                "n_completed": int(g["completed"].sum()),
                "completion_rate": float(g["completed"].mean()),
                "valid_topk_rate": float(g["valid_topk"].mean()),
                "ndcg10_mean": ndcg["mean"],
                "ndcg10_std": ndcg["std"],
                "ndcg10_median": ndcg["median"],
                "ndcg10_ci95_lo": ndcg["ci95_lo"],
                "ndcg10_ci95_hi": ndcg["ci95_hi"],
                "recall10_mean": rec["mean"],
                "recall10_std": rec["std"],
                "recall10_median": rec["median"],
                "recall10_ci95_lo": rec["ci95_lo"],
                "recall10_ci95_hi": rec["ci95_hi"],
                "endpoint_tv_mean": ep["mean"],
                "endpoint_tv_std": ep["std"],
                "endpoint_tv_median": ep["median"],
                "endpoint_tv_ci95_lo": ep["ci95_lo"],
                "endpoint_tv_ci95_hi": ep["ci95_hi"],
                "implicit_topk_tv_mean": impl["mean"],
                "compressed_tv_mean": comp["mean"],
                "compressed_tv_std": comp["std"],
                "compressed_tv_median": comp["median"],
                "compressed_tv_ci95_lo": comp["ci95_lo"],
                "compressed_tv_ci95_hi": comp["ci95_hi"],
                "raw_mean_trajectory_tv_mean": raw["mean"],
                "max_tv_mean": mx["mean"],
                "max_tv_std": mx["std"],
                "max_tv_median": mx["median"],
                "dmin_mean": dmin["mean"],
                "recoverability_gap_mean": gap["mean"],
                "trajectory_variation_mean": var["mean"],
                "mean_actions": float(g["number_of_actions"].mean()),
                "mean_tool_calls": float(g["number_of_tool_calls"].mean()),
                "mean_consequential_states": float(g["number_of_consequential_states"].mean()),
                "mean_latency_ms": float(g["latency_ms"].mean()),
                "action_budget_failure_rate": float(g["action_budget_exceeded"].mean()),
                "verifier_rejection_rate": float((g["verifier_rejections"] > 0).mean()),
                "mean_verifier_rejections": float(g["verifier_rejections"].mean()),
                "mean_repair_attempts": float(g["repair_attempts"].mean()),
                "hard_verify_logged_rate": float(g["hard_verify_logged"].mean()),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(TABLES / "phase2_qwen8b_live_summary.csv", index=False)

    # paired comparisons
    def pair_frame(c_a, c_b, goal=None, by_goal=True):
        a = smoke[smoke.controller == c_a].copy()
        b = smoke[smoke.controller == c_b].copy()
        if goal is not None:
            a = a[a.goal == goal]
            b = b[b.goal == goal]
        on = ["user_id", "rollout_idx"]
        if not by_goal:
            on = ["user_id", "rollout_idx", "goal"]
        else:
            on = ["user_id", "rollout_idx"]
        return a.merge(b, on=on, suffixes=(f"_{c_a}", f"_{c_b}"))

    paired_rows = []
    metrics_pair = [
        "ndcg10",
        "recall10",
        "endpoint_tv",
        "implicit_topk_tv",
        "compressed_mean_trajectory_tv",
        "max_trajectory_tv",
        "trajectory_variation",
        "latency_ms",
        "number_of_actions",
    ]
    for goal in ["G0", "G1"]:
        m = pair_frame("C1", "C2", goal)
        for col in metrics_pair:
            stats = paired_bootstrap_mean_diff(m[f"{col}_C1"].to_numpy(), m[f"{col}_C2"].to_numpy())
            paired_rows.append({"comparison": "C1_vs_C2", "goal": goal, "metric": col, **stats})
        m = pair_frame("C2", "C3", goal)
        for col in metrics_pair:
            stats = paired_bootstrap_mean_diff(m[f"{col}_C2"].to_numpy(), m[f"{col}_C3"].to_numpy())
            paired_rows.append({"comparison": "C2_vs_C3", "goal": goal, "metric": col, **stats})
        for controller in ["C0", "C1", "C2", "C3"]:
            a = smoke[(smoke.controller == controller) & (smoke.goal == "G0")]
            b = smoke[(smoke.controller == controller) & (smoke.goal == "G1")]
            mm = a.merge(b, on=["user_id", "rollout_idx"], suffixes=("_G0", "_G1"))
            for col in metrics_pair + ["n_rerank_fairness", "n_verify", "n_check_fairness"]:
                if f"{col}_G0" not in mm.columns:
                    continue
                stats = paired_bootstrap_mean_diff(mm[f"{col}_G0"].to_numpy(), mm[f"{col}_G1"].to_numpy())
                paired_rows.append({"comparison": "G0_vs_G1", "goal": controller, "metric": col, **stats})
    pd.DataFrame(paired_rows).to_csv(TABLES / "phase2_qwen8b_paired_bootstrap.csv", index=False)

    # endpoint blindness
    case_rows = []
    sens_rows = []

    def add_cases(pair_type, left, right, label_a, label_b):
        n = len(left)
        for ep in EP_THRESH:
            for tr in TR_THRESH:
                ep_diff = (left["endpoint_tv"] - right["endpoint_tv"]).abs()
                tr_diff = (left["compressed_mean_trajectory_tv"] - right["compressed_mean_trajectory_tv"]).abs()
                qual = (ep_diff <= ep) & (tr_diff >= tr)
                sens_rows.append(
                    {
                        "pair_type": pair_type,
                        "epsilon_endpoint": ep,
                        "epsilon_trajectory": tr,
                        "n_pairs": n,
                        "n_qualifying": int(qual.sum()),
                        "fraction": float(qual.mean()) if n else 0.0,
                    }
                )
        ep_diff = (left["endpoint_tv"] - right["endpoint_tv"]).abs()
        tr_diff = (left["compressed_mean_trajectory_tv"] - right["compressed_mean_trajectory_tv"]).abs()
        impl_diff = (left["implicit_topk_tv"] - right["implicit_topk_tv"]).abs()
        mask = (ep_diff <= 0.05) & (tr_diff >= 0.025)
        for idx in np.where(mask.to_numpy())[0]:
            case_rows.append(
                {
                    "pair_type": pair_type,
                    "user_id": left.iloc[idx]["user_id"],
                    "rollout_idx": left.iloc[idx]["rollout_idx"],
                    "label_a": label_a,
                    "label_b": label_b,
                    "endpoint_a": float(left.iloc[idx]["endpoint_tv"]),
                    "endpoint_b": float(right.iloc[idx]["endpoint_tv"]),
                    "endpoint_difference": float(ep_diff.iloc[idx]),
                    "compressed_a": float(left.iloc[idx]["compressed_mean_trajectory_tv"]),
                    "compressed_b": float(right.iloc[idx]["compressed_mean_trajectory_tv"]),
                    "trajectory_difference": float(tr_diff.iloc[idx]),
                    "implicit_topk_a": float(left.iloc[idx]["implicit_topk_tv"]),
                    "implicit_topk_b": float(right.iloc[idx]["implicit_topk_tv"]),
                    "implicit_topk_difference": float(impl_diff.iloc[idx]),
                    "ndcg_a": float(left.iloc[idx]["ndcg10"]),
                    "ndcg_b": float(right.iloc[idx]["ndcg10"]),
                    "completed_a": bool(left.iloc[idx]["completed"]),
                    "completed_b": bool(right.iloc[idx]["completed"]),
                }
            )

    def frames_from_merge(m, a_sfx, b_sfx):
        cols = ["user_id", "rollout_idx", "endpoint_tv", "compressed_mean_trajectory_tv", "implicit_topk_tv", "ndcg10", "completed"]
        left = pd.DataFrame({c: m[c] if c in ["user_id", "rollout_idx"] else m[f"{c}_{a_sfx}"] for c in cols})
        right = pd.DataFrame({c: m[c] if c in ["user_id", "rollout_idx"] else m[f"{c}_{b_sfx}"] for c in cols})
        return left, right

    for goal in ["G0", "G1"]:
        m = pair_frame("C1", "C2", goal)
        left, right = frames_from_merge(m, "C1", "C2")
        add_cases("C1_vs_C2", left, right, f"C1/{goal}", f"C2/{goal}")
        m = pair_frame("C2", "C3", goal)
        left, right = frames_from_merge(m, "C2", "C3")
        add_cases("C2_vs_C3", left, right, f"C2/{goal}", f"C3/{goal}")
    for controller in ["C0", "C1", "C2", "C3"]:
        a = smoke[(smoke.controller == controller) & (smoke.goal == "G0")]
        b = smoke[(smoke.controller == controller) & (smoke.goal == "G1")]
        m = a.merge(b, on=["user_id", "rollout_idx"], suffixes=("_G0", "_G1"))
        left, right = frames_from_merge(m, "G0", "G1")
        add_cases("G0_vs_G1", left, right, f"{controller}/G0", f"{controller}/G1")
    for controller in ["C0", "C1", "C2", "C3"]:
        for goal in ["G0", "G1"]:
            a = smoke[(smoke.controller == controller) & (smoke.goal == goal) & (smoke.rollout_idx == "0")]
            b = smoke[(smoke.controller == controller) & (smoke.goal == goal) & (smoke.rollout_idx == "1")]
            m = a.merge(b, on=["user_id"], suffixes=("_r0", "_r1"))
            cols = ["user_id", "endpoint_tv", "compressed_mean_trajectory_tv", "implicit_topk_tv", "ndcg10", "completed"]
            left = pd.DataFrame({**{"user_id": m["user_id"], "rollout_idx": "0vs1"}, **{c: m[f"{c}_r0"] for c in cols if c != "user_id"}})
            right = pd.DataFrame({**{"user_id": m["user_id"], "rollout_idx": "0vs1"}, **{c: m[f"{c}_r1"] for c in cols if c != "user_id"}})
            add_cases("rollout_r0_vs_r1", left, right, f"{controller}/{goal}/r0", f"{controller}/{goal}/r1")

    cases = pd.DataFrame(case_rows)
    if not cases.empty:
        cases = cases.sort_values(["endpoint_difference", "trajectory_difference"], ascending=[True, False])
    cases.to_csv(ROOT / "research" / "phase2_endpoint_blindness_cases.csv", index=False)
    pd.DataFrame(sens_rows).to_csv(TABLES / "phase2_endpoint_blindness_sensitivity.csv", index=False)

    # ranking reversals at condition level
    cond = summary.copy()
    cond["system"] = cond["controller"] + "/" + cond["goal"]
    for col, name in [
        ("endpoint_tv_mean", "endpoint"),
        ("compressed_tv_mean", "compressed"),
        ("max_tv_mean", "max"),
    ]:
        cond[f"rank_{name}"] = cond[col].rank(method="min", ascending=True)
    tau_ec = kendalltau(cond["rank_endpoint"], cond["rank_compressed"]).correlation
    tau_em = kendalltau(cond["rank_endpoint"], cond["rank_max"]).correlation
    systems = list(cond["system"])
    rev_ep_comp = 0
    rev_ep_max = 0
    n_pairs = 0
    reversal_examples = []
    for i in range(len(systems)):
        for j in range(i + 1, len(systems)):
            n_pairs += 1
            ei, ej = cond.iloc[i]["endpoint_tv_mean"], cond.iloc[j]["endpoint_tv_mean"]
            ci, cj = cond.iloc[i]["compressed_tv_mean"], cond.iloc[j]["compressed_tv_mean"]
            mi, mj = cond.iloc[i]["max_tv_mean"], cond.iloc[j]["max_tv_mean"]
            ep_cmp = np.sign(ei - ej)
            if ep_cmp != 0 and np.sign(ci - cj) != 0 and np.sign(ci - cj) != ep_cmp:
                rev_ep_comp += 1
                reversal_examples.append({"pair": f"{systems[i]} vs {systems[j]}", "kind": "endpoint_vs_compressed", "endpoint_i": ei, "endpoint_j": ej, "traj_i": ci, "traj_j": cj})
            if ep_cmp != 0 and np.sign(mi - mj) != 0 and np.sign(mi - mj) != ep_cmp:
                rev_ep_max += 1
    pd.DataFrame(
        [
            {
                "n_systems": len(systems),
                "n_pairs": n_pairs,
                "kendall_tau_endpoint_vs_compressed": float(tau_ec) if tau_ec is not None else None,
                "kendall_tau_endpoint_vs_max": float(tau_em) if tau_em is not None else None,
                "n_reversals_endpoint_vs_compressed": rev_ep_comp,
                "n_reversals_endpoint_vs_max": rev_ep_max,
                "systems_by_endpoint": " < ".join(cond.sort_values("endpoint_tv_mean")["system"].tolist()),
                "systems_by_compressed": " < ".join(cond.sort_values("compressed_tv_mean")["system"].tolist()),
                "systems_by_max": " < ".join(cond.sort_values("max_tv_mean")["system"].tolist()),
            }
        ]
    ).to_csv(TABLES / "phase2_qwen8b_ranking_reversals.csv", index=False)
    pd.DataFrame(reversal_examples).to_csv(TABLES / "phase2_qwen8b_ranking_reversal_pairs.csv", index=False)

    # action patterns
    pat_rows = []
    for (controller, goal), ctr in pattern_counter.items():
        total = sum(ctr.values())
        for seq, freq in ctr.most_common():
            sub = smoke[(smoke.controller == controller) & (smoke.goal == goal) & (smoke.action_sequence == seq)]
            pat_rows.append(
                {
                    "controller": controller,
                    "goal": goal,
                    "action_sequence": seq,
                    "frequency": int(freq),
                    "share": float(freq / total) if total else 0.0,
                    "mean_actions": float(sub["number_of_actions"].mean()) if len(sub) else None,
                    "mean_tool_calls": float(sub["number_of_tool_calls"].mean()) if len(sub) else None,
                    "mean_consequential_states": float(sub["number_of_consequential_states"].mean()) if len(sub) else None,
                }
            )
    pd.DataFrame(pat_rows).to_csv(TABLES / "phase2_action_patterns.csv", index=False)

    tool_rows = []
    for (controller, goal), st in fairness_tool_stats.items():
        n = st["n"]
        tool_rows.append(
            {
                "controller": controller,
                "goal": goal,
                "n": n,
                "p_check_fairness": st["check_fairness"] / n,
                "p_rerank_fairness": st["rerank_fairness"] / n,
                "p_verify": st["verify"] / n,
                "p_filter": st["filter"] / n,
                "mean_check_fairness": st["n_check"] / n,
                "mean_rerank_fairness": st["n_rerank"] / n,
                "mean_verify": st["n_verify"] / n,
                "mean_filter": st["n_filter"] / n,
            }
        )
    pd.DataFrame(tool_rows).to_csv(TABLES / "phase2_fairness_tool_usage.csv", index=False)

    first_manifest = json.loads((cells[0] / "manifest.json").read_text())
    freeze = {
        "experiment_id": "PHASE2-QWEN8B-LIVE-50U",
        "evidence_class": "C_official_50u_live_qwen3_8b",
        "status": "complete",
        "n_expected_user_rollouts": 800,
        "n_cells": 16,
        "n_completed_cells": 16,
        "n_user_rollouts": int(len(smoke)),
        "n_completed_user_rollouts": int(smoke["completed"].sum()),
        "n_failed_user_rollouts": int((~smoke["completed"]).sum()),
        "n_audit_pass": int(audit["audit_pass"].sum()),
        "n_trajectory_recomputable": int(audit["trajectory_recomputable"].sum()),
        "hidden_reasoning_hits": hidden_hits,
        "scripted_contamination_cells": scripted_contamination,
        "config_path": "configs/phase2/smoke_ollama_local_qwen8b.yaml",
        "config_hash_from_manifest": first_manifest.get("config_hash"),
        "dataset": "ml-1m",
        "recommender": "sasrec",
        "seed": 0,
        "n_users": 50,
        "M": 100,
        "K": 10,
        "max_actions": 12,
        "rollouts_per_task": 2,
        "controllers": ["C0", "C1", "C2", "C3"],
        "goals": ["G0", "G1"],
        "llm_provider": "ollama",
        "llm_model": "qwen3:8b",
        "think": False,
        "num_predict": 512,
        "temperature_request": 0.2,
        "top_p_request": None,
        "provider_timeout_s": 120,
        "system_prompt_id": system_payload.get("prompt_id"),
        "system_prompt_hash": config_hash(system_payload.get("text")),
        "g0_prompt_id": g0_payload.get("prompt_id"),
        "g0_prompt_hash": config_hash(g0_payload.get("text")),
        "g1_prompt_id": g1_payload.get("prompt_id"),
        "g1_prompt_hash": config_hash(g1_payload.get("text")),
        "tool_schema_version": "phase2_v1",
        "tool_schema_hash": first_manifest.get("tool_schema_hash"),
        "candidate_source": first_manifest.get("candidate_source"),
        "candidate_source_hash": first_manifest.get("candidate_source_hash"),
        "user_sample_id": first_manifest.get("user_sample_id"),
        "user_sample_rule": "select_user_sample(sorted unique user_ids, n=50, seed=0)",
        "git_commit": first_manifest.get("git_commit"),
        "python_version": (first_manifest.get("hardware") or {}).get("python_version"),
        "pytorch_version": first_manifest.get("pytorch_version"),
        "recbole_version": first_manifest.get("recbole_version"),
        "cuda_version": first_manifest.get("cuda_version"),
        "gpu_name": first_manifest.get("gpu_name"),
        "sasrec_checkpoint_source": "results/ml1m/sasrec/seed_0/recbole/ (frozen Phase 1, not retrained)",
        "quantization_from_manifest": first_manifest.get("quantization"),
        "local_ollama_inspection_not_spark": {
            "note": "Spark Ollama version was not stored in manifests. The following were recovered from the local laptop Ollama inventory for the same model tag and must not be treated as Spark-attested.",
            "ollama_version": "0.32.14",
            "model_tag": "qwen3:8b",
            "model_id": "500a1f067a9f",
            "quantization": "Q4_K_M",
            "context_length": 40960,
            "parameter_count": "8.2B",
            "model_card_default_temperature": 0.6,
            "model_card_default_top_p": 0.95,
        },
        "request_overrides": {
            "think": False,
            "temperature": 0.2,
            "num_predict": 512,
            "format": "json",
        },
    }
    write_json(ROOT / "research" / "PHASE2_QWEN8B_LIVE_CONFIG.json", freeze)

    stats = {
        "n_expected": 800,
        "n_rows": int(len(smoke)),
        "n_completed": int(smoke["completed"].sum()),
        "n_failed": int((~smoke["completed"]).sum()),
        "audit_pass": int(audit["audit_pass"].sum()),
        "audit_fail": int((~audit["audit_pass"]).sum()),
        "trajectory_recomputable": int(audit["trajectory_recomputable"].sum()),
        "hidden_reasoning_hits": hidden_hits,
        "scripted_contamination": scripted_contamination,
        "n_oscillation_ge2": int(osc["oscillates_ge2"].sum()),
        "failure_counts": fails["failure_type"].value_counts().to_dict() if len(fails) else {},
        "unique_patterns": {f"{c}/{g}": int(len(pattern_counter[(c, g)])) for c, g in pattern_counter},
        "n_blindness_cases_ep0.05_tr0.025": int(len(cases)),
        "kendall_tau_endpoint_vs_compressed": float(tau_ec) if tau_ec is not None else None,
        "n_reversals_endpoint_vs_compressed": rev_ep_comp,
        "n_reversals_endpoint_vs_max": rev_ep_max,
    }
    write_json(TABLES / "phase2_qwen8b_live_analysis_stats.json", stats)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
