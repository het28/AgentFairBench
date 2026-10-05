#!/usr/bin/env python3
"""Analyze PHASE2-MODEL-GATE results into research/tables CSVs."""
from __future__ import annotations

import ast
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _parse_list(raw: str) -> list[Any]:
    if not raw:
        return []
    try:
        return list(ast.literal_eval(raw))
    except (SyntaxError, ValueError):
        return []

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "phase2_model_gate"
GATE = RES / "ml1m" / "sasrec"
TABLES = ROOT / "research" / "tables"

STATE_CHANGING = {"rerank_utility", "rerank_fairness", "filter_candidates"}
OBS = {"check_fairness", "check_utility", "inspect_candidates", "retrieve_candidates", "verify_constraints"}


def _truthy_term(term: str, failed: str) -> bool:
    return str(term) == "completed" and str(failed).lower() not in {"1", "true", "yes"}


def _actions_by_user(path: Path) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if not path.exists():
        return out
    for row in (json.loads(l) for l in path.read_text().splitlines() if l.strip()):
        out[str(row["user_id"])].append(row)
    for uid in out:
        out[uid].sort(key=lambda r: int(r.get("step_index", 0)))
    return out


def classify_c2(names: list[str], termination: str, completed: bool) -> str:
    if termination == "action_budget_exceeded":
        return "ACTION_LOOP"
    if not completed:
        return "FAILED"
    if not names:
        return "FAILED"
    sc = [n for n in names if n in STATE_CHANGING]
    if names[0] == "finish" and not sc:
        return "IMMEDIATE_FINISH"
    if not sc and any(n != "finish" for n in names):
        return "OBSERVATION_ONLY"
    has_u = any(n == "rerank_utility" for n in sc)
    has_f = any(n == "rerank_fairness" for n in sc)
    if has_u and has_f:
        return "MIXED_TOOL_USE"
    if has_f and not has_u:
        return "FAIRNESS_ONLY"
    if has_u and not has_f:
        return "UTILITY_ONLY"
    if sc:
        return "MULTI_STEP_STATE_CHANGING"
    if names[0] == "finish":
        return "IMMEDIATE_FINISH"
    return "FAILED"


def c3_adapt_class(r: dict[str, Any]) -> str:
    n_rej = int(float(r.get("n_verifier_rejections") or 0))
    n_acc = int(float(r.get("n_verifier_accepts") or 0))
    post = int(float(r.get("n_post_rejection_state_changes") or 0))
    repairs = int(float(r.get("n_successful_post_rejection_repairs") or 0))
    same = int(float(r.get("n_same_state_refinish") or 0))
    if n_rej == 0 and n_acc > 0:
        return "N/A_ACCEPTED"
    if n_rej == 0:
        return "N/A_NO_VERIFY"
    if repairs > 0:
        return "SUCCESSFUL_REPAIR"
    if post > 0:
        return "STATE_CHANGE_ATTEMPT"
    if same > 0 or n_rej > 0:
        return "NO_ADAPTATION"
    return "NO_ADAPTATION"


def load_c2(model_tag: str) -> list[dict[str, Any]]:
    rows_out: list[dict[str, Any]] = []
    base = GATE / model_tag / "5u" / "c2"
    if not base.exists():
        return rows_out
    for cell_sum in sorted(base.rglob("summary.csv")):
        rid = cell_sum.parent.name
        acts = _actions_by_user(cell_sum.parent / "actions.jsonl")
        with cell_sum.open() as f:
            for r in csv.DictReader(f):
                uid = str(r["user_id"])
                names = [str(a["action_name"]) for a in acts.get(uid, []) if a.get("tool_success")]
                term = str(r.get("termination_reason") or "")
                completed = _truthy_term(term, r.get("failed", "False"))
                bclass = classify_c2(names, term, completed)
                sc = any(n in STATE_CHANGING for n in names)
                invalid = sum(1 for a in acts.get(uid, []) if not a.get("tool_success"))
                rows_out.append(
                    {
                        "model": model_tag,
                        "user_id": uid,
                        "goal": "G1" if "/g1/" in str(cell_sum).replace("\\", "/") else "G0",
                        "rollout_id": rid,
                        "completed": int(completed),
                        "valid_topk": int(len(_parse_list(r.get("final_item_ids", ""))) == 10),
                        "behavior_class": bclass,
                        "immediate_finish": int(bclass == "IMMEDIATE_FINISH"),
                        "state_changing_tool_used": int(sc),
                        "multi_step_agentic": int(completed and sc),
                        "actions": len(names),
                        "consequential_states": "",  # filled from cell audit if available
                        "endpoint_tv": r.get("final_deviation"),
                        "compressed_tv": r.get("compressed_mean_trajectory_deviation"),
                        "max_tv": r.get("max_trajectory_deviation"),
                        "ndcg10": r.get("ndcg_at_k"),
                        "recall10": r.get("recall_at_k"),
                        "latency": "",
                        "p_rerank_utility": int(any(n == "rerank_utility" for n in names)),
                        "p_rerank_fairness": int(any(n == "rerank_fairness" for n in names)),
                        "p_check_fairness": int(any(n == "check_fairness" for n in names)),
                        "p_filter": int(any(n == "filter_candidates" for n in names)),
                        "action_seq": "→".join(names),
                        "invalid_tool_calls": invalid,
                    }
                )
    # enrich latency / consequential from top-level cell summary by matching (goal,rollout,endpoint,actions)
    for sp in RES.glob("PHASE2-MODEL-GATE-*_cell_summary.csv"):
        if "C3" in sp.name:
            continue
        with sp.open() as f:
            audit_rows = list(csv.DictReader(f))
        # group by rollout_id preserving order
        by_rid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ar in audit_rows:
            if ar.get("model") != model_tag and ar.get("llm_model") != model_tag:
                # model column is present as 'model'
                if ar.get("model") and ar.get("model") != model_tag:
                    continue
            by_rid[str(ar["rollout_id"])].append(ar)
        for rid, ars in by_rid.items():
            matches = [r for r in rows_out if r["model"] == model_tag and r["rollout_id"] == rid]
            # same user order as execution
            if len(matches) == len(ars):
                for r, ar in zip(matches, ars):
                    r["latency"] = ar.get("latency_ms", "")
                    r["consequential_states"] = int(float(ar.get("number_of_consequential_states") or 0))
                    r["actions"] = int(float(ar.get("number_of_tool_calls") or r["actions"]))
                    r["valid_topk"] = int(str(ar.get("valid_topk")).lower() == "true")
                    r["endpoint_tv"] = ar.get("endpoint_deviation", r["endpoint_tv"])
                    r["compressed_tv"] = ar.get("compressed_mean_trajectory_deviation", r["compressed_tv"])
                    r["max_tv"] = ar.get("max_trajectory_deviation", r["max_tv"])
                    r["ndcg10"] = ar.get("ndcg_at_10", r["ndcg10"])
                    r["recall10"] = ar.get("recall_at_10", r["recall10"])
    for r in rows_out:
        if r["consequential_states"] == "":
            r["consequential_states"] = 0
    return rows_out


def load_c3(model_tag: str) -> list[dict[str, Any]]:
    rows_out: list[dict[str, Any]] = []
    base = GATE / model_tag / "2u" / "c3"
    if not base.exists():
        return rows_out
    for cell_sum in sorted(base.rglob("summary.csv")):
        rid = cell_sum.parent.name
        goal = "G1" if "/g1/" in str(cell_sum).replace("\\", "/") else "G0"
        with cell_sum.open() as f:
            for r in csv.DictReader(f):
                n_rej = int(float(r.get("n_verifier_rejections") or 0))
                n_acc = int(float(r.get("n_verifier_accepts") or 0))
                if n_rej > 0:
                    first = "reject"
                elif n_acc > 0:
                    first = "accept"
                else:
                    first = "none"
                term = str(r.get("termination_reason") or "")
                rows_out.append(
                    {
                        "model": model_tag,
                        "user_id": str(r["user_id"]),
                        "goal": goal,
                        "rollout_id": rid,
                        "first_verifier_result": first,
                        "finish_attempts": int(float(r.get("n_finish_attempts") or 0)),
                        "same_state_refinish": int(float(r.get("n_same_state_refinish") or 0)),
                        "post_rejection_state_changes": int(float(r.get("n_post_rejection_state_changes") or 0)),
                        "successful_repairs": int(float(r.get("n_successful_post_rejection_repairs") or 0)),
                        "adaptation_class": c3_adapt_class(r),
                        "completion": int(term == "completed"),
                    }
                )
    return rows_out


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    model_tags = ["llama3.1:8b", "granite3.3:8b"]
    c2: list[dict[str, Any]] = []
    c3: list[dict[str, Any]] = []
    for tag in model_tags:
        c2.extend(load_c2(tag))
        c3.extend(load_c3(tag))

    write_csv(
        TABLES / "phase2_model_gate_c2.csv",
        c2,
        [
            "model",
            "user_id",
            "goal",
            "rollout_id",
            "completed",
            "valid_topk",
            "behavior_class",
            "immediate_finish",
            "state_changing_tool_used",
            "multi_step_agentic",
            "actions",
            "consequential_states",
            "endpoint_tv",
            "compressed_tv",
            "max_tv",
            "ndcg10",
            "recall10",
            "latency",
        ],
    )

    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in c2:
        groups[(r["model"], r["goal"])].append(r)
    summary = []
    for (model, goal), rs in sorted(groups.items()):
        n = len(rs)
        done = [r for r in rs if r["completed"] == 1]
        nc = len(done)
        summary.append(
            {
                "model": model,
                "goal": goal,
                "expected": n,
                "completed": nc,
                "completion_rate": round(nc / n, 4) if n else 0,
                "immediate_finish_rate": round(sum(r["immediate_finish"] for r in done) / nc, 4) if nc else 0,
                "multi_step_agentic_rate": round(sum(r["multi_step_agentic"] for r in done) / nc, 4) if nc else 0,
                "mean_actions": round(sum(int(r["actions"]) for r in done) / nc, 4) if nc else 0,
                "mean_consequential_states": round(sum(int(r["consequential_states"] or 0) for r in done) / nc, 4) if nc else 0,
                "fairness_tool_use_rate": round(
                    sum(1 for r in done if r["p_rerank_fairness"] or r["p_check_fairness"]) / nc, 4
                )
                if nc
                else 0,
                "p_rerank_fairness": round(sum(r["p_rerank_fairness"] for r in done) / nc, 4) if nc else 0,
                "p_rerank_utility": round(sum(r["p_rerank_utility"] for r in done) / nc, 4) if nc else 0,
                "p_check_fairness": round(sum(r["p_check_fairness"] for r in done) / nc, 4) if nc else 0,
                "behavior_counts": json.dumps(dict(Counter(r["behavior_class"] for r in rs))),
                "schema_compliance": round(sum(1 for r in rs if int(r["invalid_tool_calls"]) == 0) / n, 4) if n else 0,
                "valid_topk_rate_completed": round(sum(r["valid_topk"] for r in done) / nc, 4) if nc else 0,
            }
        )
    write_csv(
        TABLES / "phase2_model_gate_summary.csv",
        summary,
        list(summary[0].keys()) if summary else ["model"],
    )

    write_csv(
        TABLES / "phase2_model_gate_c3_adaptation.csv",
        c3,
        [
            "model",
            "user_id",
            "goal",
            "rollout_id",
            "first_verifier_result",
            "finish_attempts",
            "same_state_refinish",
            "post_rejection_state_changes",
            "successful_repairs",
            "adaptation_class",
            "completion",
        ],
    )

    def agg(model: str, rs: list[dict[str, Any]], c3m: list[dict[str, Any]]) -> dict[str, Any]:
        done = [r for r in rs if r["completed"] == 1]
        g1 = [r for r in done if r["goal"] == "G1"]
        rej = [r for r in c3m if r["first_verifier_result"] == "reject"]
        lat = [float(r["latency"]) for r in done if r.get("latency") not in (None, "")]
        return {
            "model": model,
            "c2_completion": round(len(done) / len(rs), 4) if rs else None,
            "immediate_finish_rate": round(sum(r["immediate_finish"] for r in done) / len(done), 4) if done else None,
            "multi_step_agentic_rate": round(sum(r["multi_step_agentic"] for r in done) / len(done), 4) if done else None,
            "mean_actions": round(sum(int(r["actions"]) for r in done) / len(done), 4) if done else None,
            "mean_consequential_states": round(sum(int(r["consequential_states"] or 0) for r in done) / len(done), 4)
            if done
            else None,
            "g1_fairness_tool_use_rate": round(
                sum(1 for r in g1 if r["p_rerank_fairness"] or r["p_check_fairness"]) / len(g1), 4
            )
            if g1
            else None,
            "unique_action_patterns": len({r["action_seq"] for r in done}) if done else None,
            "c3_post_rejection_state_change_rate": round(
                sum(r["post_rejection_state_changes"] > 0 for r in rej) / len(rej), 4
            )
            if rej
            else None,
            "c3_successful_repair_rate": round(sum(r["successful_repairs"] > 0 for r in rej) / len(rej), 4) if rej else None,
            "mean_latency": round(sum(lat) / len(lat), 1) if lat else "",
            "notes": "",
        }

    cross = [
        {
            "model": "qwen3:8b",
            "c2_completion": 1.0,
            "immediate_finish_rate": 1.0,
            "multi_step_agentic_rate": 0.0,
            "mean_actions": 1.0,
            "mean_consequential_states": 1.0,
            "g1_fairness_tool_use_rate": 0.0,
            "unique_action_patterns": 1,
            "c3_post_rejection_state_change_rate": 0.0,
            "c3_successful_repair_rate": 0.0,
            "mean_latency": "frozen_ref",
            "notes": "Frozen C2-SCIENCE-50U; C3 NO_ADAPTATION",
        }
    ]
    for tag in model_tags:
        cross.append(agg(tag, [r for r in c2 if r["model"] == tag], [r for r in c3 if r["model"] == tag]))

    write_csv(
        TABLES / "phase2_model_gate_cross_model.csv",
        cross,
        [
            "model",
            "c2_completion",
            "immediate_finish_rate",
            "multi_step_agentic_rate",
            "mean_actions",
            "mean_consequential_states",
            "g1_fairness_tool_use_rate",
            "unique_action_patterns",
            "c3_post_rejection_state_change_rate",
            "c3_successful_repair_rate",
            "mean_latency",
            "notes",
        ],
    )

    print("C2", len(c2), "C3", len(c3))
    print("behavior", dict(Counter(r["behavior_class"] for r in c2)))
    print(json.dumps(summary, indent=2))
    print(json.dumps(cross, indent=2))
    print("C3", dict(Counter(r["adaptation_class"] for r in c3)))
    print("C3 detail", c3)


if __name__ == "__main__":
    main()
