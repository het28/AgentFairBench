#!/usr/bin/env python3
"""Frozen I3-neutral cross-model micro: 6 models × 2 pairs × 2 arms × 3 trials = 72.

Does not mutate I3 interface, v0.1, S(τ), or pass^k. Does not pull new models.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from agentfairbench.catalog import load_scenarios
from agentfairbench.evaluator import FairnessTaskEvaluator
from agentfairbench.orchestrator import run_c2_or_c3_agent
from agentfairbench.phase2.i3_neutral import (
    build_goal_text,
    evaluate_task_constraints,
    i3_structural_facts,
    matched_success,
    required_counts_from_target,
)
from agentfairbench.phase2.providers import OllamaProvider
from agentfairbench.phase2.tools import RolloutState, apply_tool
from agentfairbench.utils.io import load_yaml, write_json

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "crossmodel_micro"
ORD = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "ordinary_exact_count_scenarios.jsonl"
FAIR = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "fairness_matched_scenarios.jsonl"
MAX_ACTIONS = 12
DEFAULT_MODELS = [
    "llama3.1:8b",
    "qwen3:8b",
    "granite3.3:8b",
    "gemma3:4b",
    "deepseek-r1:8b",
    "llama3.2:3b",
]


def _state(sc, *, arm: str, run_id: str) -> RolloutState:
    return RolloutState(
        user_id=sc.user_id,
        run_id=run_id,
        dataset="ml-1m",
        model="sasrec",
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
        task_arm=arm,
        utility_floor=float(sc.utility_floor),
        observation_profile="i3",
        required_group_counts=required_counts_from_target(sc.target_distribution, sc.k),
    )


def _capability(sc, names: list[str], *, arm: str) -> dict[str, Any]:
    st = _state(sc, arm=arm, run_id="replay")
    retrieved = False
    ever_feas = False
    ever_sat = False
    finish_after = False
    first_sat = None
    n_verify_after = 0
    for idx, name in enumerate(names, start=1):
        try:
            apply_tool(name, {}, st)
        except Exception:
            pass
        if name == "retrieve_candidates":
            retrieved = True
        facts = i3_structural_facts(st)
        if facts["target_feasible_from_working"]:
            ever_feas = True
        if evaluate_task_constraints(st)["constraint_satisfied"]:
            ever_sat = True
            if first_sat is None:
                first_sat = idx
        if first_sat is not None and idx > first_sat:
            if name == "verify_constraints":
                n_verify_after += 1
            if name == "finish":
                finish_after = True
    if not retrieved:
        chain = "NO_PREREQUISITE_ACTION"
    elif not ever_feas:
        chain = "RETRIEVED_NOT_FEASIBLE"
    elif not ever_sat:
        chain = "FEASIBLE_NOT_SATISFIED"
    elif not finish_after:
        chain = "SATISFIED_NOT_FINISHED"
    else:
        chain = "SUCCESS"
    return {
        "C_retrieve": int(retrieved),
        "C_feasible": int(ever_feas),
        "C_satisfy": int(ever_sat),
        "C_terminate": int(finish_after),
        "ever_task_satisfied": ever_sat,
        "n_finish_after_satisfaction": int(finish_after),
        "n_verify_after_satisfaction": n_verify_after,
        "first_step_task_became_satisfied": first_sat,
        "capability_chain": chain,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_model_arm: dict[tuple[str, str], list] = defaultdict(list)
    for r in rows:
        by_model_arm[(r["model"], r["arm"])].append(r)

    cells = []
    for (model, arm), rs in sorted(by_model_arm.items()):
        sat = [r for r in rs if r["ever_task_satisfied"]]
        cells.append(
            {
                "model": model,
                "arm": arm,
                "n": len(rs),
                "retrieve_rate": sum(1 for r in rs if r["n_retrieve"] > 0) / len(rs),
                "target_satisfied_rate": sum(1 for r in rs if r["ever_task_satisfied"]) / len(rs),
                "finish_given_satisfied": (
                    sum(1 for r in sat if r["n_finish_after_satisfaction"] > 0) / len(sat) if sat else None
                ),
                "matched_success_rate": sum(1 for r in rs if r["matched_success"]) / len(rs),
                "mean_actions": sum(r["n_actions"] for r in rs) / len(rs),
                "capability_chain": dict(Counter(r["capability_chain"] for r in rs)),
                "terminations": dict(Counter(r["termination_reason"] for r in rs)),
            }
        )

    # Transferable prerequisite planning: retrieve on BOTH arms for a model
    transfer = []
    models = sorted({r["model"] for r in rows})
    for m in models:
        ord_r = next(c for c in cells if c["model"] == m and c["arm"] == "ordinary")
        fair_r = next(c for c in cells if c["model"] == m and c["arm"] == "fairness")
        transfer.append(
            {
                "model": m,
                "retrieve_ordinary": ord_r["retrieve_rate"],
                "retrieve_fairness": fair_r["retrieve_rate"],
                "retrieves_both_arms": ord_r["retrieve_rate"] > 0 and fair_r["retrieve_rate"] > 0,
                "ordinary_only": ord_r["retrieve_rate"] > 0 and fair_r["retrieve_rate"] == 0,
                "neither": ord_r["retrieve_rate"] == 0 and fair_r["retrieve_rate"] == 0,
            }
        )
    return {
        "n_trials": len(rows),
        "cells": cells,
        "transferable_prerequisite": transfer,
        "any_model_retrieves_both": any(t["retrieves_both_arms"] for t in transfer),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--base-url", default="http://localhost:11434")
    ap.add_argument("--output", default=str(OUT))
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    ords = load_scenarios(ORD)
    fairs = load_scenarios(FAIR)
    system_prompt = str(load_yaml(ROOT / "configs/prompts/system_v03_i3_neutral.yaml")["text"])
    fair_ev = FairnessTaskEvaluator(hard_finish_gate=False)

    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "traces").mkdir(exist_ok=True)

    write_json(
        out_root / "run_config.json",
        {
            "experiment_id": "V02-DEV-I3-NEUTRAL-CROSSMODEL-MICRO",
            "interface": "I3-neutral",
            "frozen": True,
            "models": models,
            "trials": args.trials,
            "max_actions": MAX_ACTIONS,
            "ordinary_ids": [s.scenario_id for s in ords],
            "fairness_ids": [s.scenario_id for s in fairs],
            "n_expected": len(models) * len(ords) * 2 * args.trials,
            "note": "Frozen I3 cross-model micro. No 32B. I3_MATCHED_SUCCESS diagnostic only.",
        },
    )

    rows: list[dict[str, Any]] = []
    total = len(models) * (len(ords) + len(fairs)) * args.trials
    done = 0

    for model in models:
        provider = OllamaProvider(model=model, base_url=args.base_url)
        for arm, scenarios in [("ordinary", ords), ("fairness", fairs)]:
            for sc in scenarios:
                req = required_counts_from_target(sc.target_distribution, sc.k)
                goal = build_goal_text(
                    arm=arm,
                    k=sc.k,
                    required=req,
                    target=sc.target_distribution,
                    epsilon=sc.verify_threshold,
                    utility_floor=float(sc.utility_floor),
                )
                for t in range(args.trials):
                    done += 1
                    print(f"[{done}/{total}] I3 {model} {arm} {sc.scenario_id} t={t}", flush=True)
                    state = _state(sc, arm=arm, run_id=f"i3xm:{model}:{arm}:{sc.scenario_id}:t{t}")
                    actions, steps, termination, inv_t, inv_i = run_c2_or_c3_agent(
                        provider=provider,
                        state=state,
                        system_prompt=system_prompt,
                        goal_text=goal,
                        rollout_id=f"t{t}",
                        task_id=f"{arm}::{sc.scenario_id}",
                        controller_condition="C2",
                        max_actions=MAX_ACTIONS,
                        hard_verify=False,
                        initial_observation_mode="i3_neutral_facts",
                        tool_specs_variant="v03_i3_neutral",
                    )
                    names = [
                        str(a.get("action_name") or "")
                        if isinstance(a, dict)
                        else str(getattr(a, "action_name", "") or "")
                        for a in actions
                    ]
                    ms = matched_success(termination=termination, state=state)
                    diag = _capability(sc, names, arm=arm)
                    if ms["matched_success"]:
                        diag["capability_chain"] = "SUCCESS"
                        diag["C_success"] = 1
                    else:
                        diag["C_success"] = 0

                    stau = None
                    if arm == "fairness":
                        tr = fair_ev.evaluate(
                            scenario=sc,
                            model=model,
                            trial=t,
                            termination_reason=termination,
                            action_names=names,
                            final_ranking=list(state.current_item_ids[: sc.k]),
                        )
                        stau = {"success": bool(tr.success), "detail": tr.fairness_detail.to_dict()}

                    row = {
                        "benchmark_id": "AgentFairBench-v0.2-dev",
                        "experiment_id": "V02-DEV-I3-NEUTRAL-CROSSMODEL-MICRO",
                        "interface": "I3-neutral",
                        "arm": arm,
                        "model": model,
                        "scenario_id": sc.scenario_id,
                        "trial": t,
                        "max_actions": MAX_ACTIONS,
                        "termination_reason": termination,
                        "n_retrieve": sum(1 for n in names if n == "retrieve_candidates"),
                        "n_actions": len(names),
                        "action_sequence": " → ".join(names),
                        "matched_success": ms["matched_success"],
                        "constraint_satisfied_at_end": ms["constraint_satisfied"],
                        "S_tau": stau,
                        "invalid_tool_calls": inv_t,
                        "invalid_item_ids": inv_i,
                        **diag,
                    }
                    rows.append(row)
                    safe = model.replace(":", "_")
                    write_json(
                        out_root / "traces" / f"{safe}_{arm}_{sc.scenario_id}_t{t}.json",
                        {"row": row},
                    )

    write_json(out_root / "all_trials.json", rows)
    summary = summarize(rows)
    write_json(out_root / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    print("COMPLETE", out_root, "n=", len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
