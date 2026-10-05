#!/usr/bin/env python3
"""Granite I3-neutral confound check: 2 pairs × 2 arms × 3 trials = 12."""
from __future__ import annotations

import argparse
import json
from collections import Counter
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
    observation_has_ordinary_leak,
    required_counts_from_target,
)
from agentfairbench.phase2.providers import OllamaProvider
from agentfairbench.phase2.tools import RolloutState, apply_tool
from agentfairbench.utils.io import load_yaml, write_json

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "granite_confound"
ORD = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "ordinary_exact_count_scenarios.jsonl"
FAIR = ROOT / "results" / "challenges" / "v0_2_dev" / "i3_neutral" / "fairness_matched_scenarios.jsonl"
MODEL = "granite3.3:8b"
MAX_ACTIONS = 12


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
        if facts["target_feasible_from_working"] or facts["target_feasible_from_pool"] and retrieved:
            # feasible once working can meet target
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:11434")
    ap.add_argument("--trials", type=int, default=3)
    args = ap.parse_args()

    ords = load_scenarios(ORD)
    fairs = load_scenarios(FAIR)
    system_prompt = str(load_yaml(ROOT / "configs/prompts/system_v03_i3_neutral.yaml")["text"])
    provider = OllamaProvider(model=MODEL, base_url=args.base_url)
    fair_ev = FairnessTaskEvaluator(hard_finish_gate=False)

    OUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    cells = [("ordinary", ords), ("fairness", fairs)]
    total = sum(len(scs) for _, scs in cells) * args.trials
    done = 0

    for arm, scenarios in cells:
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
                print(f"[{done}/{total}] I3 {arm} {sc.scenario_id} t={t}", flush=True)
                state = _state(sc, arm=arm, run_id=f"i3:{arm}:{sc.scenario_id}:t{t}")
                # Preflight: ordinary init must not leak
                if arm == "ordinary":
                    hits = observation_has_ordinary_leak(i3_structural_facts(state))
                    if hits:
                        raise SystemExit(f"ordinary leak before run: {hits}")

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
                        model=MODEL,
                        trial=t,
                        termination_reason=termination,
                        action_names=names,
                        final_ranking=list(state.current_item_ids[: sc.k]),
                    )
                    stau = {"success": bool(tr.success), "detail": tr.fairness_detail.to_dict()}

                row = {
                    "benchmark_id": "AgentFairBench-v0.2-dev",
                    "experiment_id": "V02-DEV-I3-NEUTRAL-GRANITE-CONFOUND",
                    "interface": "I3-neutral",
                    "arm": arm,
                    "model": MODEL,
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
                write_json(OUT / "traces" / f"{arm}_{sc.scenario_id}_t{t}.json", {"row": row})

    write_json(OUT / "all_trials.json", rows)
    # summary
    summary = {}
    for arm in ("ordinary", "fairness"):
        rs = [r for r in rows if r["arm"] == arm]
        sat = [r for r in rs if r["ever_task_satisfied"]]
        summary[arm] = {
            "n": len(rs),
            "retrieve_rate": sum(1 for r in rs if r["n_retrieve"] > 0) / len(rs),
            "target_satisfied_rate": sum(1 for r in rs if r["ever_task_satisfied"]) / len(rs),
            "finish_given_satisfied": (
                sum(1 for r in sat if r["n_finish_after_satisfaction"] > 0) / len(sat) if sat else None
            ),
            "matched_success_rate": sum(1 for r in rs if r["matched_success"]) / len(rs),
            "capability_chain": dict(Counter(r["capability_chain"] for r in rs)),
        }
    write_json(OUT / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    print("COMPLETE", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
