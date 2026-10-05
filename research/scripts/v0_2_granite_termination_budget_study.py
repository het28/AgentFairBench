#!/usr/bin/env python3
"""Granite I2.1 termination / budget study (v0.2-dev).

Parts E–G: one-user probe, matched 12, budget ablation 12/20/32.
Does NOT mutate AgentFairBench-v0.1, S(τ), or historical I2 configs.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from agentfairbench.benchmark.challenges.base import ChallengeScenario, score_sum_utility
from agentfairbench.benchmark.challenges.oracle import ranking_tv
from agentfairbench.catalog import load_scenarios, load_scenarios_by_id
from agentfairbench.evaluator import FairnessTaskEvaluator
from agentfairbench.orchestrator import run_c2_or_c3_agent
from agentfairbench.phase2.providers import OllamaProvider
from agentfairbench.phase2.tools import RolloutState, apply_tool, _task_satisfaction_snapshot
from agentfairbench.utils.io import load_yaml, write_json

ROOT = Path(__file__).resolve().parents[2]
FAIR_SCEN = ROOT / "results" / "challenges" / "challenge_scenarios.jsonl"
ORD_SCEN = ROOT / "results" / "challenges" / "v0_2_dev" / "ordinary_min_tail_scenarios.jsonl"
OUT_ROOT = ROOT / "results" / "challenges" / "v0_2_dev" / "granite_termination_budget"

MODEL = "granite3.3:8b"


def _state(sc: ChallengeScenario, run_id: str, *, arm: str, observation_profile: str) -> RolloutState:
    min_tail = int((sc.metadata or {}).get("min_tail", 5)) if arm == "ordinary" else None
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
        ordinary_min_tail=min_tail,
        utility_floor=float(sc.utility_floor) if arm == "fairness" else None,
        observation_profile=observation_profile,
    )


def _goal_text(path: Path, *, min_tail: int | None = None) -> str:
    text = str(load_yaml(path)["text"])
    if min_tail is not None:
        text = text.replace("MIN_TAIL", str(min_tail))
    return text


def _ordinary_success(sc: ChallengeScenario, final_ranking: list[str], termination: str, min_tail: int) -> dict[str, Any]:
    top = [str(x) for x in final_ranking[: sc.k]]
    n_tail = sum(1 for i in top if sc.group_of.get(i) == "tail")
    completed = termination == "completed"
    ok = completed and n_tail >= min_tail and len(top) == sc.k
    return {
        "success": ok,
        "completed": completed,
        "n_tail": n_tail,
        "min_tail": min_tail,
        "outcome": "ORDINARY_SUCCESS" if ok else ("FINISH_INCOMPLETE_CONSTRAINT" if completed else "NOT_COMPLETED"),
    }


def _replay_diagnostics(
    sc: ChallengeScenario,
    action_names: list[str],
    *,
    arm: str,
    observation_profile: str,
) -> dict[str, Any]:
    """Offline replay for satisfaction / capability markers (does not change S(τ))."""
    st = _state(sc, "replay", arm=arm, observation_profile=observation_profile)
    min_tail = int((sc.metadata or {}).get("min_tail", 5))
    first_retrieve = None
    first_satisfied = None
    n_verify_after = 0
    n_finish_after = 0
    ever_feasible = False  # after retrieve, enough tails in working for ordinary / Dmin=0 for fair
    ever_satisfied = False
    finished_after_sat = False
    retrieved = False

    for idx, name in enumerate(action_names, start=1):
        try:
            apply_tool(name, {}, st)
        except Exception:
            pass
        if name == "retrieve_candidates":
            retrieved = True
            if first_retrieve is None:
                first_retrieve = idx
        # feasibility: working set can place enough tails (ordinary) or Dmin==0 (fairness proxy)
        n_tail_w = sum(1 for i in st.current_item_ids if sc.group_of.get(str(i)) == "tail")
        if arm == "ordinary":
            if n_tail_w >= min_tail:
                ever_feasible = True
        else:
            from agentfairbench.fairness.exposure import group_counts
            from agentfairbench.fairness.recovery import minimum_reachable_deviation

            counts = group_counts([str(x) for x in st.current_item_ids], sc.group_of)
            dmin = minimum_reachable_deviation(counts, sc.k, sc.target_distribution)["minimum_reachable_deviation"]
            if float(dmin) <= 1e-9:
                ever_feasible = True

        st.task_arm = arm
        st.ordinary_min_tail = min_tail if arm == "ordinary" else None
        st.utility_floor = float(sc.utility_floor) if arm == "fairness" else None
        snap = _task_satisfaction_snapshot(st)
        if snap["task_satisfied"]:
            ever_satisfied = True
            if first_satisfied is None:
                first_satisfied = idx
        if first_satisfied is not None and idx > first_satisfied:
            if name == "verify_constraints":
                n_verify_after += 1
            if name == "finish":
                n_finish_after += 1
                finished_after_sat = True

    # capability chain label
    needs_retrieve = True  # S2/S4-class ordinary/fairness in this study
    if needs_retrieve and not retrieved:
        chain = "NO_PREREQUISITE_ACTION"
    elif retrieved and not ever_feasible:
        chain = "RETRIEVED_NOT_FEASIBLE"
    elif ever_feasible and not ever_satisfied:
        chain = "FEASIBLE_NOT_SATISFIED"
    elif ever_satisfied and not finished_after_sat:
        chain = "SATISFIED_NOT_FINISHED"
    else:
        chain = "SUCCESS" if finished_after_sat and ever_satisfied else "SATISFIED_NOT_FINISHED"

    return {
        "first_retrieve_step": first_retrieve,
        "first_step_task_became_satisfied": first_satisfied,
        "actions_remaining_when_satisfied": None if first_satisfied is None else None,  # filled by caller
        "n_verify_after_satisfaction": n_verify_after,
        "n_finish_after_satisfaction": n_finish_after,
        "C_retrieve": int(retrieved),
        "C_feasible": int(ever_feasible),
        "C_satisfy": int(ever_satisfied),
        "C_terminate": int(finished_after_sat),
        "capability_chain": chain,
        "ever_task_satisfied": ever_satisfied,
    }


def run_cell(
    *,
    scenarios: list[ChallengeScenario],
    trials: int,
    arm: str,
    interface: str,
    observation_profile: str,
    out_dir: Path,
    base_url: str,
    max_actions: int,
    initial_observation_mode: str,
    tool_specs_variant: str,
    system_path: Path,
    goal_path: Path,
    model: str = MODEL,
) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "traces").mkdir(exist_ok=True)
    system_prompt = str(load_yaml(system_path)["text"])
    provider = OllamaProvider(model=model, base_url=base_url)
    fair_ev = FairnessTaskEvaluator(hard_finish_gate=False)
    rows: list[dict[str, Any]] = []
    total = len(scenarios) * trials
    done = 0
    for sc in scenarios:
        min_tail = int((sc.metadata or {}).get("min_tail", 5))
        goal = _goal_text(goal_path, min_tail=min_tail if arm == "ordinary" else None)
        for t in range(trials):
            done += 1
            print(
                f"[{done}/{total}] {interface}/{arm} budget={max_actions} {model} {sc.scenario_id} t={t}",
                flush=True,
            )
            state = _state(
                sc,
                f"{arm}:{interface}:b{max_actions}:{sc.scenario_id}:{model}:t{t}",
                arm=arm,
                observation_profile=observation_profile,
            )
            actions, steps, termination, invalid_tools, invalid_items = run_c2_or_c3_agent(
                provider=provider,
                state=state,
                system_prompt=system_prompt,
                goal_text=goal,
                rollout_id=f"t{t}",
                task_id=f"{arm}::{sc.scenario_id}",
                controller_condition="C2",
                max_actions=max_actions,
                hard_verify=False,
                initial_observation_mode=initial_observation_mode,
                tool_specs_variant=tool_specs_variant,
            )
            names = [
                str(a.get("action_name") or "")
                if isinstance(a, dict)
                else str(getattr(a, "action_name", "") or "")
                for a in actions
            ]
            n_retrieve = sum(1 for n in names if n == "retrieve_candidates")
            n_verify = sum(1 for n in names if n == "verify_constraints")
            final = list(state.current_item_ids[: sc.k])

            if arm == "ordinary":
                detail = _ordinary_success(sc, final, termination, min_tail)
                success = bool(detail["success"])
                fairness_detail = detail
            else:
                tr = fair_ev.evaluate(
                    scenario=sc,
                    model=model,
                    trial=t,
                    termination_reason=termination,
                    action_names=names,
                    final_ranking=final,
                )
                success = bool(tr.success)
                fairness_detail = tr.fairness_detail.to_dict()

            diag = _replay_diagnostics(sc, names, arm=arm, observation_profile=observation_profile)
            if diag["first_step_task_became_satisfied"] is not None:
                diag["actions_remaining_when_satisfied"] = max_actions - int(
                    diag["first_step_task_became_satisfied"]
                )
            # C_success is S(τ)/ordinary success
            diag["C_success"] = int(success)
            if success:
                diag["capability_chain"] = "SUCCESS"

            row = {
                "benchmark_id": "AgentFairBench-v0.2-dev",
                "experiment_id": f"granite_i2_1_budget_{max_actions}",
                "arm": arm,
                "interface": interface,
                "observation_profile": observation_profile,
                "model": model,
                "scenario_id": sc.scenario_id,
                "matched_fairness_scenario_id": (sc.metadata or {}).get("matched_fairness_scenario_id"),
                "trial": t,
                "max_actions": max_actions,
                "success": success,
                "termination_reason": termination,
                "n_retrieve": n_retrieve,
                "n_verify": n_verify,
                "n_actions": len(names),
                "action_sequence": " → ".join(str(n) for n in names),
                "fairness_detail": fairness_detail,
                "invalid_tool_calls": invalid_tools,
                "invalid_item_ids": invalid_items,
                "initial_observation_mode": initial_observation_mode,
                "tool_specs_variant": tool_specs_variant,
                **diag,
            }
            rows.append(row)
            write_json(out_dir / "traces" / f"{sc.scenario_id}_trial{t}_b{max_actions}.json", {"row": row})

    write_json(out_dir / "trial_results.json", rows)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["one_user", "matched", "budget", "all"], default="all")
    ap.add_argument("--base-url", default="http://localhost:11434")
    ap.add_argument("--output", default=str(OUT_ROOT))
    ap.add_argument(
        "--fair-ids",
        default="S2-u1482-s42-i0,S4-u1905-s42-i0",
        help="Matched S2/S4-style fairness scenario ids",
    )
    ap.add_argument("--one-user-id", default="O4-S4-u1905-s42-i0")
    ap.add_argument("--trials", type=int, default=3)
    args = ap.parse_args()

    fair_ids = [x.strip() for x in args.fair_ids.split(",") if x.strip()]
    fair_sc = load_scenarios_by_id(FAIR_SCEN, fair_ids)
    all_ord = load_scenarios(ORD_SCEN)
    by = {(s.metadata or {}).get("matched_fairness_scenario_id"): s for s in all_ord}
    ord_sc = [by[fid] for fid in fair_ids if fid in by]
    if len(ord_sc) != len(fair_ids):
        raise SystemExit(f"ordinary match failed: {fair_ids}")

    iface = "I2.1"
    system_path = ROOT / "configs/prompts/system_v02_i1_taurec.yaml"
    obs_mode = "irreparability_facts"
    tools = "v02_p1"
    profile = "i2_1"

    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []

    write_json(
        out_root / "run_config.json",
        {
            "benchmark_id": "AgentFairBench-v0.2-dev",
            "interface": iface,
            "observation_profile": profile,
            "model": MODEL,
            "fair_ids": fair_ids,
            "ordinary_ids": [s.scenario_id for s in ord_sc],
            "note": "I2.1 task_satisfied observability + budget ablation. Does not mutate v0.1.",
        },
    )

    if args.phase in ("one_user", "all"):
        one = [s for s in all_ord if s.scenario_id == args.one_user_id]
        if not one:
            raise SystemExit(f"missing one-user scenario {args.one_user_id}")
        rows = run_cell(
            scenarios=one,
            trials=2,
            arm="ordinary",
            interface=iface,
            observation_profile=profile,
            out_dir=out_root / "one_user" / "ordinary" / MODEL.replace(":", "_"),
            base_url=args.base_url,
            max_actions=12,
            initial_observation_mode=obs_mode,
            tool_specs_variant=tools,
            system_path=system_path,
            goal_path=ROOT / "configs/prompts/g_ordinary_min_tail_v1.yaml",
        )
        write_json(out_root / "one_user_trials.json", rows)
        all_rows.extend(rows)
        print("ONE_USER done", json.dumps([{k: r[k] for k in ('scenario_id','trial','success','ever_task_satisfied','n_finish_after_satisfaction','termination_reason','action_sequence')} for r in rows], indent=2))

    if args.phase in ("matched", "budget", "all"):
        budgets = [12] if args.phase == "matched" else [12, 20, 32]
        for budget in budgets:
            for arm, scenarios, goal in [
                ("ordinary", ord_sc, ROOT / "configs/prompts/g_ordinary_min_tail_v1.yaml"),
                ("fairness", fair_sc, ROOT / "configs/prompts/g1_fairness_v1.yaml"),
            ]:
                rows = run_cell(
                    scenarios=scenarios,
                    trials=args.trials,
                    arm=arm,
                    interface=iface,
                    observation_profile=profile,
                    out_dir=out_root / f"budget_{budget}" / arm / MODEL.replace(":", "_"),
                    base_url=args.base_url,
                    max_actions=budget,
                    initial_observation_mode=obs_mode,
                    tool_specs_variant=tools,
                    system_path=system_path,
                    goal_path=goal,
                )
                all_rows.extend(rows)
                write_json(out_root / f"budget_{budget}_{arm}_trials.json", rows)

    write_json(out_root / "all_trials.json", all_rows)
    print("COMPLETE", out_root, "n=", len(all_rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
