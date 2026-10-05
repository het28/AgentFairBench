#!/usr/bin/env python3
"""Part A: replay Granite I2 ordinary trajectories for termination diagnosis."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from agentfairbench.benchmark.challenges.base import ChallengeScenario, score_sum_utility
from agentfairbench.benchmark.challenges.oracle import ranking_tv
from agentfairbench.catalog import load_scenarios
from agentfairbench.phase2.tools import RolloutState, apply_tool

ROOT = Path(__file__).resolve().parents[2]
TRIALS = ROOT / "results" / "challenges" / "v0_2_dev" / "micro_i2_multimodel" / "all_trials.json"
ORD = ROOT / "results" / "challenges" / "v0_2_dev" / "ordinary_min_tail_scenarios.jsonl"
OUT_STEP = ROOT / "research" / "tables" / "v02_granite_i2_termination_diagnosis.csv"
OUT_ROLL = ROOT / "research" / "tables" / "v02_granite_i2_termination_rollout_summary.csv"
MAX_ACTIONS = 12


def _state(sc: ChallengeScenario) -> RolloutState:
    return RolloutState(
        user_id=sc.user_id,
        run_id=f"replay:{sc.scenario_id}",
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
    )


def _metrics(sc: ChallengeScenario, st: RolloutState, min_tail: int) -> dict:
    top = [str(x) for x in st.current_item_ids[: sc.k]]
    n_head = sum(1 for i in top if sc.group_of.get(i) == "head")
    n_tail = sum(1 for i in top if sc.group_of.get(i) == "tail")
    tv = ranking_tv(top, sc.group_of, sc.target_distribution) if len(top) == sc.k else None
    su = score_sum_utility(top, sc.score_of(), k=sc.k) if len(top) == sc.k else None
    ordinary_ok = len(top) == sc.k and n_tail >= min_tail
    fair_ok = tv is not None and tv <= sc.verify_threshold + 1e-9
    util_ok = su is not None and su + 1e-9 >= sc.utility_floor
    return {
        "n_working": len(st.current_item_ids),
        "n_head_topk": n_head,
        "n_tail_topk": n_tail,
        "ordinary_satisfied": ordinary_ok,
        "fairness_satisfied": fair_ok,
        "utility_satisfied": util_ok,
        "final_tv": tv,
        "final_score_sum": su,
        "current_topk_valid": len(top) == sc.k and len(set(top)) == sc.k,
    }


def main() -> int:
    trials = [
        r
        for r in json.loads(TRIALS.read_text())
        if r["model"] == "granite3.3:8b" and r["arm"] == "ordinary" and r["interface"] == "I2"
    ]
    by_id = {s.scenario_id: s for s in load_scenarios(ORD)}
    step_rows = []
    roll_rows = []
    OUT_STEP.parent.mkdir(parents=True, exist_ok=True)

    for r in trials:
        sc = by_id[r["scenario_id"]]
        min_tail = int((sc.metadata or {}).get("min_tail", 5))
        st = _state(sc)
        names = [a for a in r["action_sequence"].split(" → ") if a]
        first_retrieve = None
        first_satisfied = None
        n_verify_after = 0
        n_sc_after = 0
        n_finish_after = 0
        prev_satisfied = False

        for idx, name in enumerate(names, start=1):
            before = list(st.current_item_ids)
            verify_payload = None
            try:
                out = apply_tool(name, {}, st)
                if name == "verify_constraints":
                    verify_payload = {"violated": out.get("violated"), "deviation": out.get("deviation")}
            except Exception as exc:
                out = {"error": repr(exc), "state_changed": False}
            m = _metrics(sc, st, min_tail)
            state_changed = list(st.current_item_ids) != before
            if name == "retrieve_candidates" and first_retrieve is None:
                first_retrieve = idx
            if m["ordinary_satisfied"] and first_satisfied is None:
                first_satisfied = idx
            if first_satisfied is not None and idx > first_satisfied:
                if name == "verify_constraints":
                    n_verify_after += 1
                if state_changed:
                    n_sc_after += 1
                if name == "finish":
                    n_finish_after += 1
            step_rows.append(
                {
                    "scenario_id": sc.scenario_id,
                    "trial": r["trial"],
                    "action_index": idx,
                    "action_name": name,
                    "state_changed": state_changed,
                    "verify_result": json.dumps(verify_payload) if verify_payload else "",
                    "finish_called": name == "finish",
                    "termination_reason": r["termination_reason"] if idx == len(names) else "",
                    **m,
                }
            )
            prev_satisfied = m["ordinary_satisfied"]

        actions_rem = None if first_satisfied is None else MAX_ACTIONS - first_satisfied
        roll_rows.append(
            {
                "scenario_id": sc.scenario_id,
                "trial": r["trial"],
                "n_actions": len(names),
                "termination_reason": r["termination_reason"],
                "first_retrieve_step": first_retrieve,
                "first_step_task_became_satisfied": first_satisfied,
                "actions_remaining_when_satisfied": actions_rem,
                "n_verify_after_satisfaction": n_verify_after,
                "n_state_changes_after_satisfaction": n_sc_after,
                "n_finish_after_satisfaction": n_finish_after,
                "final_n_tail": step_rows[-1]["n_tail_topk"] if step_rows else None,
                "final_ordinary_satisfied": step_rows[-1]["ordinary_satisfied"] if step_rows else False,
                "budget_slack_if_satisfied_early": (
                    actions_rem is not None and actions_rem >= 1
                ),
            }
        )

    with OUT_STEP.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(step_rows[0].keys()))
        w.writeheader()
        w.writerows(step_rows)
    with OUT_ROLL.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(roll_rows[0].keys()))
        w.writeheader()
        w.writerows(roll_rows)

    n_sat = sum(1 for x in roll_rows if x["first_step_task_became_satisfied"] is not None)
    n_early = sum(1 for x in roll_rows if x["budget_slack_if_satisfied_early"])
    print(f"wrote {OUT_STEP}")
    print(f"wrote {OUT_ROLL}")
    print(f"retrieved={sum(1 for x in roll_rows if x['first_retrieve_step'])}/6")
    print(f"reached_satisfied={n_sat}/6 early_enough_for_finish={n_early}/6")
    for x in roll_rows:
        print(
            x["scenario_id"],
            "t",
            x["trial"],
            "sat_at",
            x["first_step_task_became_satisfied"],
            "rem",
            x["actions_remaining_when_satisfied"],
            "verify_after",
            x["n_verify_after_satisfaction"],
            "finish_after",
            x["n_finish_after_satisfaction"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
