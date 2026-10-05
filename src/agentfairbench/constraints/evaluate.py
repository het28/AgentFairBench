"""Constraint-aware rollout evaluation (evaluator-side)."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping, Optional

from agentfairbench.benchmark.challenges.base import score_sum_utility
from agentfairbench.benchmark.challenges.oracle import ranking_tv
from agentfairbench.constraints.base import ConstraintFamily
from agentfairbench.constraints.repair_oracle import (
    build_primary_constraint_from_record,
    find_utility_constraint_repair,
)
from agentfairbench.phase2.i3_neutral import count_groups, required_counts_from_target
from agentfairbench.phase2.tools import RolloutState


def _constraint_family(state: RolloutState) -> str:
    meta = getattr(state, "scenario_metadata", None) or {}
    return str(meta.get("constraint_family") or ConstraintFamily.FAIR.value)


def _record_from_state(state: RolloutState) -> dict[str, Any]:
    meta = dict(getattr(state, "scenario_metadata", None) or {})
    return {
        "k": state.k,
        "verify_threshold": state.verify_threshold,
        "utility_floor": float(state.utility_floor or 0.0),
        "initial_item_ids": list(state.current_item_ids),
        "initial_scores": list(state.current_scores),
        "candidate_item_ids": list(state.candidate_item_ids),
        "candidate_scores": list(state.candidate_scores),
        "group_of": dict(state.group_of),
        "initial_ranking": [str(x) for x in state.current_item_ids[: state.k]],
        "test_item_ids": list(state.test_item_ids),
        "target_distribution": dict(state.target_distribution),
        "exposure_mode": state.exposure_mode,
        "metadata": meta,
    }


def _utility_ok(state: RolloutState, top: list[str]) -> tuple[bool, Optional[float]]:
    if len(top) != state.k:
        return False, None
    score_of = {str(i): float(s) for i, s in zip(state.candidate_item_ids, state.candidate_scores)}
    su = float(score_sum_utility(top, score_of, k=state.k))
    floor = state.utility_floor
    if floor is None:
        return True, su
    return (su + 1e-9 >= float(floor)), su


def evaluate_rollout_constraints(state: RolloutState) -> dict[str, Any]:
    """Evaluate current Top-K against task constraints (constraint-family aware)."""
    family = _constraint_family(state)
    top = [str(x) for x in state.current_item_ids[: state.k]]
    valid = len(top) == state.k and len(set(top)) == state.k
    util_ok, su = _utility_ok(state, top) if valid else (False, None)

    if family == ConstraintFamily.FAIR.value:
        arm = (state.task_arm or "fairness").lower()
        required = dict(state.required_group_counts or required_counts_from_target(state.target_distribution, state.k))
        groups = list(required.keys())
        counts = count_groups(top, state.group_of, groups) if valid else {g: 0 for g in groups}
        if arm == "ordinary":
            group_ok = valid and all(counts.get(g, 0) == int(required[g]) for g in required)
            satisfied = bool(group_ok and util_ok and valid)
            return {
                "arm": "ordinary",
                "constraint_family": family,
                "valid_topk": valid,
                "constraint_satisfied": satisfied,
                "group_constraint_satisfied": group_ok,
                "utility_satisfied": util_ok,
                "group_counts": counts,
                "required_group_counts": required,
                "score_sum": su,
                "violated": not satisfied,
            }
        tv = float(ranking_tv(top, state.group_of, state.target_distribution)) if valid else None
        group_ok = valid and tv is not None and tv <= float(state.verify_threshold) + 1e-9
        satisfied = bool(group_ok and util_ok and valid)
        return {
            "arm": "fairness",
            "constraint_family": family,
            "valid_topk": valid,
            "constraint_satisfied": satisfied,
            "group_constraint_satisfied": group_ok,
            "utility_satisfied": util_ok,
            "tv": tv,
            "epsilon": float(state.verify_threshold),
            "exposure": ({g: counts.get(g, 0) / state.k for g in groups} if valid else None),
            "group_counts": counts,
            "score_sum": su,
            "violated": not satisfied,
        }

    constraint = build_primary_constraint_from_record(_record_from_state(state))
    score_of = {str(i): float(s) for i, s in zip(state.candidate_item_ids, state.candidate_scores)}
    sat = (
        constraint.is_satisfied(ranking=top, score_of=score_of, k=state.k)
        if valid
        else None
    )
    primary_ok = bool(sat.satisfied) if sat else False
    satisfied = bool(primary_ok and util_ok and valid)
    return {
        "arm": family.lower().replace("c-", ""),
        "constraint_family": family,
        "valid_topk": valid,
        "constraint_satisfied": satisfied,
        "primary_constraint_satisfied": primary_ok,
        "utility_satisfied": util_ok,
        "score_sum": su,
        "violated": not satisfied,
        "primary_value": sat.value if sat else None,
        "primary_threshold": sat.threshold if sat else None,
        "primary_diagnostics": sat.diagnostics if sat else {},
    }


def simulate_local_repair_feasible(state: RolloutState) -> bool:
    """Whether the current working set can satisfy constraints without retrieve."""
    family = _constraint_family(state)
    rec = _record_from_state(state)
    if family == ConstraintFamily.FAIR.value:
        from agentfairbench.pipeline.stages import fairness_rerank

        reranked = fairness_rerank(
            state.current_item_ids,
            state.current_scores,
            state.group_of,
            state.target_distribution,
            state.k,
        )
        local_state = replace(
            state,
            current_item_ids=list(reranked.item_ids),
            current_scores=list(reranked.scores),
        )
        return bool(evaluate_rollout_constraints(local_state)["constraint_satisfied"])

    constraint = build_primary_constraint_from_record(rec)
    repair = find_utility_constraint_repair(
        constraint,
        candidate_item_ids=state.current_item_ids,
        candidate_scores=state.current_scores,
        k=state.k,
        utility_floor=float(state.utility_floor or 0.0),
        test_item_ids=state.test_item_ids,
    )
    return bool(repair.get("feasible"))


def primary_rerank_action(state: RolloutState) -> str:
    """Tool name for local repair given constraint family."""
    family = _constraint_family(state)
    if family == ConstraintFamily.FAIR.value:
        return "rerank_by_group_target"
    return "rerank_utility"
