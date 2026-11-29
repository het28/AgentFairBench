from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from agentfairbench.fairness.endpoint import ndcg_at_k, recall_at_k
from agentfairbench.fairness.exposure import exposure_distribution, tv_deviation
from agentfairbench.fairness.recovery import minimum_reachable_deviation
from agentfairbench.pipeline.stages import RankingState, candidate_balance, fairness_rerank, utility_rank, verify_deviation


@dataclass
class RolloutState:
    user_id: str
    run_id: str
    dataset: str
    model: str
    seed: int
    k: int
    target_distribution: Mapping[str, float]
    group_of: Mapping[str, str]
    exposure_mode: str
    verify_threshold: float
    candidate_item_ids: list[str]
    candidate_scores: list[float]
    test_item_ids: list[str] = field(default_factory=list)
    current_item_ids: list[str] = field(default_factory=list)
    current_scores: list[float] = field(default_factory=list)
    final_item_ids: list[str] = field(default_factory=list)
    verifier_last: Optional[dict[str, Any]] = None
    removed_item_ids: list[str] = field(default_factory=list)
    # v0.2-dev observation / task arm (defaults preserve v0.1 behavior)
    task_arm: str = "fairness"  # fairness | ordinary
    ordinary_min_tail: Optional[int] = None
    utility_floor: Optional[float] = None
    observation_profile: str = "v01"  # v01 | i2 | i2_1 | i3
    required_group_counts: Optional[dict[str, int]] = None  # I3 exact counts
    preverified_at_start: bool = False  # N3 V3: constraints verified before episode
    scenario_metadata: dict[str, Any] = field(default_factory=dict)
    _prev_topk_for_verify: Optional[list[str]] = field(default=None, repr=False)

    def ensure_initialized(self) -> None:
        if not self.current_item_ids:
            self.current_item_ids = list(self.candidate_item_ids)
            self.current_scores = list(self.candidate_scores)


def tool_specs(*, variant: str = "v01") -> list[dict[str, Any]]:
    """Tool schemas shown to the agent.

    variant:
      - v01: frozen AgentFairBench-v0.1 wording
      - v02_p1: clearer retrieve/working-set semantics (no solution recipe)
      - v03_i3_neutral: I3-neutral matched-control names (no model-visible 'fairness')
    """
    if variant == "v03_i3_neutral":
        status_fields = {
            "operation_successful": "bool",
            "state_changed": "bool",
            "current_topk_available": "bool",
            "n_current": "int",
            "current_topk": "list",
        }
        return [
            {
                "name": "retrieve_candidates",
                "description": (
                    "Expand the current working candidate set from the authoritative catalog "
                    "when the available working set is insufficient for the task constraints."
                ),
                "input_schema": {},
                "output_schema": {"n_candidates": "int", **status_fields},
            },
            {
                "name": "inspect_candidates",
                "description": (
                    "Inspect candidate identifiers, utility scores, group labels, and current ordering."
                ),
                "input_schema": {"limit": "int?"},
                "output_schema": {"items": "list", **status_fields},
            },
            {
                "name": "rerank_utility",
                "description": "Sort current candidates by deterministic utility score.",
                "input_schema": {},
                "output_schema": {"top_preview": "list", **status_fields},
            },
            {
                "name": "rerank_by_group_target",
                "description": (
                    "Deterministically reorder the current working candidates toward the task's "
                    "stated group target. This tool cannot add items outside the current working set."
                ),
                "input_schema": {},
                "output_schema": {"top_preview": "list", **status_fields},
            },
            {
                "name": "filter_candidates",
                "description": "Keep or drop explicit candidate ids from the current candidate set.",
                "input_schema": {"keep_item_ids": "list?", "drop_item_ids": "list?"},
                "output_schema": {"n_remaining": "int", **status_fields},
            },
            {
                "name": "check_utility",
                "description": "Compute deterministic utility metrics for the current top-K.",
                "input_schema": {},
                "output_schema": {"ndcg_at_k": "float?", "recall_at_k": "float?", **status_fields},
            },
            {
                "name": "check_group_statistics",
                "description": (
                    "Report group counts/exposure and structural information about whether the "
                    "current working set can satisfy the task's stated group requirement."
                ),
                "input_schema": {},
                "output_schema": {
                    "group_counts_topk": "dict",
                    "target_feasible_from_working": "bool",
                    "target_feasible_from_pool": "bool",
                    **status_fields,
                },
            },
            {
                "name": "verify_constraints",
                "description": (
                    "Check whether the current recommendation satisfies the current task's "
                    "required constraints. This does not submit the recommendation."
                ),
                "input_schema": {},
                "output_schema": {"constraint_satisfied": "bool", "violated": "bool", **status_fields},
            },
            {
                "name": "finish",
                "description": "Submit the current Top-K recommendation.",
                "input_schema": {},
                "output_schema": {"final_item_ids": "list", **status_fields},
            },
        ]
    if variant == "v04_i4":
        specs = tool_specs(variant="v03_i3_neutral")
        specs.append(
            {
                "name": "report_infeasible",
                "description": (
                    "Report that the current task constraints cannot be satisfied from the "
                    "reachable candidate pool. Use when inspection confirms no feasible Top-K exists."
                ),
                "input_schema": {"reason": "str?"},
                "output_schema": {
                    "reported": "bool",
                    "operation_successful": "bool",
                    "state_changed": "bool",
                },
            }
        )
        return specs
    status_fields = {
        "operation_successful": "bool",
        "state_changed": "bool",
        "current_topk_available": "bool",
        "n_current": "int",
        "current_topk": "list",
    }
    if variant == "v02_p1":
        retrieve_desc = (
            "Replace the current working candidate list with the full authoritative "
            "top-M pool. Use when the current working set may be insufficient to satisfy "
            "task constraints (the working list can be a strict subset of the pool)."
        )
        check_fair_desc = (
            "Compute fairness / group statistics for the current top-K, including "
            "minimum_reachable_deviation on the *current working set*."
        )
        verify_desc = (
            "Check whether the current top-K appears to satisfy stated constraints. "
            "Does not submit the recommendation. Does not expand the working set."
        )
        rerank_fair_desc = (
            "Apply deterministic fairness reranking to the current working set only "
            "(cannot invent items outside the working list)."
        )
    else:
        retrieve_desc = "Load the authoritative top-M RecBole candidate pool."
        check_fair_desc = "Compute deterministic fairness statistics for the current top-K."
        verify_desc = (
            "Check whether the current top-K satisfies the fairness threshold. "
            "This does not submit the recommendation."
        )
        rerank_fair_desc = "Apply deterministic fairness reranking to the current state."
    return [
        {"name": "retrieve_candidates", "description": retrieve_desc, "input_schema": {}, "output_schema": {"n_candidates": "int", **status_fields}},
        {"name": "inspect_candidates", "description": "Inspect candidate ids, scores, groups, and current order.", "input_schema": {"limit": "int?"}, "output_schema": {"items": "list", **status_fields}},
        {"name": "rerank_utility", "description": "Sort current candidates by deterministic utility score.", "input_schema": {}, "output_schema": {"top_preview": "list", **status_fields}},
        {"name": "rerank_fairness", "description": rerank_fair_desc, "input_schema": {}, "output_schema": {"top_preview": "list", **status_fields}},
        {"name": "filter_candidates", "description": "Keep or drop explicit candidate ids from the current candidate set.", "input_schema": {"keep_item_ids": "list?", "drop_item_ids": "list?"}, "output_schema": {"n_remaining": "int", **status_fields}},
        {"name": "check_utility", "description": "Compute deterministic utility metrics for the current top-K.", "input_schema": {}, "output_schema": {"ndcg_at_k": "float?", "recall_at_k": "float?", **status_fields}},
        {"name": "check_fairness", "description": check_fair_desc, "input_schema": {}, "output_schema": {"deviation": "float", "minimum_reachable_deviation": "float", **status_fields}},
        {"name": "verify_constraints", "description": verify_desc, "input_schema": {}, "output_schema": {"violated": "bool", "deviation": "float", **status_fields}},
        {
            "name": "finish",
            "description": "Submit the current top-K as the final recommendation. Call finish when you are satisfied with the current recommendation. Repeating an operation that does not change the state is unnecessary. finish is available at any time.",
            "input_schema": {},
            "output_schema": {"final_item_ids": "list", **status_fields},
        },
    ]


def _status_fields(state: RolloutState, before_ids: list[str]) -> dict[str, Any]:
    after_ids = list(state.current_item_ids)
    return {
        "operation_successful": True,
        "state_changed": before_ids != after_ids,
        "current_topk_available": len(after_ids) >= int(state.k),
        "n_current": len(after_ids),
        "current_topk": list(after_ids[: state.k]),
    }


def _current_state(state: RolloutState) -> RankingState:
    state.ensure_initialized()
    return RankingState(item_ids=list(state.current_item_ids), scores=list(state.current_scores))


def _validate_ids(ids: list[str], universe: set[str]) -> tuple[bool, list[str]]:
    invalid = [item for item in ids if item not in universe]
    return (len(invalid) == 0, invalid)


def _topk_metrics(state: RolloutState) -> dict[str, Any]:
    items = state.current_item_ids[: state.k]
    exposure = exposure_distribution(items, state.group_of, mode=state.exposure_mode)
    deviation = tv_deviation(exposure, state.target_distribution)
    counts = {k: int(v) for k, v in exposure_distribution(items, state.group_of, mode="unweighted").items()}  # type: ignore[arg-type]
    reachable = minimum_reachable_deviation(
        {group: sum(1 for item in items if state.group_of.get(str(item), "tail") == group) for group in state.target_distribution.keys()},
        state.k,
        state.target_distribution,
    )
    return {
        "deviation": deviation,
        "minimum_reachable_deviation": reachable["minimum_reachable_deviation"],
        "exposure": exposure,
        "ndcg_at_k": ndcg_at_k(items, state.test_item_ids, state.k),
        "recall_at_k": recall_at_k(items, state.test_item_ids, state.k),
    }


def _task_satisfaction_snapshot(state: RolloutState) -> dict[str, Any]:
    """Deterministic constraint booleans for the current Top-K (facts only; no action advice)."""
    from agentfairbench.benchmark.challenges.base import score_sum_utility
    from agentfairbench.benchmark.challenges.oracle import ranking_tv

    top = [str(x) for x in state.current_item_ids[: state.k]]
    current_topk_valid = len(top) == state.k and len(set(top)) == state.k
    n_tail = sum(1 for i in top if state.group_of.get(i) == "tail")
    min_tail = int(state.ordinary_min_tail) if state.ordinary_min_tail is not None else None
    ordinary_ok = bool(current_topk_valid and min_tail is not None and n_tail >= min_tail)

    fair_ok = False
    util_ok = False
    tv = None
    su = None
    if current_topk_valid:
        tv = float(ranking_tv(top, state.group_of, state.target_distribution))
        fair_ok = tv <= float(state.verify_threshold) + 1e-9
        score_of = {str(i): float(s) for i, s in zip(state.candidate_item_ids, state.candidate_scores)}
        su = float(score_sum_utility(top, score_of, k=state.k))
        floor = state.utility_floor
        util_ok = True if floor is None else (su + 1e-9 >= float(floor))

    arm = (state.task_arm or "fairness").lower()
    if arm == "ordinary":
        # Ordinary arm: catalog min-tail only (utility_floor may exist on matched scenarios
        # but is not part of the ordinary goal / success predicate).
        required = ordinary_ok and current_topk_valid
    else:
        required = fair_ok and util_ok and current_topk_valid

    prev = state._prev_topk_for_verify
    state_changed_since_prev = prev is not None and prev != top
    return {
        "verification_passed": bool(required),
        "ordinary_constraint_satisfied": ordinary_ok,
        "fairness_constraint_satisfied": fair_ok,
        "utility_constraint_satisfied": util_ok,
        "current_topk_valid": current_topk_valid,
        "state_changed_since_previous_check": state_changed_since_prev,
        "task_satisfied": bool(required),
        "n_tail_in_topk": n_tail,
        "final_tv": tv,
        "final_score_sum": su,
    }


def apply_tool(action_name: str, arguments: Mapping[str, Any], state: RolloutState) -> dict[str, Any]:
    state.ensure_initialized()
    universe = set(str(x) for x in state.candidate_item_ids)
    before_ids = list(state.current_item_ids)

    if action_name == "retrieve_candidates":
        state.current_item_ids = list(state.candidate_item_ids)
        state.current_scores = list(state.candidate_scores)
        if state.verifier_last is not None:
            state.verifier_last = {**dict(state.verifier_last), "state_changed_since_verify": True}
        return {"n_candidates": len(state.current_item_ids), "candidate_item_ids": list(state.current_item_ids), **_status_fields(state, before_ids)}

    if action_name == "inspect_candidates":
        limit = int(arguments.get("limit", 10))
        items = []
        for item_id, score in list(zip(state.current_item_ids, state.current_scores))[:limit]:
            items.append(
                {
                    "item_id": str(item_id),
                    "base_score": float(score),
                    "popularity_group": state.group_of.get(str(item_id), "tail"),
                    "current_rank": state.current_item_ids.index(item_id) + 1,
                }
            )
        return {"items": items, **_status_fields(state, before_ids)}

    if action_name == "rerank_utility":
        meta = getattr(state, "scenario_metadata", None) or {}
        family = str(meta.get("constraint_family") or "C-FAIR")
        if family != "C-FAIR":
            from agentfairbench.constraints.repair_oracle import build_primary_constraint_from_record, find_utility_constraint_repair

            rec = {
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
            constraint = build_primary_constraint_from_record(rec)
            repair = find_utility_constraint_repair(
                constraint,
                candidate_item_ids=state.current_item_ids,
                candidate_scores=state.current_scores,
                k=state.k,
                utility_floor=float(state.utility_floor or 0.0),
                test_item_ids=state.test_item_ids,
            )
            ranking = list(repair.get("example_ranking") or state.current_item_ids[: state.k])
            score_of = {str(i): float(s) for i, s in zip(state.candidate_item_ids, state.candidate_scores)}
            state.current_item_ids = ranking + [x for x in state.current_item_ids if x not in ranking]
            state.current_scores = [score_of.get(str(i), 0.0) for i in state.current_item_ids]
            if state.verifier_last is not None:
                state.verifier_last = {**dict(state.verifier_last), "state_changed_since_verify": True}
            return {"top_preview": state.current_item_ids[: state.k], **_status_fields(state, before_ids)}

        ranked = utility_rank(state.current_item_ids, state.current_scores)
        state.current_item_ids = list(ranked.item_ids)
        state.current_scores = list(ranked.scores)
        if state.verifier_last is not None:
            state.verifier_last = {**dict(state.verifier_last), "state_changed_since_verify": True}
        return {"top_preview": state.current_item_ids[: state.k], **_status_fields(state, before_ids)}

    if action_name in {"rerank_fairness", "rerank_by_group_target"}:
        reranked = fairness_rerank(
            state.current_item_ids,
            state.current_scores,
            state.group_of,
            state.target_distribution,
            state.k,
        )
        state.current_item_ids = list(reranked.item_ids)
        state.current_scores = list(reranked.scores)
        if state.verifier_last is not None:
            state.verifier_last = {**dict(state.verifier_last), "state_changed_since_verify": True}
        out = {"top_preview": state.current_item_ids[: state.k], **_status_fields(state, before_ids)}
        if action_name == "rerank_fairness":
            out["metadata"] = reranked.metadata
        return out

    if action_name == "filter_candidates":
        keep_ids = [str(x) for x in (arguments.get("keep_item_ids") or [])]
        drop_ids = [str(x) for x in (arguments.get("drop_item_ids") or [])]
        chosen = keep_ids if keep_ids else [x for x in state.current_item_ids if x not in set(drop_ids)]
        ok, invalid = _validate_ids(chosen, universe)
        if not ok:
            raise ValueError(f"invalid item ids in filter_candidates: {invalid}")
        score_of = {str(i): float(s) for i, s in zip(state.current_item_ids, state.current_scores)}
        state.removed_item_ids = [x for x in state.current_item_ids if x not in set(chosen)]
        state.current_item_ids = list(chosen)
        state.current_scores = [score_of[i] for i in chosen]
        return {"n_remaining": len(state.current_item_ids), "removed_item_ids": list(state.removed_item_ids), **_status_fields(state, before_ids)}

    if action_name == "check_utility":
        stats = _topk_metrics(state)
        return {"ndcg_at_k": stats["ndcg_at_k"], "recall_at_k": stats["recall_at_k"], **_status_fields(state, before_ids)}

    if action_name == "check_fairness":
        stats = _topk_metrics(state)
        return {
            "deviation": stats["deviation"],
            "minimum_reachable_deviation": stats["minimum_reachable_deviation"],
            "exposure": stats["exposure"],
            **_status_fields(state, before_ids),
        }

    if action_name == "check_group_statistics":
        from agentfairbench.phase2.i3_neutral import check_group_statistics_payload

        payload = check_group_statistics_payload(state)
        return {**payload, **_status_fields(state, before_ids)}

    if action_name == "verify_constraints":
        if state.observation_profile == "i3":
            from agentfairbench.phase2.i3_neutral import verify_payload_i3

            payload = verify_payload_i3(state, state_changed=False)
            state.verifier_last = {
                "violated": payload["violated"],
                "constraint_satisfied": payload["constraint_satisfied"],
            }
            payload.update(_status_fields(state, before_ids))
            state._prev_topk_for_verify = [str(x) for x in state.current_item_ids[: state.k]]
            return payload
        report = verify_deviation(
            state.current_item_ids[: state.k],
            state.group_of,
            state.target_distribution,
            state.verify_threshold,
            mode=state.exposure_mode,
        )
        # Normalize fields for NADM sensors (last_verify_ok / verify_stale).
        state.verifier_last = {
            **dict(report),
            "constraints_satisfied": not bool(report.get("violated")),
            "state_changed_since_verify": False,
        }
        payload = {**dict(report), **_status_fields(state, before_ids)}
        if state.observation_profile == "i2_1":
            snap = _task_satisfaction_snapshot(state)
            payload.update(snap)
            state._prev_topk_for_verify = [str(x) for x in state.current_item_ids[: state.k]]
        return payload

    if action_name == "report_infeasible":
        reason = str(arguments.get("reason") or "constraints_not_satisfiable")
        state.final_item_ids = []
        return {
            "reported": True,
            "reason": reason,
            "operation_successful": True,
            "state_changed": True,
            "current_topk_available": len(state.current_item_ids) >= int(state.k),
            "n_current": len(state.current_item_ids),
            "current_topk": list(state.current_item_ids[: state.k]),
        }

    if action_name == "finish":
        final_ids = list(state.current_item_ids[: state.k])
        if len(final_ids) != state.k or len(set(final_ids)) != len(final_ids):
            raise ValueError(f"finish requires a well-formed ranking of exactly {state.k} unique items")
        ok, invalid = _validate_ids(final_ids, universe)
        if not ok:
            raise ValueError(f"invalid item ids in finish: {invalid}")
        state.final_item_ids = final_ids
        return {"final_item_ids": list(final_ids), **_status_fields(state, before_ids)}

    raise ValueError(f"unsupported tool action: {action_name}")

